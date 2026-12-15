// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"
#include "core/platform/env.h"
#include "core/providers/webgpu/math/matmul_packed.h"
#include "core/providers/webgpu/nn/global_average_pool.h"
#include "core/providers/webgpu/math/matmul_small.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/tensor/transpose.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime::contrib::webgpu {
using namespace onnxruntime::webgpu;
using onnxruntime::webgpu::ComputeContext;
using onnxruntime::webgpu::MatMulSmallSplitProgram;
using onnxruntime::webgpu::Transpose;

class SqueezeExcitationProgram final : public Program<SqueezeExcitationProgram> {
 public:
  explicit SqueezeExcitationProgram(bool fp32, bool residual, bool vector_fc, bool pool_residual) : Program{"SqueezeExcitation"}, fp32_{fp32}, residual_{residual}, vector_fc_{vector_fc}, pool_residual_{pool_residual} {}

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& x = shader.AddInput("x", ShaderUsage::UseElementTypeAlias | ShaderUsage::UseValueTypeAlias);
    const auto& w1 = shader.AddInput("w1", ShaderUsage::UseElementTypeAlias);
    const auto& b1 = shader.AddInput("b1", ShaderUsage::None);
    const auto& w2 = shader.AddInput("w2", ShaderUsage::None);
    const auto& b2 = shader.AddInput("b2", ShaderUsage::None);
    const auto& s = shader.AddInput("s", ShaderUsage::None);
    const ShaderVariableHelper* residual = residual_ ? &shader.AddInput("scale_residual", ShaderUsage::None) : nullptr;
    const ShaderVariableHelper* pool_residual = pool_residual_ ? &shader.AddInput("pool_residual", ShaderUsage::None) : nullptr;
    const auto& y = shader.AddOutput("y", ShaderUsage::None);
    shader.AdditionalImplementation() << R"(
var<workgroup> partials: array<vec4<f32>, 128>;
var<workgroup> pooled: array<x_element_t, 128>;
var<workgroup> hidden_values: array<x_element_t, 128>;
var<workgroup> gates: array<x_element_t, 128>;
)";
    auto& body = shader.MainFunctionBody();
    body << R"(
  let batch = workgroup_idx / uniforms.tiles;
  if (batch >= uniforms.batch_count) {
    return;
  }
  let tile = workgroup_idx % uniforms.tiles;
  let channel_vec = local_idx % uniforms.channel_tile;
  let spatial_lane = local_idx / uniforms.channel_tile;
  let lanes = 128u / uniforms.channel_tile;
  let channel_vectors = uniforms.channels / 4u;
  let batch_offset = batch * uniforms.spatial * channel_vectors;
  var total = vec4<f32>(0);
  if (uniforms.prepooled != 0u) {
    if (local_idx < channel_vectors) {
      total = vec4<f32>()"
         << x.GetByOffset("batch * channel_vectors + local_idx") << R"();
    }
  } else if (channel_vec < channel_vectors) {
    for (var pixel = spatial_lane; pixel < uniforms.spatial; pixel += lanes) {
      total += vec4<f32>()"
         << x.GetByOffset("batch_offset + pixel * channel_vectors + channel_vec")
         << (pool_residual ? " + " + pool_residual->GetByOffset("batch_offset + pixel * channel_vectors + channel_vec") : "") << R"();
    }
  }
  partials[local_idx] = total;
  workgroupBarrier();
  if (local_idx < channel_vectors) {
    var sum = partials[local_idx];
    for (var lane = 1u; lane < lanes; lane++) {
      sum += partials[lane * uniforms.channel_tile + local_idx];
    }
    let average = x_value_t(sum / f32(select(uniforms.spatial, 1u, uniforms.prepooled != 0u)));
    pooled[local_idx * 4u] = average.x;
    pooled[local_idx * 4u + 1u] = average.y;
    pooled[local_idx * 4u + 2u] = average.z;
    pooled[local_idx * 4u + 3u] = average.w;
  }
  workgroupBarrier();

)";
    if (vector_fc_) {
      const std::string acc = fp32_ ? "vec4<f32>" : "x_value_t";
      body << "if (local_idx < uniforms.hidden) {\nvar sum = " << acc << "(0);\n"
           << "for (var k = 0u; k < uniforms.channels / 4u; k++) {\n"
           << "let base = k * 4u;\nlet features = " << acc << "(x_value_t(pooled[base], pooled[base+1u], pooled[base+2u], pooled[base+3u]));\n"
           << "sum = fma(features, " << acc << "(" << w1.GetByOffset("local_idx * (uniforms.channels / 4u) + k") << "), sum);\n}\n"
           << "hidden_values[local_idx] = max(x_element_t(dot(sum, " << acc << "(1))) + " << b1.GetByOffset("local_idx") << ", x_element_t(0));\n}\n"
           << "workgroupBarrier();\n"
           << "if (local_idx < uniforms.channels) {\nvar sum = " << acc << "(0);\n"
           << "for (var k = 0u; k < uniforms.hidden / 4u; k++) {\n"
           << "let base = k * 4u;\nlet features = " << acc << "(x_value_t(hidden_values[base], hidden_values[base+1u], hidden_values[base+2u], hidden_values[base+3u]));\n"
           << "sum = fma(features, " << acc << "(" << w2.GetByOffset("local_idx * (uniforms.hidden / 4u) + k") << "), sum);\n}\n"
           << "let value = x_element_t(dot(sum, " << acc << "(1))) + " << b2.GetByOffset("local_idx") << ";\n"
           << "gates[local_idx] = x_element_t(1) / (x_element_t(1) + exp(-value));\n}\n";
    } else {
      body << R"(
  if (local_idx < uniforms.hidden) {
    var sum = )"
           << (fp32_ ? "f32" : "x_element_t") << R"((0);
    for (var k = 0u; k < uniforms.channels; k++) {
      sum = fma()"
           << (fp32_ ? "f32" : "x_element_t") << "(pooled[k]), "
           << (fp32_ ? "f32" : "x_element_t") << "(" << w1.GetByOffset("local_idx * uniforms.channels + k") << R"(), sum);
    }
    hidden_values[local_idx] = max(x_element_t(sum) + )"
           << b1.GetByOffset("local_idx") << R"(, x_element_t(0));
  }
  workgroupBarrier();
  if (local_idx < uniforms.channels) {
    var sum = )"
           << (fp32_ ? "f32" : "x_element_t") << R"((0);
    for (var k = 0u; k < uniforms.hidden; k++) {
      sum = fma()"
           << (fp32_ ? "f32" : "x_element_t") << "(hidden_values[k]), "
           << (fp32_ ? "f32" : "x_element_t") << "(" << w2.GetByOffset("local_idx * uniforms.hidden + k") << R"(), sum);
    }
    let value = x_element_t(sum) + )"
           << b2.GetByOffset("local_idx") << R"(;
    gates[local_idx] = x_element_t(1) / (x_element_t(1) + exp(-value));
  }
)";
    }
    body << R"(
  workgroupBarrier();
  if (uniforms.output_gates != 0u) {
    if (local_idx < channel_vectors) {
      let channel = local_idx * 4u;
      let value = x_value_t(gates[channel], gates[channel + 1u], gates[channel + 2u], gates[channel + 3u]);
)" << y.SetByOffset("batch * channel_vectors + local_idx", "value")
         << R"(;
    }
  } else {
  let start = tile * uniforms.tile_vectors;
  let end = min(start + uniforms.tile_vectors, uniforms.spatial * channel_vectors);
  for (var index = start + local_idx; index < end; index += 128u) {
    let channel = (index % channel_vectors) * 4u;
    let scale = x_value_t(gates[channel], gates[channel + 1u], gates[channel + 2u], gates[channel + 3u]);
    let value = )"
         << s.GetByOffset("batch_offset + index") << " * scale"
         << (residual ? " + " + residual->GetByOffset("batch_offset + index") : "") << ";\n"
         << y.SetByOffset("batch_offset + index", "value") << R"(;
  }
  }
)";
    return Status::OK();
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"channels", ProgramUniformVariableDataType::Uint32},
                                          {"hidden", ProgramUniformVariableDataType::Uint32},
                                          {"spatial", ProgramUniformVariableDataType::Uint32},
                                          {"channel_tile", ProgramUniformVariableDataType::Uint32},
                                          {"tile_vectors", ProgramUniformVariableDataType::Uint32},
                                          {"tiles", ProgramUniformVariableDataType::Uint32},
                                          {"batch_count", ProgramUniformVariableDataType::Uint32},
                                          {"prepooled", ProgramUniformVariableDataType::Uint32},
                                          {"output_gates", ProgramUniformVariableDataType::Uint32});

 private:
  bool fp32_;
  bool residual_;
  bool vector_fc_;
  bool pool_residual_;
};

class SEChannelScaleProgram final : public Program<SEChannelScaleProgram> {
 public:
  explicit SEChannelScaleProgram(bool residual) : Program{"SEChannelScale"}, residual_(residual) {}
  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& x = shader.AddInput("x", ShaderUsage::None);
    const auto& gate = shader.AddInput("gate", ShaderUsage::None);
    const ShaderVariableHelper* residual = residual_ ? &shader.AddInput("scale_residual", ShaderUsage::None) : nullptr;
    const auto& y = shader.AddOutput("y", ShaderUsage::None);
    shader.MainFunctionBody()
        << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_vectors")
        << "let batch = global_idx / uniforms.batch_vectors;\n"
        << "let channel = global_idx % uniforms.channel_vectors;\n"
        << y.SetByOffset("global_idx", x.GetByOffset("global_idx") + " * " +
                                           gate.GetByOffset("batch * uniforms.channel_vectors + channel") +
                                           (residual ? " + " + residual->GetByOffset("global_idx") : ""));
    return Status::OK();
  }
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"output_vectors", ProgramUniformVariableDataType::Uint32},
                                          {"batch_vectors", ProgramUniformVariableDataType::Uint32},
                                          {"channel_vectors", ProgramUniformVariableDataType::Uint32});

 private:
  bool residual_;
};

class SqueezeExcitation final : public WebGpuKernel {
 public:
  explicit SqueezeExcitation(const OpKernelInfo& info) : WebGpuKernel{info} {
    if (!info.GetAttrOrDefault<std::string>("activation", "").empty()) {
      ORT_THROW_IF_ERROR(GetFusedActivationAttr(info, projection_activation_));
    }
  }

  Status PrePackInternal(onnxruntime::webgpu::ComputeContextBase& context, const Tensor& tensor,
                         int input_idx, AllocatorPtr alloc, bool& is_packed) override {
    is_packed = false;
    if (input_idx != 6) return Status::OK();
    const auto& shape = tensor.Shape();
    ORT_RETURN_IF_NOT(shape.NumDimensions() == 4 && shape[2] == 1 && shape[3] == 1,
                      "SE projection must be pointwise");
    projection_weights_ = std::make_unique<Tensor>(tensor.DataType(), TensorShape{1, 1, shape[1], shape[0]}, alloc);
    ORT_RETURN_IF_ERROR(Transpose::DoTranspose(context, InlinedVector<size_t>{2, 3, 1, 0}, tensor, *projection_weights_));
    is_packed = true;
    return Status::OK();
  }

  Status ComputeInternal(ComputeContext& context) const override {
    const auto* x = context.Input(0);
    const auto* w1 = context.Input(1);
    const auto* b1 = context.Input(2);
    const auto* w2 = context.Input(3);
    const auto* b2 = context.Input(4);
    const auto* s = context.InputCount() > 5 ? context.Input(5) : nullptr;
    if (!s) s = x;
    const Tensor* projection = projection_weights_ ? projection_weights_.get() : context.InputCount() > 6 ? context.Input(6)
                                                                                                          : nullptr;
    const auto* projection_bias = context.InputCount() > 7 ? context.Input(7) : nullptr;
    const auto* residual = context.InputCount() > 8 ? context.Input(8) : nullptr;
    const auto* scale_residual = context.InputCount() > 9 ? context.Input(9) : nullptr;
    const auto* pool_residual = context.InputCount() > 10 ? context.Input(10) : nullptr;
    const auto& shape = x->Shape();
    ORT_RETURN_IF_NOT(shape.NumDimensions() == 4 && s->Shape() == shape, "SqueezeExcitation requires equal NHWC shapes");
    ORT_RETURN_IF_NOT(!scale_residual || scale_residual->Shape() == shape, "Scaling residual shape mismatch");
    ORT_RETURN_IF_NOT(!pool_residual || pool_residual->Shape() == shape, "Pooling residual shape mismatch");
    const auto channels = narrow<uint32_t>(shape[3]);
    ORT_RETURN_IF_NOT(channels > 0 && channels <= 128 && channels % 4 == 0, "Unsupported channel count");
    ORT_RETURN_IF_NOT(w1->Shape().NumDimensions() == 4, "W1 must have rank four");
    const auto hidden = narrow<uint32_t>(w1->Shape()[0]);
    ORT_RETURN_IF_NOT(hidden > 0 && hidden <= 128 && w1->Shape() == TensorShape({hidden, channels, 1, 1}) &&
                          w2->Shape() == TensorShape({channels, hidden, 1, 1}) &&
                          b1->Shape() == TensorShape({hidden}) && b2->Shape() == TensorShape({channels}),
                      "Invalid projection shapes");
    auto output_dims = shape.AsShapeVector();
    uint32_t output_channels = channels;
    Tensor transposed_projection;
    if (projection) {
      ORT_RETURN_IF_NOT(projection->Shape().NumDimensions() == 4, "Projection weights must have rank four");
      output_channels = narrow<uint32_t>(projection->Shape()[projection_weights_ ? 3 : 0]);
      ORT_RETURN_IF_NOT(output_channels > 0 && output_channels % 4 == 0, "Unsupported projection channels");
      output_dims[3] = output_channels;
      if (!projection_weights_) {
        transposed_projection = context.CreateGPUTensor(projection->DataType(), TensorShape{1, 1, channels, output_channels});
        ORT_RETURN_IF_ERROR(Transpose::DoTranspose(context, InlinedVector<size_t>{2, 3, 1, 0}, *projection, transposed_projection));
        projection = &transposed_projection;
      }
      ORT_RETURN_IF_NOT(projection->Shape() == TensorShape({1, 1, channels, output_channels}), "Projection channels mismatch");
      ORT_RETURN_IF_NOT(!projection_bias || projection_bias->Shape() == TensorShape({output_channels}), "Projection bias mismatch");
    }
    const TensorShape output_shape{output_dims};
    ORT_RETURN_IF_NOT(!residual || (projection && residual->Shape() == output_shape), "Residual shape mismatch");
    auto* y = context.Output(0, output_shape);
    if (shape.Size() == 0) return Status::OK();
    const auto batch = narrow<uint32_t>(shape[0]);
    const auto spatial = narrow<uint32_t>(shape[1] * shape[2]);
    uint32_t channel_tile = 1;
    while (channel_tile < channels / 4) channel_tile *= 2;
    const auto vectors = narrow<uint32_t>(shape.Size() / batch / 4);
    uint32_t tile_vectors = vectors;
    const auto setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SE_TILE_VECTORS");
    if (!setting.empty()) tile_vectors = std::min(vectors, static_cast<uint32_t>(std::stoul(setting)));
    const auto large_setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SE_LARGE_TILE_VECTORS");
    if (spatial >= 4096 && !large_setting.empty() && large_setting != "0") {
      tile_vectors = std::min(vectors, static_cast<uint32_t>(std::stoul(large_setting)));
    }
    ORT_RETURN_IF_NOT(tile_vectors > 0, "SE tile must be positive");
    uint32_t tiles = 1 + (vectors - 1) / tile_vectors;
    const auto prepool_setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SE_TWO_PASS");
    const bool prepooled = prepool_setting == "1" || (prepool_setting == "2" && spatial >= 4096);
    const bool add_pool_residual = pool_residual && !prepooled;
    // The fused pass binds six required inputs, one output, and any residuals.
    const uint32_t fused_storage_buffers = 7u + (scale_residual != nullptr) + add_pool_residual;
    const bool output_gates = projection ||
                              fused_storage_buffers > context.DeviceLimits().maxStorageBuffersPerShaderStage ||
                              Env::Default().GetEnvironmentVar("ORT_WEBGPU_SE_GATE_PASS") == "1";
    Tensor gate_tensor;
    Tensor* first_output = y;
    if (output_gates) {
      gate_tensor = context.CreateGPUTensor(x->DataType(), TensorShape{batch, 1, 1, channels});
      first_output = &gate_tensor;
      tiles = 1;
    }
    Tensor pooled_tensor;
    const Tensor* pool_input = x;
    if (prepooled) {
      pooled_tensor = context.CreateGPUTensor(x->DataType(), TensorShape{batch, 1, 1, channels});
      const bool single_pass = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SE_POOL_SINGLE_PASS") == "1";
      ORT_RETURN_IF_ERROR(onnxruntime::webgpu::ComputeGlobalAveragePoolNhwc(context, *x, pooled_tensor, pool_residual, single_pass));
      pool_input = &pooled_tensor;
    }
    const bool vector_fc = hidden % 4 == 0 && Env::Default().GetEnvironmentVar("ORT_WEBGPU_SE_VECTOR_FC") == "1";
    SqueezeExcitationProgram program{context.EnableMatmulFp32Accumulation(), scale_residual && !output_gates,
                                     vector_fc, add_pool_residual};
    const auto subgroup_setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SE_SG_SIZE");
    if (!subgroup_setting.empty() && subgroup_setting != "0") {
      const uint32_t size = narrow<uint32_t>(std::stoul(subgroup_setting));
      ORT_RETURN_IF_NOT(context.HasFeature(wgpu::FeatureName::SubgroupSizeControl) &&
                            size >= context.AdapterInfo().subgroupMinSize && size <= context.AdapterInfo().subgroupMaxSize,
                        "Unsupported requested SE subgroup size: ", size);
      program.SetSubgroupSize(size);
    }
    program.CacheHint(context.EnableMatmulFp32Accumulation(), scale_residual && !output_gates, vector_fc, add_pool_residual)
        .AddInputs({{pool_input, ProgramTensorMetadataDependency::TypeAndRank, 4},
                    {w1, ProgramTensorMetadataDependency::TypeAndRank, onnxruntime::webgpu::ProgramInput::Flatten, vector_fc ? 4 : 1},
                    {b1, ProgramTensorMetadataDependency::TypeAndRank},
                    {w2, ProgramTensorMetadataDependency::TypeAndRank, onnxruntime::webgpu::ProgramInput::Flatten, vector_fc ? 4 : 1},
                    {b2, ProgramTensorMetadataDependency::TypeAndRank},
                    {s, ProgramTensorMetadataDependency::TypeAndRank, 4}})
        .AddOutput({first_output, ProgramTensorMetadataDependency::TypeAndRank, 4})
        .SetWorkgroupSize(128)
        .SetDispatchGroupSize(batch * tiles)
        .AddUniformVariables({channels, hidden, spatial, channel_tile, tile_vectors, tiles, batch,
                              static_cast<uint32_t>(prepooled), static_cast<uint32_t>(output_gates)});
    if (scale_residual && !output_gates) program.AddInput({scale_residual, ProgramTensorMetadataDependency::TypeAndRank, 4});
    if (add_pool_residual) program.AddInput({pool_residual, ProgramTensorMetadataDependency::TypeAndRank, 4});
    ORT_RETURN_IF_ERROR(context.RunProgram(program));
    if (projection) {
      const auto small_split = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SE_PROJECTION_SPLIT");
      if ((small_split == "2" || small_split == "4" || small_split == "8") && batch == 1 &&
          context.HasFeature(wgpu::FeatureName::Subgroups) &&
          context.HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId)) {
        const uint32_t lanes = static_cast<uint32_t>(std::stoi(small_split));
        const auto workgroup_setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SMALL_MATMUL_WG_SIZE");
        const uint32_t workgroup = workgroup_setting == "64" ? 64u : workgroup_setting == "256" ? 256u
                                                                                                : 128u;
        MatMulSmallSplitProgram project{projection_activation_, projection_bias != nullptr,
                                        context.EnableMatmulFp32Accumulation(), lanes,
                                        true, residual != nullptr, scale_residual != nullptr};
        const auto projection_subgroup_setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SMALL_MATMUL_SG_SIZE");
        if (!projection_subgroup_setting.empty() && projection_subgroup_setting != "0") {
          const uint32_t size = narrow<uint32_t>(std::stoul(projection_subgroup_setting));
          ORT_RETURN_IF_NOT(context.HasFeature(wgpu::FeatureName::SubgroupSizeControl) &&
                                size >= context.AdapterInfo().subgroupMinSize && size <= context.AdapterInfo().subgroupMaxSize,
                            "Unsupported requested projection subgroup size: ", size);
          project.SetSubgroupSize(size);
        }
        project.CacheHint(projection_activation_.CacheKey(), projection_bias != nullptr,
                          context.EnableMatmulFp32Accumulation(), lanes, true,
                          residual != nullptr, scale_residual != nullptr)
            .AddInputs({{s, ProgramTensorMetadataDependency::Type, 4},
                        {projection, ProgramTensorMetadataDependency::Type, 4}})
            .AddOutput({y, ProgramTensorMetadataDependency::Type, 4})
            .SetUseSubgroupId(true)
            .SetWorkgroupSize(workgroup)
            .SetDispatchGroupSize(CeilDiv(spatial * (output_channels / 4u) * lanes, workgroup))
            .AddUniformVariables({spatial, output_channels, channels});
        if (projection_bias) project.AddInput({projection_bias, ProgramTensorMetadataDependency::Type, 4});
        project.AddInput({&gate_tensor, ProgramTensorMetadataDependency::Type, 4});
        if (residual) project.AddInput({residual, ProgramTensorMetadataDependency::Type, 4});
        if (scale_residual) project.AddInput({scale_residual, ProgramTensorMetadataDependency::Type, 4});
        AppendActivationUniformsData(projection_activation_, project);
        return context.RunProgram(project);
      }
      InlinedVector<int64_t> elements_per_thread{4, 4, 1};
      const auto dispatch_x = CeilDiv(output_channels, 32u);
      const auto dispatch_y = CeilDiv(spatial, 32u);
      MatMulProgram project{projection_activation_, projection_bias != nullptr, true, elements_per_thread,
                            true, 1, 32, context.EnableMatmulFp32Accumulation(), true, residual != nullptr, scale_residual != nullptr};
      project.CacheHint(projection_activation_.CacheKey(), projection_bias != nullptr,
                        context.EnableMatmulFp32Accumulation(), residual != nullptr, scale_residual != nullptr)
          .AddInputs({{s, ProgramTensorMetadataDependency::TypeAndRank, TensorShape{batch, spatial, channels / 4}, 4},
                      {projection, ProgramTensorMetadataDependency::TypeAndRank, TensorShape{channels, output_channels / 4}, 4}})
          .AddOutput({y, ProgramTensorMetadataDependency::TypeAndRank, TensorShape{batch, spatial, output_channels / 4}, 4})
          .AddIndices(TensorShape{batch})
          .SetWorkgroupSize(8, 8, 1)
          .SetDispatchGroupSize(dispatch_x, dispatch_y, batch)
          .AddUniformVariables({spatial, output_channels, channels, dispatch_x, dispatch_y, batch, 1u});
      AppendActivationUniformsData(projection_activation_, project);
      if (projection_bias) project.AddInput({projection_bias, ProgramTensorMetadataDependency::TypeAndRank,
                                             TensorShape{output_channels / 4}, 4});
      project.AddInput({&gate_tensor, ProgramTensorMetadataDependency::TypeAndRank, TensorShape{batch, channels / 4}, 4});
      if (residual) project.AddInput({residual, ProgramTensorMetadataDependency::TypeAndRank,
                                      TensorShape{batch, spatial, output_channels / 4}, 4});
      if (scale_residual) project.AddInput({scale_residual, ProgramTensorMetadataDependency::TypeAndRank,
                                            TensorShape{batch, spatial, channels / 4}, 4});
      return context.RunProgram(project);
    }
    if (!output_gates) return Status::OK();
    SEChannelScaleProgram scale{scale_residual != nullptr};
    scale.CacheHint(scale_residual != nullptr).AddInputs({{s, ProgramTensorMetadataDependency::TypeAndRank, 4}, {&gate_tensor, ProgramTensorMetadataDependency::TypeAndRank, 4}}).AddOutput({y, ProgramTensorMetadataDependency::TypeAndRank, 4}).SetWorkgroupSize(128).SetDispatchGroupSize(CeilDiv(vectors * batch, 128u)).AddUniformVariables({vectors * batch, vectors, channels / 4});
    if (scale_residual) scale.AddInput({scale_residual, ProgramTensorMetadataDependency::TypeAndRank, 4});
    return context.RunProgram(scale);
  }

 private:
  Activation projection_activation_;
  std::unique_ptr<Tensor> projection_weights_;
};

ONNX_OPERATOR_KERNEL_EX(SqueezeExcitation, kMSDomain, 1, kWebGpuExecutionProvider,
                        (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()),
                        SqueezeExcitation);
}  // namespace onnxruntime::contrib::webgpu
