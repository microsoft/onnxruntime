// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>

#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"
#include "core/common/inlined_containers.h"
#include "core/common/narrow.h"
#include "core/framework/op_kernel.h"
#include "core/framework/tensor.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/string_utils.h"
#include "core/providers/webgpu/tensor/resize_impl.h"
#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/webgpu_supported_types.h"

namespace onnxruntime {
namespace webgpu {
namespace {

ResizeCoordinateTransformationMode ToCoordinateTransformationMode(const std::string& name) {
  if (name == "half_pixel") return ResizeCoordinateTransformationMode::HALF_PIXEL;
  if (name == "asymmetric") return ResizeCoordinateTransformationMode::ASYMMETRIC;
  if (name == "pytorch_half_pixel") return ResizeCoordinateTransformationMode::PYTORCH_HALF_PIXEL;
  if (name == "tf_half_pixel_for_nn") return ResizeCoordinateTransformationMode::TF_HALF_PIXEL_FOR_NN;
  if (name == "align_corners") return ResizeCoordinateTransformationMode::ALIGN_CORNERS;
  if (name == "tf_crop_and_resize") return ResizeCoordinateTransformationMode::TF_CROP_AND_RESIZE;
  if (name == "half_pixel_symmetric") return ResizeCoordinateTransformationMode::HALF_PIXEL_SYMMETRIC;
  ORT_THROW("ResizeConcat: unknown coordinate_transformation_mode '", name, "'.");
}

ResizeNearestMode ToNearestMode(const std::string& name) {
  if (name == "round_prefer_floor") return ResizeNearestMode::ROUND_PREFER_FLOOR;
  if (name == "round_prefer_ceil") return ResizeNearestMode::ROUND_PREFER_CEIL;
  if (name == "floor") return ResizeNearestMode::FLOOR;
  if (name == "ceil") return ResizeNearestMode::CEIL;
  if (name == "simple") return ResizeNearestMode::SIMPLE;
  ORT_THROW("ResizeConcat: unknown nearest_mode '", name, "'.");
}

class ResizeConcatProgram final : public Program<ResizeConcatProgram> {
 public:
  ResizeConcatProgram(ResizeCoordinateTransformationMode coordinate_mode,
                      ResizeNearestMode nearest_mode,
                      bool extrapolation_enabled,
                      float extrapolation_value,
                      bool integer_asymmetric_floor,
                      uint32_t skip_count,
                      uint32_t resize_input_index)
      : Program("ResizeConcat"),
        coordinate_mode_{coordinate_mode},
        nearest_mode_{nearest_mode},
        extrapolation_enabled_{extrapolation_enabled},
        extrapolation_value_{extrapolation_value},
        integer_asymmetric_floor_{integer_asymmetric_floor},
        skip_count_{skip_count},
        resize_input_index_{resize_input_index} {}

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& input = shader.AddInput("input", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride |
                                                     ShaderUsage::UseValueTypeAlias |
                                                     ShaderUsage::UseIndicesTypeAlias);
    InlinedVector<const ShaderVariableHelper*> skips;
    skips.reserve(skip_count_);
    for (uint32_t i = 0; i < skip_count_; ++i) {
      skips.push_back(&shader.AddInput("skip_" + std::to_string(i),
                                       ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride |
                                           ShaderUsage::UseValueTypeAlias));
    }
    const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride);

    const std::string input_h = GetElementAt("uniforms.input_shape", "1", 4);
    const std::string input_w = GetElementAt("uniforms.input_shape", "2", 4);
    const int components = input.NumComponents();
    const uint32_t concat_input_count = skip_count_ + 1;
    const int concat_starts_rank = static_cast<int>(concat_input_count) + 1;

    if (!integer_asymmetric_floor_) {
      TransformCoordinate(shader.AdditionalImplementation(), coordinate_mode_);
      CalcNearestPixel(shader.AdditionalImplementation(), nearest_mode_);
    }
    const std::string f32_value_type = components == 1 ? "f32" : MakeString("vec", components, "<f32>");
    const std::string nearest_caller =
        integer_asymmetric_floor_ ? std::string{} : GetNearestPixelCaller(nearest_mode_);

    std::stringstream body;
    body << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
         << "  let low_channels = " << GetElementAt("uniforms.input_shape", "3", 4) << ";\n"
         << "  let output_channels = " << GetElementAt("uniforms.output_shape", "3", 4) << ";\n"
         << "  let pixel = global_idx / output_channels;\n"
         << "  let out_channel = global_idx - pixel * output_channels;\n";
    for (uint32_t segment = 0; segment < concat_input_count; ++segment) {
      if (segment + 1 < concat_input_count) {
        body << "  if (out_channel < "
             << GetElementAt("uniforms.concat_starts", std::to_string(segment + 1), concat_starts_rank)
             << ") {\n";
      } else {
        body << "  {\n";
      }
      if (segment == resize_input_index_) {
        if (segment == 0) {
          body << "    let input_channel = out_channel;\n";
        } else {
          body << "    let input_channel = out_channel - "
               << GetElementAt("uniforms.concat_starts", std::to_string(segment), concat_starts_rank)
               << ";\n";
        }
        body << "    let output_h = " << GetElementAt("uniforms.output_shape", "1", 4) << ";\n"
             << "    let output_w = " << GetElementAt("uniforms.output_shape", "2", 4) << ";\n"
             << "    let row = pixel / output_w;\n"
             << "    let ow = pixel - row * output_w;\n"
             << "    var batch = 0u;\n"
             << "    var oh = row;\n"
             << "    if (" << GetElementAt("uniforms.output_shape", "0", 4) << " != 1u) {\n"
             << "      batch = row / output_h;\n"
             << "      oh = row - batch * output_h;\n"
             << "    }\n"
             << "    var ih = oh;\n"
             << "    var iw = ow;\n";
        if (integer_asymmetric_floor_) {
          body << "    let shift_h = " << GetElementAt("uniforms.scale_shifts", "1", 4) << ";\n"
               << "    let shift_w = " << GetElementAt("uniforms.scale_shifts", "2", 4) << ";\n"
               << "    ih = min(oh >> shift_h, " << input_h << " - 1u);\n"
               << "    iw = min(ow >> shift_w, " << input_w << " - 1u);\n";
        } else {
          body << "    var axis = 1;\n"
               << "    var output_coord = oh;\n"
               << "    var input_coord = 0.0;\n"
               << "    if (" << GetElementAt("uniforms.scales", "1", 4) << " != 1.0) {\n"
               << "      input_coord = " << GetCoordinateCaller(coordinate_mode_, 4) << ";\n";
          if (extrapolation_enabled_) {
            body << "      if (input_coord < 0.0 || input_coord > f32(" << input_h << " - 1)) {\n"
                 << "        " << output.SetByOffset("global_idx",
                                                       "input_value_t(" + f32_value_type +
                                                           "(uniforms.extrapolation_value))")
                 << "\n"
                 << "        return;\n"
                 << "      }\n";
          }
          body << "      let nearest_coord_h = " << nearest_caller << ";\n"
               << "      if (nearest_coord_h >= i32(" << input_h << ")) { ih = " << input_h << " - 1u; }\n"
               << "      else if (nearest_coord_h < 0) { ih = 0u; }\n"
               << "      else { ih = u32(nearest_coord_h); }\n"
               << "    }\n"
               << "    axis = 2;\n"
               << "    output_coord = ow;\n"
               << "    if (" << GetElementAt("uniforms.scales", "2", 4) << " != 1.0) {\n"
               << "      input_coord = " << GetCoordinateCaller(coordinate_mode_, 4) << ";\n";
          if (extrapolation_enabled_) {
            body << "      if (input_coord < 0.0 || input_coord > f32(" << input_w << " - 1)) {\n"
                 << "        " << output.SetByOffset("global_idx",
                                                       "input_value_t(" + f32_value_type +
                                                           "(uniforms.extrapolation_value))")
                 << "\n"
                 << "        return;\n"
                 << "      }\n";
          }
          body << "      let nearest_coord_w = " << nearest_caller << ";\n"
               << "      if (nearest_coord_w >= i32(" << input_w << ")) { iw = " << input_w << " - 1u; }\n"
               << "      else if (nearest_coord_w < 0) { iw = 0u; }\n"
               << "      else { iw = u32(nearest_coord_w); }\n"
               << "    }\n";
        }
        body << "    let input_indices = input_indices_t(batch, ih, iw, input_channel);\n"
             << "    " << output.SetByOffset("global_idx", input.GetByIndices("input_indices")) << "\n"
             << "    return;\n";
      } else {
        const uint32_t skip_index = segment < resize_input_index_ ? segment : segment - 1;
        const auto& skip = *skips[skip_index];
        if (segment == 0) {
          body << "    let skip_channel = out_channel;\n";
        } else {
          body << "    let skip_channel = out_channel - "
               << GetElementAt("uniforms.concat_starts", std::to_string(segment), concat_starts_rank)
               << ";\n";
        }
        body << "    let skip_offset = pixel * "
             << GetElementAt("uniforms.skip_" + std::to_string(skip_index) + "_shape", "3", 4) <<
            " + skip_channel;\n"
             << "    " << output.SetByOffset("global_idx", skip.GetByOffset("skip_offset")) << "\n"
             << "    return;\n";
      }
      body << "  }\n";
    }
    shader.MainFunctionBody() << body.str();
    return Status::OK();
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"roi", ProgramUniformVariableDataType::Float32},
                                          {"scales", ProgramUniformVariableDataType::Float32},
                                          {"concat_starts", ProgramUniformVariableDataType::Uint32},
                                          {"scale_shifts", ProgramUniformVariableDataType::Uint32},
                                          {"output_size", ProgramUniformVariableDataType::Uint32},
                                          {"extrapolation_value", ProgramUniformVariableDataType::Float32});

 private:
  ResizeCoordinateTransformationMode coordinate_mode_;
  ResizeNearestMode nearest_mode_;
  bool extrapolation_enabled_;
  float extrapolation_value_;
  bool integer_asymmetric_floor_;
  uint32_t skip_count_;
  uint32_t resize_input_index_;
};

}  // namespace

}  // namespace webgpu

namespace contrib {
namespace webgpu {

class ResizeConcat final : public onnxruntime::webgpu::WebGpuKernel {
 public:
  ResizeConcat(const OpKernelInfo& info) : WebGpuKernel(info) {
    coordinate_mode_ = onnxruntime::webgpu::ToCoordinateTransformationMode(
        info.GetAttrOrDefault<std::string>("coordinate_transformation_mode", "half_pixel"));
    nearest_mode_ = onnxruntime::webgpu::ToNearestMode(
        info.GetAttrOrDefault<std::string>("nearest_mode", "round_prefer_floor"));
    extrapolation_value_ = info.GetAttrOrDefault<float>("extrapolation_value", 0.0f);
    extrapolation_enabled_ = coordinate_mode_ == onnxruntime::ResizeCoordinateTransformationMode::TF_CROP_AND_RESIZE;
    resize_input_index_ = info.GetAttrOrDefault<int64_t>("resize_input_index", 0);
  }

  Status ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const override {
    using namespace onnxruntime::webgpu;
    const uint32_t input_count = context.InputCount();
    const auto* input = context.Input(0);
    const auto* scales_tensor = context.Input(2);
    if (input == nullptr || scales_tensor == nullptr || input_count < 4) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcat: X, scales and at least one skip input are required.");
    }
    const auto x_shape = input->Shape().GetDims();
    if (x_shape.size() != 4 || x_shape[0] <= 0 || x_shape[1] <= 0 || x_shape[2] <= 0 || x_shape[3] <= 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcat expects a 4D NHWC X with positive dimensions.");
    }
    if (scales_tensor->Shape().Size() != 4 || scales_tensor->DataType() != DataTypeImpl::GetType<float>()) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcat expects a 4-element float scales input.");
    }
    InlinedVector<float> scales(4);
    const float* scales_data = scales_tensor->Data<float>();
    std::copy(scales_data, scales_data + 4, scales.begin());
    if (scales[0] != 1.0f || scales[3] != 1.0f ||
        !(std::isfinite(scales[1]) && scales[1] > 0.0f) ||
        !(std::isfinite(scales[2]) && scales[2] > 0.0f)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcat expects finite positive spatial scales and unit batch/channel scales.");
    }
    const int64_t expected_h =
        static_cast<int64_t>(std::floor(scales[1] * static_cast<float>(x_shape[1])));
    const int64_t expected_w =
        static_cast<int64_t>(std::floor(scales[2] * static_cast<float>(x_shape[2])));

    const uint32_t skip_count = input_count - 3;
    const uint32_t concat_input_count = skip_count + 1;
    if (resize_input_index_ < 0 || resize_input_index_ >= static_cast<int64_t>(concat_input_count)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcat resize_input_index is out of range.");
    }
    InlinedVector<const Tensor*> skips;
    skips.reserve(skip_count);
    int64_t total_channels = x_shape[3];
    for (uint32_t i = 0; i < skip_count; ++i) {
      const auto* skip = context.Input(3 + i);
      if (skip == nullptr || skip->DataType() != input->DataType()) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "ResizeConcat skip inputs must be present and have the same type as X.");
      }
      const auto skip_shape = skip->Shape().GetDims();
      if (skip_shape.size() != 4 || skip_shape[0] != x_shape[0] || skip_shape[1] != expected_h ||
          skip_shape[2] != expected_w || skip_shape[3] <= 0) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "ResizeConcat skip inputs must be 4D NHWC with matching batch/spatial shape and "
                               "positive channels.");
      }
      total_channels += skip_shape[3];
      skips.push_back(skip);
    }

    InlinedVector<float> roi{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const auto* roi_tensor = context.Input(1);
    if (roi_tensor != nullptr && roi_tensor->Shape().Size() != 0) {
      if (roi_tensor->Shape().Size() != 8 || roi_tensor->DataType() != DataTypeImpl::GetType<float>()) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "ResizeConcat expects an empty or 8-element float roi input.");
      }
      const float* roi_data = roi_tensor->Data<float>();
      std::copy(roi_data, roi_data + 8, roi.begin());
    }

    const int64_t low_channels = x_shape[3];
    const TensorShape output_shape({x_shape[0], expected_h, expected_w, total_channels});
    auto* output = context.Output(0, output_shape);
    if (output->Shape().Size() == 0) {
      return Status::OK();
    }

    int components = 4;
    while (components > 1) {
      bool divisible = low_channels % components == 0;
      for (const auto* skip : skips) {
        if (skip->Shape()[3] % components != 0) {
          divisible = false;
          break;
        }
      }
      if (divisible) {
        break;
      }
      components /= 2;
    }
    const uint32_t output_size = onnxruntime::narrow<uint32_t>(output_shape.Size() / components);

    uint32_t shift_h = 0;
    uint32_t shift_w = 0;
    const auto calc_power_of_two_shift = [](float scale, uint32_t& shift) {
      if (!(std::isfinite(scale) && scale >= 1.0f) || std::floor(scale) != scale ||
          static_cast<double>(scale) > 1073741824.0) {
        return false;
      }
      uint32_t value = static_cast<uint32_t>(scale);
      if ((value & (value - 1)) != 0) {
        return false;
      }
      shift = 0;
      while (value > 1) {
        value >>= 1;
        ++shift;
      }
      return true;
    };
    const bool integer_asymmetric_floor =
        coordinate_mode_ == onnxruntime::ResizeCoordinateTransformationMode::ASYMMETRIC &&
        nearest_mode_ == onnxruntime::ResizeNearestMode::FLOOR &&
        calc_power_of_two_shift(scales[1], shift_h) && calc_power_of_two_shift(scales[2], shift_w);
    const InlinedVector<uint32_t> scale_shifts{
        0u,
        integer_asymmetric_floor ? shift_h : 0u,
        integer_asymmetric_floor ? shift_w : 0u,
        0u};

    InlinedVector<uint32_t> concat_starts;
    concat_starts.reserve(concat_input_count + 1);
    concat_starts.push_back(0);
    uint32_t cumulative_channels = 0;
    for (uint32_t segment = 0; segment < concat_input_count; ++segment) {
      int64_t channels = 0;
      if (segment == static_cast<uint32_t>(resize_input_index_)) {
        channels = low_channels;
      } else {
        const uint32_t skip_index = segment < static_cast<uint32_t>(resize_input_index_)
                                        ? segment
                                        : segment - 1;
        channels = skips[skip_index]->Shape()[3];
      }
      cumulative_channels += onnxruntime::narrow<uint32_t>(channels / components);
      concat_starts.push_back(cumulative_channels);
    }

    ResizeConcatProgram program{coordinate_mode_, nearest_mode_, extrapolation_enabled_, extrapolation_value_,
                                integer_asymmetric_floor, skip_count, static_cast<uint32_t>(resize_input_index_)};
    program
        .CacheHint(std::to_string(static_cast<int>(coordinate_mode_)),
                   std::to_string(static_cast<int>(nearest_mode_)),
                   std::to_string(static_cast<int>(extrapolation_enabled_)),
                   std::to_string(integer_asymmetric_floor),
                   std::to_string(skip_count),
                   std::to_string(resize_input_index_),
                   std::to_string(components))
        .AddInput({input, ProgramTensorMetadataDependency::TypeAndRank, components});
    for (const auto* skip : skips) {
      program.AddInput({skip, ProgramTensorMetadataDependency::TypeAndRank, components});
    }
    program
        .AddOutput({output, ProgramTensorMetadataDependency::Rank, components})
        .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
        .AddUniformVariables(
            {{roi}, {scales}, {concat_starts}, {scale_shifts}, {output_size}, {extrapolation_value_}});
    return context.RunProgram(program);
  }

 private:
  onnxruntime::ResizeCoordinateTransformationMode coordinate_mode_;
  onnxruntime::ResizeNearestMode nearest_mode_;
  bool extrapolation_enabled_ = false;
  float extrapolation_value_ = 0.0f;
  int64_t resize_input_index_ = 0;
};

ONNX_OPERATOR_KERNEL_EX(
    ResizeConcat,
    kMSDomain,
    1,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", onnxruntime::webgpu::WebGpuSupportedFloatTypes())
        .TypeConstraint("T1", onnxruntime::webgpu::WebGpuSupportedFloatTypes())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2),
    ResizeConcat);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
