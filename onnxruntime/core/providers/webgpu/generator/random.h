// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <limits>
#include <optional>

#include "core/framework/random_generator.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/webgpu_kernel.h"

namespace onnxruntime {
namespace webgpu {

enum class RandomDistribution {
  Normal,
  Uniform,
};

class RandomProgram final : public Program<RandomProgram> {
 public:
  explicit RandomProgram(RandomDistribution distribution,
                         bool use_centered_int = false,
                         bool has_zero_replacement = false)
      : Program{distribution == RandomDistribution::Normal ? "RandomNormal" : "RandomUniform"},
        distribution_{distribution},
        use_centered_int_{use_centered_int},
        has_zero_replacement_{has_zero_replacement} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"vec_size", ProgramUniformVariableDataType::Uint32},
                                          {"output_size", ProgramUniformVariableDataType::Uint32},
                                          {"seed_lo", ProgramUniformVariableDataType::Uint32},
                                          {"seed_hi", ProgramUniformVariableDataType::Uint32},
                                          {"offset_lo", ProgramUniformVariableDataType::Uint32},
                                          {"offset_hi", ProgramUniformVariableDataType::Uint32},
                                          {"scale", ProgramUniformVariableDataType::Float32},
                                          {"bias", ProgramUniformVariableDataType::Float32},
                                          {"min_val", ProgramUniformVariableDataType::Float32},
                                          {"max_val", ProgramUniformVariableDataType::Float32},
                                          {"zero_replacement", ProgramUniformVariableDataType::Float32});

 private:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(RandomProgram);

  RandomDistribution distribution_;
  bool use_centered_int_ = false;
  bool has_zero_replacement_ = false;
};

class RandomBase {
 protected:
  explicit RandomBase(const OpKernelInfo& info);
  ~RandomBase() = default;

  void SetDTypeIfUndefined(ONNX_NAMESPACE::TensorProto::DataType dtype) noexcept {
    if (dtype_ == ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED) {
      dtype_ = dtype;
    }
  }

  ONNX_NAMESPACE::TensorProto::DataType GetDType() const noexcept {
    return dtype_;
  }

  PhiloxGenerator& GetPhiloxGenerator() const noexcept {
    return generator_.has_value() ? *generator_ : PhiloxGenerator::Default();
  }

  Status ComputeRandom(ComputeContext& context,
                       const TensorShape& shape,
                       int32_t dtype,
                       RandomDistribution distribution,
                       float scale,
                       float bias,
                       float min_val = -std::numeric_limits<float>::infinity(),
                       float max_val = std::numeric_limits<float>::infinity(),
                       float zero_replacement = 0.0f,
                       bool use_centered_int = false) const;

  Status ComputeUniform(ComputeContext& context,
                        const TensorShape& shape,
                        int32_t dtype,
                        float low,
                        float high) const;

 private:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(RandomBase);

  ONNX_NAMESPACE::TensorProto::DataType dtype_ = ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
  mutable std::optional<PhiloxGenerator> generator_;
};

class RandomNormal final : public WebGpuKernel, private RandomBase {
 public:
  explicit RandomNormal(const OpKernelInfo& info);

  Status ComputeInternal(ComputeContext& context) const override;

 private:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(RandomNormal);

  TensorShape shape_;
  float mean_;
  float scale_;
};

class RandomNormalLike final : public WebGpuKernel, private RandomBase {
 public:
  explicit RandomNormalLike(const OpKernelInfo& info);

  Status ComputeInternal(ComputeContext& context) const override;

 private:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(RandomNormalLike);

  float mean_;
  float scale_;
};

class RandomUniform final : public WebGpuKernel, private RandomBase {
 public:
  explicit RandomUniform(const OpKernelInfo& info);

  Status ComputeInternal(ComputeContext& context) const override;

 private:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(RandomUniform);

  TensorShape shape_;
  float low_;
  float high_;
};

class RandomUniformLike final : public WebGpuKernel, private RandomBase {
 public:
  explicit RandomUniformLike(const OpKernelInfo& info);

  Status ComputeInternal(ComputeContext& context) const override;

 private:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(RandomUniformLike);

  float low_;
  float high_;
};

}  // namespace webgpu
}  // namespace onnxruntime
