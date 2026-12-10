// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/framework/kernel_registry.h"
#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace webgpu {

// Register int64 Clip kernels (dedicated ClipInt64 kernel) with conditional int64 support.
void RegisterClipInt64Kernels(KernelRegistry& kernel_registry, bool enable_int64);

void RegisterInt64UnaryKernels(KernelRegistry& kernel_registry, bool enable_int64);

class UnaryElementwiseProgram final : public Program<UnaryElementwiseProgram> {
 public:
  UnaryElementwiseProgram(const std::string& kernel_name, std::string_view expression, std::string_view additional_impl, ShaderUsage usage)
      : Program{kernel_name}, expression_{expression}, additional_impl_{additional_impl}, additional_usage_{usage} {
  }

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  void SetAdditionalImplementation(std::string_view implementation) { additional_impl_ = implementation; }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"vec_size", ProgramUniformVariableDataType::Uint32},  // output size
      {"attr", ProgramUniformVariableDataType::Float32});    // float type attribute(s)
                                                             // TODO: add u32/i32 attribute(s) if needed

 private:
  std::string_view expression_;
  std::string_view additional_impl_;
  ShaderUsage additional_usage_;
};

// TODO: after upgrading to C++20, use consteval to make a compile-time constructor so that it will be safe to switch
//       the std::string to std::string_view. This will avoid the cost of copying the string.

class UnaryElementwise : public WebGpuKernel {
 public:
  UnaryElementwise(const OpKernelInfo& info,
                   const std::string& kernel_name,
                   const std::string& expression,
                   const std::string& additional_impl = "",
                   ShaderUsage usage = ShaderUsage::None) : WebGpuKernel{info},
                                                            kernel_name_{kernel_name},
                                                            expression_{expression},
                                                            additional_impl_{additional_impl},
                                                            additional_usage_{usage} {}

 protected:
  std::string cache_hint;

  Status ComputeInternal(ComputeContext& context) const final;
  virtual Status ConfigureProgram(const ComputeContext& /*context*/, UnaryElementwiseProgram& program) const {
    program.AddUniformVariables({{}});  // empty for attribute(s)
    return Status::OK();
  }

 private:
  std::string kernel_name_;
  std::string expression_;
  std::string additional_impl_;
  ShaderUsage additional_usage_;
};

class Gelu : public UnaryElementwise {
 public:
  Gelu(const OpKernelInfo& info);
};

class LinearUnit : public UnaryElementwise {
 public:
  LinearUnit(const OpKernelInfo& info,
             const std::string& kernel_name,
             const std::string& expression,
             const std::string& additional_impl,
             float default_alpha)
      : UnaryElementwise{info, kernel_name, expression, additional_impl, ShaderUsage::UseElementTypeAlias} {
    info.GetAttrOrDefault("alpha", &alpha_, default_alpha);
  }

  Status ConfigureProgram(const ComputeContext& /*context*/, UnaryElementwiseProgram& program) const override {
    program.AddUniformVariables({alpha_});
    return Status::OK();
  }

 protected:
  float alpha_;
};

class QuickGelu : public LinearUnit {
 public:
  QuickGelu(const OpKernelInfo& info);
};

// Defines erf_v(v: x_value_t) -> x_value_t. It is evaluated in f32: in float16, the final
// 1 - poly * exp(...) cancels badly and loses about 2% for small inputs. `components` is the vector
// width of x_value_t.
inline std::string ErfImpl(int components = 4) {
  return MakeString("alias erf_f32_t = ", MakeScalarOrVectorType(components, "f32"), R"(;
const r0 = 0.3275911;
const r1 = 0.254829592;
const r2 = -0.284496736;
const r3 = 1.421413741;
const r4 = -1.453152027;
const r5 = 1.061405429;

fn erf_v(v_in: x_value_t) -> x_value_t {
  let v = erf_f32_t(v_in);
  let absv = abs(v);
  let x = 1.0 / (1.0 + r0 * absv);
  return x_value_t(sign(v) * (1.0 - ((((r5 * x + r4) * x + r3) * x + r2) * x + r1) * x * exp(-absv * absv)));
}
)");
}

constexpr const char HardSigmoidImpl[] = R"(
fn hard_sigmoid_v(v: vec4<x_element_t>) -> vec4<x_element_t> {
  let alpha = x_element_t(uniforms.attr[0]);
  let beta_v = vec4<x_element_t>(x_element_t(uniforms.attr[1]));
  return max(vec4<x_element_t>(0.0),
             min(vec4<x_element_t>(1.0), alpha * v + beta_v));
}
)";

constexpr const char HardSwishImpl[] = R"(
fn hard_swish_v(v: vec4<x_element_t>) -> vec4<x_element_t> {
  // Keep the clipped form: a half-precision affine expression can be nonzero at -3.
  let alpha = x_element_t(1.0 / 6.0);
  let clipped = clamp(v + vec4<x_element_t>(3.0), vec4<x_element_t>(0.0), vec4<x_element_t>(6.0));
  return select(v * (clipped * alpha), v, v >= vec4<x_element_t>(3.0));
}
)";

constexpr const char HardSwishFloat16Impl[] = R"(
// Float-to-half conversions need not use the rounding mode of native half arithmetic.
// Finite values here stay below half overflow: the largest shifted input is 65504 + 3.
fn hard_swish_round_f16(v: vec4<f32>) -> vec4<f32> {
  let bits = bitcast<vec4<u32>>(v);
  let sign = bits & vec4<u32>(0x80000000u);
  let magnitude = bits & vec4<u32>(0x7fffffffu);
  let normal = (magnitude + vec4<u32>(0xfffu) + ((magnitude >> vec4<u32>(13u)) & vec4<u32>(1u))) & vec4<u32>(0x7fffe000u);
  let exponent = magnitude >> vec4<u32>(23u);
  let shift = clamp(vec4<u32>(126u) - min(exponent, vec4<u32>(126u)), vec4<u32>(14u), vec4<u32>(24u));
  let significand = (magnitude & vec4<u32>(0x7fffffu)) | vec4<u32>(0x800000u);
  let bias = (vec4<u32>(1u) << (shift - vec4<u32>(1u))) - vec4<u32>(1u);
  let rounded = (significand + bias + ((significand >> shift) & vec4<u32>(1u))) >> shift;
  let subnormal = select(vec4<u32>(0u), rounded, exponent >= vec4<u32>(102u));
  let subnormal_bits = bitcast<vec4<u32>>(vec4<f32>(subnormal) * 0.000000059604644775390625);
  let result = bitcast<vec4<f32>>(sign | select(normal, subnormal_bits, magnitude < vec4<u32>(0x38800000u)));
  return select(result, v, magnitude >= vec4<u32>(0x7f800000u));
}
fn hard_swish_v(v: vec4<x_element_t>) -> vec4<x_element_t> {
  // Explicit quantization preserves the rounding of the separate Add and Mul kernels.
  let shifted = hard_swish_round_f16(vec4<f32>(v) + vec4<f32>(3.0));
  let clipped = clamp(shifted, vec4<f32>(0.0), vec4<f32>(6.0));
  let scaled = hard_swish_round_f16(clipped * f32(x_element_t(1.0 / 6.0)));
  return vec4<x_element_t>(hard_swish_round_f16(vec4<f32>(v) * scaled));
}
)";

// built-in function tanh() does not work with large input (f32 88.7 or f16 11.09)
// https://github.com/gpuweb/gpuweb/issues/4458
constexpr const char TanhImpl[] = R"(
fn tanh_v(a: x_value_t) -> x_value_t {
  let expr = exp(-2 * abs(a));
  return sign(a) * (1 - expr) / (1 + expr);
}
)";

constexpr const char EluImpl[] = R"(
fn elu(a: x_element_t) -> x_element_t {
  let alpha = x_element_t(uniforms.attr);
  return select((exp(a) - 1.0) * alpha, a, a >= 0.0);
}

fn elu_v(v: vec4<x_element_t>) -> vec4<x_element_t> {
  return vec4(elu(v.x), elu(v.y), elu(v.z), elu(v.w));
}
)";

constexpr const char QuickGeluImpl[] = R"(
fn quick_gelu_v(a: vec4<x_element_t>) -> vec4<x_element_t> {
  let one = x_element_t(1.0);
  let zero = x_element_t(0.0);
  let alpha_vec = vec4<x_element_t>(x_element_t(uniforms.attr));
  let v = a * alpha_vec;
  var x1 : vec4<x_element_t>;
  for (var i = 0; i < 4; i = i + 1) {
    if (v[i] >= zero) {
      x1[i] = one / (one + exp(-v[i]));
    } else {
      x1[i] = one - one / (one + exp(v[i]));
    }
  }
  return a * x1;
}
)";

// default GELU expression, depending on ErfImpl()
constexpr const char GeluExpr[] = "0.5 * a * (1.0 + erf_v(a * 0.7071067811865475))";

// fast GELU expression, depending on TanhImpl
constexpr const char FastGeluExpr[] = "a * (0.5 + 0.5 * tanh_v(a * (0.035677408136300125 * a * a + 0.7978845608028654)))";

}  // namespace webgpu
}  // namespace onnxruntime
