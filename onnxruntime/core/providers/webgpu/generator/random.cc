// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/generator/random.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "core/common/float16.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"

namespace onnxruntime {
namespace webgpu {

namespace {

uint64_t SeedAttributeToUint64(float seed) noexcept {
  // 2^64 (18446744073709551616.0f) is exact in IEEE-754 binary32; values strictly below it convert
  // to uint64_t without undefined behavior and match CUDA EP's integer seed conversion.
  constexpr float kTwoPow64 = 18446744073709551616.0f;
  if (std::isfinite(seed) && seed >= 0.0f && seed < kTwoPow64) {
    return static_cast<uint64_t>(seed);
  }
  return static_cast<uint64_t>(std::bit_cast<uint32_t>(seed));
}

TensorShape ParseShapeAttribute(const OpKernelInfo& info) {
  TensorShapeVector shape_dims;
  ORT_THROW_IF_ERROR(info.GetAttrs("shape", shape_dims));
  for (int64_t dim : shape_dims) {
    ORT_ENFORCE(dim >= 0, "Invalid negative dimension in shape attribute: ", dim);
  }
  return TensorShape(shape_dims);
}

float StepDownFloat16(MLFloat16 value) noexcept {
  constexpr uint16_t kSignMask = 0x8000u;
  constexpr uint16_t kPosInfBits = 0x7C00u;
  constexpr uint16_t kMaxFiniteBits = 0x7BFFu;        // +65504.0
  constexpr uint16_t kMinFiniteBits = 0xFBFFu;        // -65504.0
  constexpr uint16_t kNegMinSubnormalBits = 0x8001u;  // -2^-24

  const uint16_t bits = value.val;
  if (bits == kPosInfBits) {
    return MLFloat16::FromBits(kMaxFiniteBits).ToFloat();
  }
  if ((bits & static_cast<uint16_t>(~kSignMask)) == 0u) {
    return MLFloat16::FromBits(kNegMinSubnormalBits).ToFloat();
  }
  if ((bits & kSignMask) == 0u) {
    return MLFloat16::FromBits(static_cast<uint16_t>(bits - 1u)).ToFloat();
  }
  if (bits >= kMinFiniteBits) {
    return MLFloat16::FromBits(kMinFiniteBits).ToFloat();
  }
  return MLFloat16::FromBits(static_cast<uint16_t>(bits + 1u)).ToFloat();
}

float StepUpFloat16(MLFloat16 value) noexcept {
  constexpr uint16_t kSignMask = 0x8000u;
  constexpr uint16_t kNegInfBits = 0xFC00u;
  constexpr uint16_t kMaxFiniteBits = 0x7BFFu;        // +65504.0
  constexpr uint16_t kMinFiniteBits = 0xFBFFu;        // -65504.0
  constexpr uint16_t kPosMinSubnormalBits = 0x0001u;  // +2^-24

  const uint16_t bits = value.val;
  if (bits == kNegInfBits) {
    return MLFloat16::FromBits(kMinFiniteBits).ToFloat();
  }
  if ((bits & static_cast<uint16_t>(~kSignMask)) == 0u) {
    return MLFloat16::FromBits(kPosMinSubnormalBits).ToFloat();
  }
  if ((bits & kSignMask) != 0u) {
    const uint16_t next_bits = static_cast<uint16_t>(bits - 1u);
    return (next_bits == kSignMask) ? 0.0f : MLFloat16::FromBits(next_bits).ToFloat();
  }
  if (bits >= kMaxFiniteBits) {
    return MLFloat16::FromBits(kMaxFiniteBits).ToFloat();
  }
  return MLFloat16::FromBits(static_cast<uint16_t>(bits + 1u)).ToFloat();
}

constexpr int kSmallSpanShift = 64;
constexpr int kSampleBits = 24;

struct NormalParams {
  float scale;
  float bias;
  RandomScaleMode scale_mode;
};

NormalParams ComputeNormalParams(float mean, float scale, int32_t dtype) noexcept {
  const float normalized_mean = (mean == 0.0f) ? 0.0f : mean;
  const float normalized_scale = (scale == 0.0f) ? 0.0f : scale;
  NormalParams params{
      /*scale=*/normalized_scale,
      /*bias=*/normalized_mean,
      /*scale_mode=*/RandomScaleMode::kDirect,
  };
  if (dtype != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
    return params;
  }

  constexpr float kFltMin = std::numeric_limits<float>::min();      // 2^-126
  const float min_direct_scale = std::ldexp(kFltMin, kSampleBits);  // 2^-102
  const float max_scaled_mean =
      std::ldexp(std::numeric_limits<float>::max(), -(kSmallSpanShift + 1));  // ~2^63
  const bool is_subnormal_mean = (normalized_mean != 0.0f) && (std::fabs(normalized_mean) < kFltMin);
  const bool needs_pow2_scale =
      (normalized_scale == 0.0f && is_subnormal_mean) ||
      (normalized_scale > 0.0f && normalized_scale < min_direct_scale);
  if (needs_pow2_scale && std::fabs(normalized_mean) <= max_scaled_mean) {
    params.scale_mode = RandomScaleMode::kScaledPow2;
    params.scale = static_cast<float>(std::ldexp(static_cast<double>(normalized_scale), kSmallSpanShift));
    params.bias = static_cast<float>(std::ldexp(static_cast<double>(normalized_mean), kSmallSpanShift));
  }
  return params;
}

struct UniformParams {
  float scale;
  float bias;
  float min_val;
  float max_val;
  float zero_replacement;
  RandomScaleMode scale_mode;
  bool has_valid_fp16_range;
};

UniformParams ComputeUniformParams(float low, float high, int32_t dtype) noexcept {
  UniformParams params{
      /*scale=*/high - low,
      /*bias=*/low,
      /*min_val=*/-std::numeric_limits<float>::infinity(),
      /*max_val=*/std::numeric_limits<float>::infinity(),
      /*zero_replacement=*/0.0f,
      /*scale_mode=*/RandomScaleMode::kDirect,
      /*has_valid_fp16_range=*/true,
  };
  if (!std::isfinite(low) || !std::isfinite(high) || !(low <= high)) {
    params.has_valid_fp16_range = false;
    return params;
  }

  if (low == high) {
    constexpr float kMaxF16 = 65504.0f;
    constexpr float kMinF16 = -65504.0f;
    constexpr float kFltMin = std::numeric_limits<float>::min();
    const float const_val = (low == 0.0f) ? 0.0f : low;
    params.scale = 0.0f;
    params.zero_replacement = 0.0f;
    if (dtype == ONNX_NAMESPACE::TensorProto_DataType_FLOAT && const_val != 0.0f && std::fabs(const_val) < kFltMin) {
      const float scaled_const = static_cast<float>(std::ldexp(static_cast<double>(const_val), kSmallSpanShift));
      params.scale_mode = RandomScaleMode::kScaledPow2;
      params.bias = scaled_const;
      params.min_val = scaled_const;
      params.max_val = scaled_const;
    } else {
      params.scale_mode = RandomScaleMode::kDirect;
      params.bias = const_val;
      params.min_val = const_val;
      params.max_val = const_val;
    }
    if (dtype == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
      params.has_valid_fp16_range = (const_val >= kMinF16 && const_val <= kMaxF16);
    }
    return params;
  }

  const float span = high - low;
  const double low_d = static_cast<double>(low);
  const double high_d = static_cast<double>(high);
  const double span_d = high_d - low_d;
  const double min_direct_span_d =
      std::ldexp(static_cast<double>(std::numeric_limits<float>::min()), 24);  // 2^-102
  if (!std::isfinite(span)) {
    // D3D12 disables IEEE strictness (`d3d_disable_ieee_strictness`), emitting `fast` math flags in DXIL
    // that allow driver compilers to reassociate `(1 - u) * low + u * high` into `low + u * (high - low)`,
    // overflowing `high - low` to +Inf. Center the 24-bit sample in integer arithmetic instead so the
    // float path is a single FMA `sample * step + mid` with no reassociable terms.
    params.scale_mode = RandomScaleMode::kCenteredInt;
    const float mid = static_cast<float>(0.5 * (low_d + high_d));
    float step = static_cast<float>(std::ldexp(span_d, -24));
    while (step > 0.0f &&
           (!std::isfinite(-std::ldexp(step, 23) + mid) ||
            !std::isfinite(std::ldexp(step, 23) + mid))) {
      step = std::nextafter(step, 0.0f);
    }
    params.scale = step;
    params.bias = mid;
  } else if (span_d < min_direct_span_d) {
    // Pre-scale `span` by `2^(64 - 24)` (`>= 2^-109 >> FLT_MIN`) and clamp in the `2^64`-scaled domain
    // so there is no reassociable two-multiply product and all `f32` `min`/`max` operands stay normal
    // (`>= 2^-85`) before `unscale_pow2_64`. Computing `span_d` in double also avoids flushing
    // normal-bound differences on host CPUs with FTZ set.
    params.scale_mode = RandomScaleMode::kScaledPow2;
    params.scale = static_cast<float>(std::ldexp(span_d, kSmallSpanShift - kSampleBits));
    params.bias = static_cast<float>(std::ldexp(low_d, kSmallSpanShift));
  } else {
    // Pre-scale by `2^-24` on the host so the shader performs a single FMA `sample * scale + bias`,
    // preventing fast-math reassociation into `(f32(r >> 8u) * span) * 2^-24` (overflows when `span > 2^104`).
    params.scale_mode = RandomScaleMode::kDirect;
    params.scale = std::ldexp(span, -kSampleBits);
    params.bias = low;
  }

  float min_normal = std::numeric_limits<float>::min();
  if (dtype == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
    constexpr float kMaxF16 = 65504.0f;
    constexpr float kMinF16 = -65504.0f;
    min_normal = MLFloat16::FromBits(0x0400u).ToFloat();  // 2^-14
    params.has_valid_fp16_range = false;
    if (low <= kMaxF16 && high > kMinF16) {
      const MLFloat16 low_f16(low);
      const float cand_min = (low_f16.IsFinite() && low_f16.ToFloat() >= low)
                                 ? ((low_f16.ToFloat() == 0.0f) ? 0.0f : low_f16.ToFloat())
                                 : StepUpFloat16(low_f16);
      const MLFloat16 high_f16(high);
      const float cand_max = (high_f16.IsFinite() && high_f16.ToFloat() < high)
                                 ? high_f16.ToFloat()
                                 : StepDownFloat16(high_f16);
      if (cand_min <= cand_max) {
        params.min_val = cand_min;
        params.max_val = cand_max;
        params.has_valid_fp16_range = true;
      }
    }
    if (!params.has_valid_fp16_range) {
      return params;
    }
  } else {
    params.min_val = (low == 0.0f) ? 0.0f : low;
    params.max_val = std::nextafter(high, low);
  }

  if (params.scale_mode == RandomScaleMode::kScaledPow2) {
    // Clamp in the 2^64-scaled domain where every non-zero float32 endpoint is normal (>= 2^-85),
    // avoiding FTZ/DAZ flushing in min/max/== before `unscale_pow2_64` produces the final IEEE-754 bits.
    params.min_val = static_cast<float>(std::ldexp(static_cast<double>(params.min_val), kSmallSpanShift));
    params.max_val = static_cast<float>(std::ldexp(static_cast<double>(params.max_val), kSmallSpanShift));
  } else {
    // Only replace values that flush to zero on FTZ GPUs when 0 is excluded from [low, high),
    // clamped outputs can actually reach the subnormal band (-min_normal, +min_normal),
    // and a normal representable replacement exists within [low, high).
    float max_upper_clamped = params.max_val;
    if (params.scale_mode == RandomScaleMode::kDirect) {
      constexpr float kMaxIntSample = static_cast<float>((1u << kSampleBits) - 1u);
      const float upper_raw = std::fmax(kMaxIntSample * params.scale + params.bias,
                                        std::fma(kMaxIntSample, params.scale, params.bias));
      max_upper_clamped = std::fmin(params.max_val, upper_raw);
    }
    if (high <= 0.0f && max_upper_clamped > -min_normal && low <= -min_normal && -min_normal < high) {
      params.zero_replacement = -min_normal;
    } else if (low > 0.0f && params.min_val < min_normal && low <= min_normal && min_normal < high) {
      params.zero_replacement = min_normal;
    }
  }

  return params;
}

}  // namespace

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    RandomNormal,
    kOnnxDomain,
    1, 21,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes()),
    RandomNormal);

ONNX_OPERATOR_KERNEL_EX(
    RandomNormal,
    kOnnxDomain,
    22,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes()),
    RandomNormal);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    RandomNormalLike,
    kOnnxDomain,
    1, 21,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", DataTypeImpl::AllFixedSizeTensorTypes())
        .TypeConstraint("T2", WebGpuSupportedFloatTypes()),
    RandomNormalLike);

ONNX_OPERATOR_KERNEL_EX(
    RandomNormalLike,
    kOnnxDomain,
    22,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", DataTypeImpl::AllFixedSizeTensorTypes())
        .TypeConstraint("T2", WebGpuSupportedFloatTypes()),
    RandomNormalLike);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    RandomUniform,
    kOnnxDomain,
    1, 21,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes()),
    RandomUniform);

ONNX_OPERATOR_KERNEL_EX(
    RandomUniform,
    kOnnxDomain,
    22,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes()),
    RandomUniform);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    RandomUniformLike,
    kOnnxDomain,
    1, 21,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", DataTypeImpl::AllFixedSizeTensorTypes())
        .TypeConstraint("T2", WebGpuSupportedFloatTypes()),
    RandomUniformLike);

ONNX_OPERATOR_KERNEL_EX(
    RandomUniformLike,
    kOnnxDomain,
    22,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", DataTypeImpl::AllFixedSizeTensorTypes())
        .TypeConstraint("T2", WebGpuSupportedFloatTypes()),
    RandomUniformLike);

Status RandomProgram::GenerateShaderCode(ShaderHelper& sh) const {
  const auto& output = sh.AddOutput("output", ShaderUsage::UseElementTypeAlias);
  const bool vectorized = NumberOfComponents(Outputs()[0].var_type) == 4;

  // WGSL lacks a 64-bit integer type, so compute the 32x32->64-bit unsigned product for
  // Philox-4x32-10 using 16-bit halves.
  sh.AdditionalImplementation() << R"WGSL(
struct MulHiLo32 {
  hi: u32,
  lo: u32,
};

fn mulhilo32(a: u32, b: u32) -> MulHiLo32 {
  let a0 = a & 0xFFFFu;
  let a1 = a >> 16u;
  let b0 = b & 0xFFFFu;
  let b1 = b >> 16u;
  let p0 = a0 * b0;
  let p1 = a0 * b1;
  let p2 = a1 * b0;
  let p3 = a1 * b1;
  let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
  let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
  let lo = a * b;
  return MulHiLo32(hi, lo);
}

fn philox4x32_10(counter: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
  var ctr = counter;
  var key = key_in;
  for (var round = 0u; round < 10u; round = round + 1u) {
    let m0 = mulhilo32(0xD2511F53u, ctr.x);
    let m1 = mulhilo32(0xCD9E8D57u, ctr.z);
    ctr = vec4<u32>(m1.hi ^ ctr.y ^ key.x, m1.lo, m0.hi ^ ctr.w ^ key.y, m0.lo);
    key = vec2<u32>(key.x + 0x9E3779B9u, key.y + 0xBB67AE85u);
  }
  return ctr;
}
)WGSL";

  ORT_RETURN_IF(distribution_ == RandomDistribution::Normal && scale_mode_ == RandomScaleMode::kCenteredInt,
                "kCenteredInt is only supported for RandomUniform.");

  if (scale_mode_ == RandomScaleMode::kScaledPow2) {
    static_assert(kSmallSpanShift == 64, "unscale_pow2_64 assumes kSmallSpanShift == 64.");
    sh.AdditionalImplementation() << R"WGSL(
// Unscale by 2^-64 via integer IEEE-754 bit manipulation so fast-math compilers cannot
// distribute a 2^-64 float multiply back into `sample * scale + bias`.
fn unscale_pow2_64(scaled: vec4<f32>) -> vec4<f32> {
  let bits = bitcast<vec4<u32>>(scaled);
  let sign = bits & vec4<u32>(0x80000000u);
  let exp = (bits >> vec4<u32>(23u)) & vec4<u32>(0xFFu);
  let norm_bits = bits - vec4<u32>(64u << 23u);
  let s = clamp(vec4<u32>(65u) - min(exp, vec4<u32>(65u)), vec4<u32>(1u), vec4<u32>(25u));
  let full_mant = vec4<u32>(0x00800000u) | (bits & vec4<u32>(0x007FFFFFu));
  let q_sub = full_mant >> s;
  let rem = full_mant & ((vec4<u32>(1u) << s) - vec4<u32>(1u));
  let half_way = vec4<u32>(1u) << (s - vec4<u32>(1u));
  let round_up = select(select(vec4<u32>(0u), q_sub & vec4<u32>(1u), rem == half_way),
                        vec4<u32>(1u),
                        rem > half_way);
  let sub_bits = sign | (q_sub + round_up);
  let out_bits = select(select(sign, sub_bits, exp >= vec4<u32>(41u)),
                        norm_bits,
                        exp > vec4<u32>(64u));
  return bitcast<vec4<f32>>(out_bits);
}
)WGSL";
  }

  auto& body = sh.MainFunctionBody();
  body << sh.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.vec_size")
       << "  let key = vec2<u32>(uniforms.seed_lo, uniforms.seed_hi);\n"
       << "  let ctr = vec4<u32>(uniforms.offset_lo, uniforms.offset_hi, global_idx, 0u);\n"
       << "  let r = philox4x32_10(ctr, key);\n";

  if (distribution_ == RandomDistribution::Normal) {
    // Shift u1/u2 into (0, 1] and clamp -2*log(u) to >= 0 so Box-Muller cannot produce Inf or NaN.
    body << "  let u1 = (f32(r.x) + 0.5) * 2.3283064365386963e-10;\n"
         << "  let u2 = (f32(r.z) + 0.5) * 2.3283064365386963e-10;\n"
         << "  let theta1 = f32(r.y >> 8u) * (6.283185307179586 / 16777216.0);\n"
         << "  let theta2 = f32(r.w >> 8u) * (6.283185307179586 / 16777216.0);\n"
         << "  let radius1 = sqrt(max(0.0, -2.0 * log(u1)));\n"
         << "  let radius2 = sqrt(max(0.0, -2.0 * log(u2)));\n"
         << "  let z = vec4<f32>(radius1 * cos(theta1),\n"
         << "                    radius1 * sin(theta1),\n"
         << "                    radius2 * cos(theta2),\n"
         << "                    radius2 * sin(theta2));\n";
    if (scale_mode_ == RandomScaleMode::kScaledPow2) {
      body << "  let out_values = vec4<output_element_t>(unscale_pow2_64(z * uniforms.scale + uniforms.bias));\n";
    } else {
      body << "  let out_values = vec4<output_element_t>(z * uniforms.scale + uniforms.bias);\n";
    }
  } else {
    if (scale_mode_ == RandomScaleMode::kCenteredInt) {
      body << "  let sample = vec4<f32>(vec4<i32>(r >> vec4<u32>(8u)) - vec4<i32>(8388608i));\n"
           << "  let raw = sample * uniforms.scale + uniforms.bias;\n"
           << "  let clamped = min(max(raw, vec4<f32>(uniforms.min_val)), vec4<f32>(uniforms.max_val));\n";
    } else if (scale_mode_ == RandomScaleMode::kScaledPow2) {
      body << "  let sample = vec4<f32>(r >> vec4<u32>(8u));\n"
           << "  let scaled_raw = sample * uniforms.scale + uniforms.bias;\n"
           << "  let scaled_clamped = min(max(scaled_raw, vec4<f32>(uniforms.min_val)), vec4<f32>(uniforms.max_val));\n"
           << "  let clamped = unscale_pow2_64(scaled_clamped);\n";
    } else {
      body << "  let sample = vec4<f32>(r >> vec4<u32>(8u));\n"
           << "  let raw = sample * uniforms.scale + uniforms.bias;\n"
           << "  let clamped = min(max(raw, vec4<f32>(uniforms.min_val)), vec4<f32>(uniforms.max_val));\n";
    }
    if (has_zero_replacement_) {
      body << "  let converted = vec4<output_element_t>(clamped);\n"
           << "  let out_values = select(converted, vec4<output_element_t>(output_element_t(uniforms.zero_replacement)),\n"
           << "                          vec4<f32>(converted) == vec4<f32>(0.0));\n";
    } else {
      body << "  let out_values = vec4<output_element_t>(clamped);\n";
    }
  }

  if (vectorized) {
    body << "  " << output.SetByOffset("global_idx", "out_values") << "\n";
  } else {
    body << "  let base = global_idx * 4u;\n"
         << "  " << output.SetByOffset("base", "out_values.x") << "\n"
         << "  if (base + 1u < uniforms.output_size) {\n"
         << "    " << output.SetByOffset("base + 1u", "out_values.y") << "\n"
         << "  }\n"
         << "  if (base + 2u < uniforms.output_size) {\n"
         << "    " << output.SetByOffset("base + 2u", "out_values.z") << "\n"
         << "  }\n"
         << "  if (base + 3u < uniforms.output_size) {\n"
         << "    " << output.SetByOffset("base + 3u", "out_values.w") << "\n"
         << "  }\n";
  }

  return Status::OK();
}

RandomBase::RandomBase(const OpKernelInfo& info) {
  float seed = 0.0f;
  if (info.GetAttr<float>("seed", &seed).IsOK()) {
    generator_.emplace(SeedAttributeToUint64(seed));
  }

  int64_t dtype = 0;
  if (info.GetAttr<int64_t>("dtype", &dtype).IsOK()) {
    ORT_ENFORCE(dtype >= std::numeric_limits<int>::min() &&
                    dtype <= std::numeric_limits<int>::max() &&
                    ONNX_NAMESPACE::TensorProto::DataType_IsValid(static_cast<int>(dtype)) &&
                    dtype != ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED,
                "Invalid dtype of ", dtype);
    dtype_ = static_cast<ONNX_NAMESPACE::TensorProto::DataType>(dtype);
  }
}

Status RandomBase::ComputeRandom(ComputeContext& context,
                                 const TensorShape& shape,
                                 int32_t dtype,
                                 RandomDistribution distribution,
                                 float scale,
                                 float bias,
                                 float min_val,
                                 float max_val,
                                 float zero_replacement,
                                 RandomScaleMode scale_mode) const {
  ORT_RETURN_IF_NOT(dtype == ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
                        dtype == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16,
                    "WebGPU Random operators only support FLOAT and FLOAT16 output types, got: ", dtype);

  const int64_t size = shape.Size();
  ORT_RETURN_IF_NOT(size >= 0, "Invalid negative output tensor size: ", size);
  ORT_RETURN_IF_NOT(size <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                    "Random output tensor size exceeds WebGPU supported maximum: ", size);

  Tensor* output_tensor = context.Output(0, shape);
  ORT_RETURN_IF(output_tensor == nullptr, "Failed to allocate output tensor.");
  ORT_RETURN_IF_NOT(output_tensor->GetElementType() == dtype,
                    "Output tensor element type (", output_tensor->GetElementType(),
                    ") does not match target dtype (", dtype, ").");

  if (size == 0) {
    return Status::OK();
  }

  const uint32_t output_size = static_cast<uint32_t>(size);
  const uint32_t vec_size = static_cast<uint32_t>((static_cast<uint64_t>(output_size) + 3u) / 4u);

  const auto [seed, offset] = GetPhiloxGenerator().NextPhiloxSeeds(1);
  const uint32_t seed_lo = static_cast<uint32_t>(seed);
  const uint32_t seed_hi = static_cast<uint32_t>(seed >> 32);
  const uint32_t offset_lo = static_cast<uint32_t>(offset);
  const uint32_t offset_hi = static_cast<uint32_t>(offset >> 32);

  const bool has_zero_replacement = (distribution == RandomDistribution::Uniform) && (zero_replacement != 0.0f);
  RandomProgram program{distribution, scale_mode, has_zero_replacement};
  if (distribution == RandomDistribution::Uniform) {
    program.CacheHint(static_cast<uint32_t>(scale_mode), has_zero_replacement ? 1 : 0);
  } else {
    program.CacheHint(static_cast<uint32_t>(scale_mode));
  }
  if (output_size % 4u == 0u) {
    program.AddOutput({output_tensor,
                       ProgramTensorMetadataDependency::Type,
                       TensorShape{static_cast<int64_t>(vec_size)},
                       4});
  } else {
    program.AddOutput({output_tensor, ProgramTensorMetadataDependency::Type});
  }

  program
      .SetDispatchGroupSize((vec_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
      .AddUniformVariables({{vec_size},
                            {output_size},
                            {seed_lo},
                            {seed_hi},
                            {offset_lo},
                            {offset_hi},
                            {scale},
                            {bias},
                            {min_val},
                            {max_val},
                            {zero_replacement}});

  return context.RunProgram(program);
}

Status RandomBase::ComputeNormal(ComputeContext& context,
                                 const TensorShape& shape,
                                 int32_t dtype,
                                 float mean,
                                 float scale) const {
  if (!std::isfinite(mean) || !std::isfinite(scale) || !(scale >= 0.0f)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "WebGPU RandomNormal requires finite mean and finite scale >= 0, got mean=",
                           mean, ", scale=", scale, ".");
  }
  const NormalParams params = ComputeNormalParams(mean, scale, dtype);
  return ComputeRandom(context, shape, dtype, RandomDistribution::Normal, params.scale, params.bias,
                       -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), 0.0f,
                       params.scale_mode);
}

Status RandomBase::ComputeUniform(ComputeContext& context,
                                  const TensorShape& shape,
                                  int32_t dtype,
                                  float low,
                                  float high) const {
  if (!std::isfinite(low) || !std::isfinite(high) || !(low <= high)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "WebGPU RandomUniform requires finite bounds with low <= high, got [",
                           low, ", ", high, ").");
  }
  const UniformParams params = ComputeUniformParams(low, high, dtype);
  if (shape.Size() > 0 && !params.has_valid_fp16_range) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "WebGPU RandomUniform interval [", low, ", ", high,
                           ") contains no finite FLOAT16 value.");
  }
  return ComputeRandom(context, shape, dtype, RandomDistribution::Uniform,
                       params.scale, params.bias, params.min_val, params.max_val,
                       params.zero_replacement, params.scale_mode);
}

RandomNormal::RandomNormal(const OpKernelInfo& info)
    : WebGpuKernel(info),
      RandomBase(info),
      shape_(ParseShapeAttribute(info)),
      mean_(info.GetAttrOrDefault<float>("mean", 0.0f)),
      scale_(info.GetAttrOrDefault<float>("scale", 1.0f)) {
  SetDTypeIfUndefined(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
}

Status RandomNormal::ComputeInternal(ComputeContext& context) const {
  return ComputeNormal(context, shape_, GetDType(), mean_, scale_);
}

RandomNormalLike::RandomNormalLike(const OpKernelInfo& info)
    : WebGpuKernel(info),
      RandomBase(info),
      mean_(info.GetAttrOrDefault<float>("mean", 0.0f)),
      scale_(info.GetAttrOrDefault<float>("scale", 1.0f)) {}

Status RandomNormalLike::ComputeInternal(ComputeContext& context) const {
  const Tensor* input_tensor = context.Input(0);
  ORT_RETURN_IF(input_tensor == nullptr, "X input is not available.");

  int32_t dtype = GetDType();
  if (dtype == ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED) {
    dtype = input_tensor->GetElementType();
  }

  return ComputeNormal(context, input_tensor->Shape(), dtype, mean_, scale_);
}

RandomUniform::RandomUniform(const OpKernelInfo& info)
    : WebGpuKernel(info),
      RandomBase(info),
      shape_(ParseShapeAttribute(info)),
      low_(info.GetAttrOrDefault<float>("low", 0.0f)),
      high_(info.GetAttrOrDefault<float>("high", 1.0f)) {
  SetDTypeIfUndefined(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
}

Status RandomUniform::ComputeInternal(ComputeContext& context) const {
  return ComputeUniform(context, shape_, GetDType(), low_, high_);
}

RandomUniformLike::RandomUniformLike(const OpKernelInfo& info)
    : WebGpuKernel(info),
      RandomBase(info),
      low_(info.GetAttrOrDefault<float>("low", 0.0f)),
      high_(info.GetAttrOrDefault<float>("high", 1.0f)) {}

Status RandomUniformLike::ComputeInternal(ComputeContext& context) const {
  const Tensor* input_tensor = context.Input(0);
  ORT_RETURN_IF(input_tensor == nullptr, "X input is not available.");

  int32_t dtype = GetDType();
  if (dtype == ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED) {
    dtype = input_tensor->GetElementType();
  }

  return ComputeUniform(context, input_tensor->Shape(), dtype, low_, high_);
}

}  // namespace webgpu
}  // namespace onnxruntime
