// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/program_cache_key.h"
#include <cmath>
#include <cstring>
#include "core/platform/env.h"

#include "core/providers/webgpu/string_macros.h"

namespace onnxruntime {
namespace webgpu {

// macro "D" - append to the ostream only in debug build
#ifndef NDEBUG  // if debug build
#define D(str) << str
#else
#define D(str)
#endif

namespace {
// append the info of an input or output to the cachekey
void AppendTensorInfo(OStringStream& ss,
                      const TensorShape& tensor_shape,
                      ProgramVariableDataType var_type,
                      ProgramTensorMetadataDependency dependency,
                      bool& first,
                      uint32_t segments,
                      bool is_buffer_view,
                      size_t buffer_owner) {
  if (first) {
    first = false;
  } else {
    ss << '|';
  }

  if ((dependency & ProgramTensorMetadataDependency::Type) == ProgramTensorMetadataDependency::Type) {
#ifndef NDEBUG  // if debug build
    ss << var_type;
#else
    ss << static_cast<int>(var_type);
#endif
    ss << ';';
  }

  if (segments != 1) {
    ss D("Segs=") << 'S' << segments << ';';
  }
  if (is_buffer_view) {
    ss D("View=") << 'V' << buffer_owner << ';';
  }

  if ((dependency & ProgramTensorMetadataDependency::Shape) == ProgramTensorMetadataDependency::Shape) {
    ss D("Dims=") << tensor_shape.ToString();
  } else if ((dependency & ProgramTensorMetadataDependency::Rank) == ProgramTensorMetadataDependency::Rank) {
    ss D("Rank=") << tensor_shape.NumDimensions();
  }
}
}  // namespace

bool ShouldSpecializeUniforms(const ProgramBase& program) {
  static const auto mode = Env::Default().GetEnvironmentVar("ORT_WEBGPU_STATIC_UNIFORMS");
  if (!(program.SpecializeUniforms() || mode == "3" || (mode == "1" && program.Name() == "Conv2dMM") ||
        (mode == "2" && (program.Name() == "Conv2dMM" || program.Name() == "GroupedConv")))) return false;
  for (const auto& uniform : program.UniformVariables()) {
    if (uniform.data_type == ProgramUniformVariableDataType::Float32) {
      if (uniform.data.size() % sizeof(float) != 0) return false;
      for (size_t offset = 0; offset < uniform.data.size(); offset += sizeof(float)) {
        float value;
        std::memcpy(&value, uniform.data.data() + offset, sizeof(value));
        if (!std::isfinite(value) || std::fpclassify(value) == FP_SUBNORMAL) return false;
      }
    } else if (uniform.data_type == ProgramUniformVariableDataType::Float16) {
      if (uniform.data.size() % sizeof(uint16_t) != 0) return false;
      for (size_t offset = 0; offset < uniform.data.size(); offset += sizeof(uint16_t)) {
        uint16_t bits;
        std::memcpy(&bits, uniform.data.data() + offset, sizeof(bits));
        if ((bits & 0x7c00u) == 0x7c00u || ((bits & 0x7c00u) == 0 && (bits & 0x03ffu) != 0)) return false;
      }
    }
  }
  return true;
}

std::string CalculateProgramCacheKey(const ProgramBase& program,
                                     std::span<uint32_t> inputs_segments,
                                     std::span<uint32_t> outputs_segments) {
  SS(ss, kStringInitialSizeCacheKey);

  // final key format:
  // <KEY>=<PROGRAM_NAME>[<CUSTOM_CACHE_HINT>]:<WORKGROUP_SIZE>:<SUBGROUP_SIZE>:<UNIFORMS>:<INPUTS_INFO>
  //
  // <CUSTOM_CACHE_HINT> = <HINT_0>|<HINT_1>|...
  // <WORKGROUP_SIZE>    = <X_IF_OVERRIDDEN>,<Y_IF_OVERRIDDEN>,<Z_IF_OVERRIDDEN>
  // <SUBGROUP_SIZE>     = <SUBGROUP_SIZE_IF_OVERRIDDEN>
  // <UNIFORMS>          = <UNIFORMS_INFO_0>|<UNIFORMS_INFO_1>|...
  // <UNIFORMS_INFO_i>   = <UNIFORM_LENGTH>
  // <INPUTS_INFO>       = <INPUTS_INFO_0>|<INPUTS_INFO_1>|...
  // <INPUTS_INFO_i>     = <TENSOR_ELEMENT_TYPE_OR_EMPTY>;<TENSOR_SEGMENTS_OR_EMPTY>;<TENSOR_SHAPE_OR_RANK_OR_EMPTY>
  ss << program.Name();
  if (program.UseSubgroupId()) {
    ss << "[SubgroupId]";
  }

  // append custom cache hint if any
  if (auto& hint = program.CacheHint(); !hint.empty()) {
    ss << '[' D("CacheHint=") << hint << ']';
  }

  // append workgroup size if overridden
  if (auto x = program.WorkgroupSizeX(), y = program.WorkgroupSizeY(), z = program.WorkgroupSizeZ();
      x != 0 || y != 0 || z != 0) {
    ss << ":" D("WorkgroupSize=");
    // only append non-zero values. zero values are considered as use default
    if (x > 0) {
      ss << x;
    }
    ss << ",";
    if (y > 0) {
      ss << y;
    }
    ss << ",";
    if (z > 0) {
      ss << z;
    }
  }

  // append the requested subgroup size (subgroup-size-control) if any
  if (auto subgroup_size = program.SubgroupSize(); subgroup_size != 0) {
    ss << ":" D("SubgroupSize=") << subgroup_size;
  }

  ss << ":" D("UniformSizes=");
  bool first = true;
  for (const auto& uniform : program.UniformVariables()) {
    if (first) {
      first = false;
    } else {
      ss << "|";
    }
    if (uniform.length > 0) {
      ss << uniform.length;
    }
  }

  ss << ":" D("Inputs=");
  first = true;
  for (size_t i = 0; i < program.Inputs().size(); i++) {
    const auto& input = program.Inputs()[i];
    AppendTensorInfo(ss,
                     input.use_override_shape ? input.override_shape : input.tensor->Shape(),
                     input.var_type,
                     input.dependency,
                     first,
                     inputs_segments[i],
                     input.is_buffer_view,
                     program.InputBufferOwner(i));
  }

  ss << ":" D("Outputs=");
  first = true;
  for (size_t i = 0; i < program.Outputs().size(); i++) {
    const auto& output = program.Outputs()[i];
    AppendTensorInfo(ss,
                     output.use_override_shape ? output.override_shape : output.tensor->Shape(),
                     output.var_type,
                     output.dependency,
                     first,
                     outputs_segments[i],
                     output.is_buffer_view,
                     program.OutputBufferOwner(i));
  }

  if (!program.Indices().empty()) {
    ss << ":" D("Indices=");
    first = true;
    for (const auto& indices_shape : program.Indices()) {
      if (first) {
        first = false;
      } else {
        ss << '|';
      }
      ss D("Rank=") << indices_shape.NumDimensions();
    }
  }

  if (ShouldSpecializeUniforms(program)) {
    ss << ":StaticUniforms:";
    constexpr char hex[] = "0123456789abcdef";
    for (const auto& uniform : program.UniformVariables()) {
      ss << static_cast<int>(uniform.data_type) << ',' << uniform.length << '=';
      for (uint8_t byte : uniform.data) ss << hex[byte >> 4] << hex[byte & 15];
      ss << ';';
    }
    for (const auto& input : program.Inputs()) {
      ss << (input.use_override_shape ? input.override_shape : input.tensor->Shape()).ToString()
         << '@' << input.buffer_offset_in_elements << ';';
    }
    ss << ':';
    for (const auto& output : program.Outputs()) {
      ss << (output.use_override_shape ? output.override_shape : output.tensor->Shape()).ToString()
         << '@' << output.buffer_offset_in_elements << ';';
    }
    ss << ':';
    for (const auto& indices : program.Indices()) ss << indices.ToString() << ';';
  }
  return SS_GET(ss);
}

}  // namespace webgpu
}  // namespace onnxruntime
