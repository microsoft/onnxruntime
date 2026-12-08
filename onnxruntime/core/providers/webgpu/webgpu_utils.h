// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/common/common.h"
#include "core/common/logging/logging.h"
#include "core/framework/tensor.h"
#include "core/framework/tensor_shape.h"
#include "core/providers/webgpu/webgpu_external_header.h"
#include "core/providers/webgpu/nn/fuse_utils.h"

namespace onnxruntime {
namespace webgpu {

class ShaderVariableHelper;

// Logs a message from a path that must not throw, such as a destructor. Uses `logger` if it is not null and the default
// logger otherwise, and drops the message if there is no default logger.
template <::onnxruntime::logging::Severity kSeverity, typename LoggerT, typename... Args>
void LogNoThrow(const LoggerT* logger, const Args&... args) noexcept {
  using ::onnxruntime::logging::Severity;
  static_assert(kSeverity == Severity::kVERBOSE || kSeverity == Severity::kINFO || kSeverity == Severity::kWARNING ||
                kSeverity == Severity::kERROR);
  ORT_TRY {
    const std::string message = MakeString(args...);
    const auto log = [&message](const auto& target) {
      if constexpr (kSeverity == Severity::kERROR) {
        LOGS(target, ERROR) << message;
      } else if constexpr (kSeverity == Severity::kWARNING) {
        LOGS(target, WARNING) << message;
      } else if constexpr (kSeverity == Severity::kINFO) {
        LOGS(target, INFO) << message;
      } else {
        LOGS(target, VERBOSE) << message;
      }
    };

    if (logger != nullptr) {
      log(*logger);
    } else if (logging::LoggingManager::HasDefaultLogger()) {
      log(logging::LoggingManager::DefaultLogger());
    }
  }
  ORT_CATCH(...) {
  }
}

template <::onnxruntime::logging::Severity kSeverity, typename... Args>
void LogDefaultNoThrow(const Args&... args) noexcept {
  LogNoThrow<kSeverity>(static_cast<const logging::Logger*>(nullptr), args...);
}

template <typename T>
inline T CeilDiv(T numerator, T denominator) {
  static_assert(std::is_integral_v<T>, "CeilDiv requires integral operands.");
  ORT_ENFORCE(denominator > 0, "CeilDiv requires a positive denominator.");
  if constexpr (std::is_signed_v<T>) {
    ORT_ENFORCE(numerator >= 0, "CeilDiv requires a nonnegative numerator.");
  }
  return numerator / denominator + (numerator % denominator != 0);
}

/**
 * Returns the maximum number of components `N` to be used as `vecN` for the given size.
 */
inline int GetMaxComponents(int64_t size) {
  if (size % 4 == 0) {
    return 4;
  } else if (size % 2 == 0) {
    return 2;
  }
  return 1;
}

/**
 * Returns a string representing a WGSL expression that sums the components of a value T.
 *
 * T can be a scalar S, vec2<S> or vec4<S>.
 */
inline std::string SumVector(std::string x, int components) {
  switch (components) {
    case 1:
      return x;
    case 2:
      return "(" + x + ".x + " + x + ".y" + ")";
    case 4:
      return "(" + x + ".x + " + x + ".y + " + x + ".z + " + x + ".w" + ")";
    default:
      ORT_THROW("Unsupported number of components: ", components);
  }
}

inline std::string MakeScalarOrVectorType(int components, std::string_view data_type) {
  switch (components) {
    case 1:
      return std::string{data_type};
    case 2:
      return MakeStringWithClassicLocale("vec2<", data_type, ">");
    case 3:
      return MakeStringWithClassicLocale("vec3<", data_type, ">");
    case 4:
      return MakeStringWithClassicLocale("vec4<", data_type, ">");
    default:
      ORT_THROW("Unsupported number of components: ", components);
  }
}

TensorShape ReduceShapeByComponents(const TensorShape& shape, int64_t components);

/**
 * Create a reshaped tensor from an existing tensor.
 *
 * The specified new shape must have the same number of elements as the original tensor.
 *
 * The new tensor is a "view" of the original tensor. It uses the same data of the original tensor.
 * The new tensor does not take or share ownership of the underlying data. The original tensor must outlive the new tensor.
 */
inline Tensor CreateTensorView(const Tensor& tensor, const TensorShape& new_shape) {
  ORT_ENFORCE(tensor.Shape().Size() == new_shape.Size(), "Cannot reshape tensor ", tensor.Shape().ToString(), " to ", new_shape.ToString());
  return {tensor.DataType(), new_shape, const_cast<void*>(tensor.DataRaw()), tensor.Location()};
}

/**
 * Create a reinterpreted tensor from an existing tensor with a new data type and shape.
 *
 * The new data type and shape must match the original tensor's storage size.
 *
 * The new tensor is a "view" of the original tensor. It uses the same data of the original tensor.
 * The new tensor does not take or share ownership of the underlying data. The original tensor must outlive the new tensor.
 */
inline Tensor CreateTensorView(const Tensor& tensor, MLDataType new_data_type, const TensorShape& new_shape) {
  auto byte_size = Tensor::CalculateTensorStorageSize(tensor.DataType(), tensor.Shape());
  auto new_byte_size = Tensor::CalculateTensorStorageSize(new_data_type, new_shape);
  ORT_ENFORCE(byte_size == new_byte_size,
              "Cannot reshape tensor ", tensor.Shape().ToString(), " to ", new_shape.ToString(),
              " with data type ", DataTypeImpl::ToString(new_data_type), ". The byte size of the original tensor is ",
              byte_size, " and the byte size of the new tensor is ", new_byte_size);
  return {new_data_type, new_shape, const_cast<void*>(tensor.DataRaw()), tensor.Location()};
}

/**
 * Configuration for Split-K optimization (Conv|MatMul).
 */
class SplitKConfig {
 public:
  SplitKConfig() = default;
  SplitKConfig(
      uint32_t max_batch_size,
      uint32_t split_dim_inner,
      uint32_t min_dim_inner_with_split_k,
      std::initializer_list<std::pair<uint32_t, double>> configs_per_dim_inner_range);

  bool UseSplitK(
      bool is_vec4, ActivationKind activation_kind, uint64_t batch_size,
      uint64_t dim_a_outer, uint64_t dim_b_outer, uint64_t dim_inner,
      bool is_channels_last = true) const;

  uint32_t GetSplitDimInner() const;

 private:
  bool enable_split_k_ = false;
  uint32_t split_dim_inner_ = 0;
  uint32_t min_dim_inner_with_split_k_ = 0;
  uint32_t max_batch_size_ = 0;

  uint32_t GetMaxDimInnerWithSplitK() const;

  struct ConfigAtRange {
    ConfigAtRange(uint32_t max_dim_inner, double rate);
    uint32_t max_dim_inner_with_rate = 0;
    double max_dim_a_outer_x_dim_b_outer_x_batch_size_divides_dim_inner = 0.0;
  };
  std::vector<ConfigAtRange> configs_per_dim_inner_range_;
};

SplitKConfig CreateSplitKConfig(const wgpu::AdapterInfo& adapter_info);
SplitKConfig CreateSplitKConfig(std::string_view vendor, std::string_view architecture);

/**
 * Generates WGSL (WebGPU Shading Language) code for performing an atomic add operation
 * on a non-integer value (e.g., floating-point) in a shader.
 *
 * Since WGSL natively supports atomic operations only on integer types, this function
 * generates code that emulates atomic addition for non-integer types using a compare-and-swap loop.
 *
 * @param output        A reference to the ShaderVariableHelper representing the atomic variable
 *                      to be updated. This encapsulates the variable's name and access logic.
 * @param offset        The offset or index within the atomic variable where the operation is applied.
 * @param output_type   The WGSL type of the value being added (e.g., "f32").
 * @param add_value     The expression or variable representing the value to add.
 * @return              A string containing the generated WGSL code for the atomic add operation.
 */
std::string GenerateAtomicAddNonIntegerCode(const ShaderVariableHelper& output, const std::string& offset, const std::string& output_type, const std::string& add_value);

}  // namespace webgpu
}  // namespace onnxruntime
