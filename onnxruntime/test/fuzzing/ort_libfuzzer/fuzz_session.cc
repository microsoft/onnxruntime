// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "fuzz_session.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "onnxruntime_cxx_api.h"
#include "onnxruntime_session_options_config_keys.h"

namespace onnxruntime {
namespace fuzzing {
namespace {

// Generated inputs are bounded so that a model declaring huge inputs is skipped instead of being reported as an
// out-of-memory or slow input.
constexpr size_t kMaxInputElements = size_t{1} << 16;
constexpr size_t kMaxTotalInputElements = size_t{1} << 18;
// Free dimensions get small sizes; dimensions with the same symbolic name get the same size.
constexpr uint64_t kMaxFreeDimensionSize = 4;

Ort::Env& GetEnv() {
  // Leaked on purpose so that no runtime teardown happens while libFuzzer reports results at exit.
  static Ort::Env* env = new Ort::Env(ORT_LOGGING_LEVEL_FATAL, "onnxruntime_fuzz");
  return *env;
}

Ort::SessionOptions CreateSessionOptions(ModelFormat format) {
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  options.AddConfigEntry(kOrtSessionOptionsConfigLoadModelFormat, format == ModelFormat::kOrt ? "ORT" : "ONNX");
  return options;
}

const Ort::SessionOptions& GetSessionOptions(ModelFormat format) {
  static const Ort::SessionOptions onnx_options = CreateSessionOptions(ModelFormat::kOnnx);
  static const Ort::SessionOptions ort_options = CreateSessionOptions(ModelFormat::kOrt);
  return format == ModelFormat::kOrt ? ort_options : onnx_options;
}

// SplitMix64, seeded from a hash of the model bytes.
class ValueGenerator {
 public:
  ValueGenerator(const uint8_t* data, size_t size) {
    // FNV-1a.
    state_ = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < size; ++i) {
      state_ = (state_ ^ data[i]) * 0x100000001b3ULL;
    }
  }

  uint64_t Next() {
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

 private:
  uint64_t state_;
};

bool IsIntegerType(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
      return true;
    default:
      return false;
  }
}

// Fills a tensor with values that favor edge cases. Integers are zero, small (possibly negative), moderate or
// arbitrary, so that they exercise both plausible and out-of-range indices and sizes. Floating point values are
// arbitrary bit patterns, including NaN and infinity.
void FillTensor(Ort::Value& tensor, ONNXTensorElementDataType type, size_t element_count, ValueGenerator& generator) {
  if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING) {
    // The allocator-created tensor already holds empty strings.
    return;
  }

  const size_t size_in_bytes = tensor.GetTensorSizeInBytes();
  auto* bytes = static_cast<uint8_t*>(tensor.GetTensorMutableRawData());
  if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
    for (size_t i = 0; i < size_in_bytes; ++i) {
      bytes[i] = static_cast<uint8_t>(generator.Next() & 1);
    }
    return;
  }

  if (IsIntegerType(type) && element_count != 0) {
    const size_t element_size = size_in_bytes / element_count;
    for (size_t i = 0; i < element_count; ++i) {
      const uint64_t random = generator.Next();
      uint64_t value;
      switch (random & 3) {
        case 0:
          value = 0;
          break;
        case 1:
          // Two's complement of a value in [-4, 4].
          value = static_cast<uint64_t>(static_cast<int64_t>((random >> 2) % 9) - 4);
          break;
        case 2:
          // Large enough to be out of range for most dimensions, small enough to rarely exhaust memory as a size.
          value = (random >> 2) % 65536;
          break;
        default:
          value = random >> 2;
          break;
      }
      // Little-endian truncation to the element size.
      std::memcpy(bytes + i * element_size, &value, element_size);
    }
    return;
  }

  for (size_t i = 0; i < size_in_bytes; i += sizeof(uint64_t)) {
    const uint64_t random = generator.Next();
    std::memcpy(bytes + i, &random, std::min(sizeof(uint64_t), size_in_bytes - i));
  }
}

void RunSession(Ort::Session& session, ValueGenerator& generator) {
  const size_t input_count = session.GetInputCount();
  const size_t output_count = session.GetOutputCount();
  if (output_count == 0) {
    return;
  }

  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<Ort::AllocatedStringPtr> name_holders;
  std::vector<const char*> input_names;
  std::vector<Ort::Value> input_values;
  std::unordered_map<std::string, int64_t> symbolic_dimension_sizes;
  size_t total_input_elements = 0;

  input_names.reserve(input_count);
  input_values.reserve(input_count);
  for (size_t i = 0; i < input_count; ++i) {
    Ort::TypeInfo type_info = session.GetInputTypeInfo(i);
    if (type_info.GetONNXType() != ONNX_TYPE_TENSOR) {
      // Sequence, map and optional inputs are not generated.
      return;
    }

    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    const ONNXTensorElementDataType type = tensor_info.GetElementType();
    std::vector<int64_t> shape = tensor_info.GetShape();
    std::vector<const char*> symbolic_dimensions = tensor_info.GetSymbolicDimensions();

    size_t element_count = 1;
    for (size_t d = 0; d < shape.size(); ++d) {
      if (shape[d] < 0) {
        auto size = static_cast<int64_t>(1 + generator.Next() % kMaxFreeDimensionSize);
        const char* name = d < symbolic_dimensions.size() ? symbolic_dimensions[d] : nullptr;
        if (name != nullptr && *name != '\0') {
          size = symbolic_dimension_sizes.try_emplace(name, size).first->second;
        }
        shape[d] = size;
      }

      const auto dimension = static_cast<size_t>(shape[d]);
      if (dimension != 0 && element_count > kMaxInputElements / dimension) {
        return;
      }
      element_count *= dimension;
    }

    total_input_elements += element_count;
    if (total_input_elements > kMaxTotalInputElements) {
      return;
    }

    Ort::Value value = Ort::Value::CreateTensor(allocator, shape.data(), shape.size(), type);
    FillTensor(value, type, element_count, generator);

    name_holders.push_back(session.GetInputNameAllocated(i, allocator));
    input_names.push_back(name_holders.back().get());
    input_values.push_back(std::move(value));
  }

  std::vector<const char*> output_names;
  output_names.reserve(output_count);
  for (size_t i = 0; i < output_count; ++i) {
    name_holders.push_back(session.GetOutputNameAllocated(i, allocator));
    output_names.push_back(name_holders.back().get());
  }

  session.Run(Ort::RunOptions{nullptr}, input_names.data(), input_values.data(), input_values.size(),
              output_names.data(), output_names.size());
}

}  // namespace

void CreateAndRunSession(const uint8_t* data, size_t size, ModelFormat format) {
  try {
    Ort::Session session(GetEnv(), data, size, GetSessionOptions(format));
    ValueGenerator generator(data, size);
    RunSession(session, generator);
  } catch (const Ort::Exception&) {
    // ONNX Runtime rejected the model or failed to run it, which is the expected outcome for most inputs.
  }
}

}  // namespace fuzzing
}  // namespace onnxruntime
