// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>

#include "onnxruntime_cxx_api.h"

namespace onnxruntime {
namespace fuzzing {

enum class ModelFormat {
  kOnnx,
  kOrt,
};

// The environment shared by all sessions of a fuzzer process.
Ort::Env& GetEnv();

// Options for fuzzing sessions: CPU execution provider, a single thread and all graph optimizations.
const Ort::SessionOptions& GetSessionOptions(ModelFormat format);

// Creates a CPU inference session from serialized model bytes and, if that succeeds, runs it once with inputs that
// are generated deterministically from the model bytes, so a crashing input always reproduces. Errors that ONNX
// Runtime reports through the API are expected for malformed models and are ignored; memory errors are left to the
// sanitizers.
void CreateAndRunSession(const uint8_t* data, size_t size, ModelFormat format);

}  // namespace fuzzing
}  // namespace onnxruntime
