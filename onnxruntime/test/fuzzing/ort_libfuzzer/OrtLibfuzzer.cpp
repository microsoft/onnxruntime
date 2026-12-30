// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Fuzzes ONNX model loading: protobuf parsing, graph resolution and shape inference, graph optimizations,
// partitioning and kernel creation, then one inference run on the CPU execution provider.

#include <cstddef>
#include <cstdint>

#include "fuzz_session.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  onnxruntime::fuzzing::CreateAndRunSession(data, size, onnxruntime::fuzzing::ModelFormat::kOnnx);
  return 0;
}
