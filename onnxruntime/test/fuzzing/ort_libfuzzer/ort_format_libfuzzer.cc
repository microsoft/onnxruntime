// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Fuzzes ORT format (flatbuffers) model loading, then one inference run on the CPU execution provider.

#include <cstddef>
#include <cstdint>

#include "fuzz_session.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  onnxruntime::fuzzing::CreateAndRunSession(data, size, onnxruntime::fuzzing::ModelFormat::kOrt);
  return 0;
}
