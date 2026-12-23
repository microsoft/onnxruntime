// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Hand-off between MoEPacked and the kernel captured right after it (the shared-expert down projection when the
// package orders it after the MoE node). The MoEPacked offload wait/finalize kernel is a plain launch, so every
// earlier kernel on the stream has finished once it starts, and it triggers programmatic dependents at its start.
// A kernel launched with programmatic dependent launch directly behind it may therefore read inputs produced before
// the MoE op while the wait still runs, as long as it stores nothing before griddepcontrol.wait.

// Called by MoEPacked right after it launches the wait/finalize kernel; records it if the stream is capturing.
void RecordMoEPackedWaitNode(cudaStream_t stream, const void* output, size_t output_bytes);

// True when `stream` is capturing, its only dependency is the last recorded MoEPacked wait kernel (nothing was
// captured on it since), and [input, input + input_bytes) does not overlap that MoE op's output.
bool DirectlyFollowsMoEPackedWait(cudaStream_t stream, const void* input, size_t input_bytes);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
