// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace engram {

constexpr int kVector = 4;  // elements in 8 bytes
constexpr int kGateThreads = 512;
constexpr int kMaxHidden = kGateThreads * kVector;
constexpr int kTaps = 4;
constexpr int kMaxTreeRows = 32;

template <typename T>
struct Args {
  const T* streams;       // [batch, length, branches * hidden]
  const T* block_output;  // [batch, length, hidden] or null
  const T* post_gate;     // [batch, length, branches], given with block_output
  const T* memory;        // [batch, length, (branches + 1) * hidden]: keys of all branches, then the value
  const float* key_scale;
  const float* query_scale;
  const float* value_scale;     // [branches * hidden] each
  const T* conv_weight;         // [branches * hidden, 1, kTaps]
  const T* past_state;          // [batch, branches * hidden, state_length] or null
  const int32_t* tree_parents;  // [batch * length] or null, for at most kMaxTreeRows rows
  const int32_t* row_offsets;   // [batch + 1] or null: the first row of every request, for requests of different lengths
  T* output;                    // [batch, length, branches * hidden]
  T* present_state;             // [batch, branches * hidden, state_length]
  T* state_update;              // [batch, state_update_capacity, branches * hidden] or null
  T* normed;                    // scratch, the shape of output
  T* gates;                     // scratch, [batch, length, branches]
  int batch;
  int length;
  int max_length;  // rows of the longest request: length without row_offsets, else at most state_update_capacity
  int branches;
  int hidden;
  int dilation;
  int state_length;
  int state_update_capacity;
  float epsilon;
  float score_divisor;
  float score_epsilon;
};

// constant_weights: the scales and the weight of the convolution are constants, which the kernels may read before their
// predecessors have finished.
template <typename T>
Status Launch(cudaStream_t stream, const Args<T>& args, bool constant_weights);

}  // namespace engram
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
