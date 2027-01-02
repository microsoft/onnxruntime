// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include <cuda_runtime_api.h>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Inputs of LaunchSharedExpertTail. Tensors are BF16 (passed as uint16_t) unless noted.
struct SharedExpertTailParams {
  // Shared expert: activation [rows, inter] times INT8 weight [hidden, inter] in the SM80 MatMulNBits layout, block
  // size 32.
  const uint16_t* activation = nullptr;
  const uint8_t* weight = nullptr;
  const uint16_t* scales = nullptr;  // [inter / 32, hidden]
  const uint16_t* input = nullptr;   // [rows, hidden], projected with gate_weight [hidden] to the gate of a row
  const uint16_t* gate_weight = nullptr;
  // Routed experts: rows of FC2 outputs and the routing of finalizeMoeRoutingKernel.
  const uint16_t* expert_output = nullptr;
  const int* unpermuted_row_to_permuted_row = nullptr;
  const int* expert_indices = nullptr;
  const float* expert_scales = nullptr;
  uint16_t* output = nullptr;
  int rows = 0;
  int k = 0;
  int num_experts = 0;
  int hidden = 0;
  int inter = 0;
};

// Whether the fused kernel serves the shape and the addresses, which need an alignment of 16 bytes, and the loaded image
// has its sm_90+ code.
bool SupportsSharedExpertTail(const SharedExpertTailParams& params);

// output = routed + sigmoid(input . gate_weight) * (activation @ weight), with the values rounded to BF16 where
// finalizeMoeRoutingKernel, MatMulNBits and GatedAdd (projected mode) round them. The kernel must directly follow the
// FC2 kernel of the MoE decode chain: it is launched with programmatic dependent launch and computes the shared expert,
// whose inputs are complete by then, while the routed experts still run.
Status LaunchSharedExpertTail(const SharedExpertTailParams& params, cudaStream_t stream);

// Rows from which a MatMulNBits node with the weights of the shared expert and accuracy_level 0 rounds its activations to
// INT8, or 0 if it never does. `option` is the session option ep.cuda.matmul_nbits_w8a8_prefill, if set.
int SharedExpertW8A8MinRows(const std::optional<std::string>& option, int device_id, int device_sm, int64_t hidden,
                            int64_t inter);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
