// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "core/common/status.h"
#include "contrib_ops/cuda/bert/gated_delta_net_plan.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace gated_delta_net {

// Device pointers bound at execute time. The analog of a cuDNN variant pack.
template <typename T>
struct VariantPack {
  const T* query = nullptr;                // [total_tokens, Hq, K]
  const T* key = nullptr;                  // [total_tokens, Hk, K]
  const T* value = nullptr;                // [total_tokens, Hv, V]
  const int32_t* cu_seqlens = nullptr;     // [B+1] or null for uniform packing
  const int32_t* capture_count = nullptr;  // [B] or null when transition capture is disabled
  const void* decay = nullptr;             // [total_tokens, Hv] or [total_tokens, Hv, K]
  const void* beta = nullptr;              // [total_tokens, Hv]
  bool gates_in_input_type = false;        // gate buffers contain T instead of float
  bool packed_qkv = false;                 // short decode reads packed Q/K/V without unpacking
  const float* initial_state = nullptr;    // [B, Hv, V, K] V-major, may alias final_state
  const float* a_log = nullptr;            // [Hv]
  const float* dt_bias = nullptr;          // [Hv]
  T* output = nullptr;                     // [total_tokens, max(Hq,Hv), V]
  float* final_state = nullptr;            // [B, Hv, V, K]
  float* state_update = nullptr;           // [B, C * (Hv + Hk*K + Hv*V)]
  // Deferred state update (both null or both set). pending_state_update has the state_update layout and holds
  // transitions captured by an earlier step that the caller has not folded into initial_state yet; the first
  // pending_count[b] of them are applied to row b before its tokens. In this mode a row whose capture covers
  // all its tokens writes the state after the pending transitions (not after its tokens) to final_state, and
  // the caller passes this step's captures as the next step's pending transitions.
  const float* pending_state_update = nullptr;  // [B, C * (Hv + Hk*K + Hv*V)]
  const int32_t* pending_count = nullptr;       // [B]
  // The rules of GatedDeltaNetMixer: a row with pending_count[b] < 0 is not deferred, and one is that asks for more
  // captures than it has tokens.
  bool mixer_deferral = false;
  bool defer_state_update = false;  // deferred mode is active (pending inputs bound)
  // Device scalar with the number of leading tokens a batch-1 speculative verify window needs (the row count
  // the MoE offload computes); a value in [1, tokens) lets the staged decode kernel stop there. Null otherwise.
  const int64_t* active_rows = nullptr;
  const int32_t* tree_parent_ids = nullptr;
  void* workspace = nullptr;
};

#ifdef __CUDACC__
template <typename T>
__device__ __forceinline__ float LoadGate(const void* data, int64_t index, bool gates_in_input_type) {
  return gates_in_input_type ? static_cast<float>(static_cast<const T*>(data)[index])
                             : static_cast<const float*>(data)[index];
}
#endif

template <typename T>
Status LaunchGatedDeltaNet(const Descriptor& desc, const Plan& plan, const VariantPack<T>& pack,
                           float scale, int max_threads_per_block,
                           size_t max_shared_memory_per_block, cudaStream_t stream);

// Descriptor::reg16_split_available for a call on the current device that reads its values from `value` and writes to
// `output`. Null stands for a scratch buffer, which is aligned for any access. Defined in gated_delta_net_split_impl.cu.
bool Reg16SplitAvailable(const Descriptor& desc, const void* value = nullptr, const void* output = nullptr);

// Engine::kChunkedSplit. Defined in gated_delta_net_split_impl.cu; float16 and bfloat16.
template <typename T>
Status LaunchGatedDeltaNetSplit(const Descriptor& desc, const Plan& plan,
                                const VariantPack<T>& pack, float scale, cudaStream_t stream);

}  // namespace gated_delta_net
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
