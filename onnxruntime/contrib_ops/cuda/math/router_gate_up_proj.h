// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <mutex>

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// First projection of a MoE layer with a shared expert: one GEMM whose columns are split into the router logits and
// the gate/up halves of the shared expert, followed by the gated activation (MatMul + Split + SwiGLU).
template <typename T>
class RouterGateUpProj final : public CudaKernel {
 public:
  explicit RouterGateUpProj(const OpKernelInfo& info);
  Status PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc,
                 bool& is_packed, PrePackedWeights* prepacked_weights) override;
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  // Split-K arrival counters of the SM80 decode kernel (64 per slot, self-resetting). Each CUDA stream gets its own
  // slot, so concurrent runs on different streams never share counters while runs on one stream are serialized.
  static constexpr int kSm80CounterSlots = 16;
  static constexpr size_t kSm80CounterSlotBytes = 256;
  // The counter slot of `stream`, or nullptr when every slot is taken (the caller then uses the non-split kernel).
  unsigned int* Sm80CountersFor(cudaStream_t stream) const;

  int64_t router_size_;
  float limit_;
  float alpha_;
  float beta_;
  bool weight_is_constant_{false};
  // PrePack the shared-expert columns of W as INT8 with an FP16 scale per 32 rows. Opt-in: it changes the results
  // slightly.
  bool enable_shexp_q8_{false};
  bool enable_shexp_w8a8_prefill_{false};

  IAllocatorUniquePtr<uint8_t> packed_buf_;
  const void* w_router_ = nullptr;
  const int8_t* w_shexp_q8_ = nullptr;
  const void* s_shexp_f16_ = nullptr;
  unsigned int* sm80_counters_ = nullptr;
  mutable std::mutex sm80_slot_mutex_;
  mutable std::array<cudaStream_t, kSm80CounterSlots> sm80_slot_streams_{};
  mutable int sm80_slots_used_ = 0;
  int64_t packed_k_ = 0;
  int64_t packed_n_ = 0;
  int resident_units_ = 0;  // see RouterGateUpProjResidentUnits; only used with Q8 weights
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
