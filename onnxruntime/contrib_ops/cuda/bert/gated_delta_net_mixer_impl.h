// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace gated_delta_net_mixer {

// Geometry of the fused kernel: query/key and value heads of 128, a 4-tap convolution and at most 8 tokens (a
// speculative decoding verify window).
constexpr int kHeadSize = 128;
constexpr int kKernelSize = 4;
constexpr int kMaxTokens = 8;
constexpr int kMaxStateLength = 8;

template <typename T>
struct Params {
  const T* projected = nullptr;            // [B, S, projected_stride]: query | key | value (| gate z)
  const T* z = nullptr;                    // [B, S, z_stride]: output gate, value_width wide
  const void* decay = nullptr;             // [B, S, decay_stride]: raw decay, T or float
  const void* beta = nullptr;              // [B, S, beta_stride]: beta logits, T or float
  bool gates_in_input_type = true;         // decay and beta hold T instead of float
  const T* conv_weight = nullptr;          // [conv_channels, 1, kernel_size]
  const T* conv_bias = nullptr;            // [conv_channels] or null
  const T* past_conv = nullptr;            // [B, conv_channels, state_length]
  T* present_conv = nullptr;               // [B, conv_channels, state_length]
  T* conv_update = nullptr;                // [B, capacity, conv_channels] or null
  const float* past_state = nullptr;       // [B, Hv, Dv, Dk], may alias present_state
  float* present_state = nullptr;          // [B, Hv, Dv, Dk]
  float* state_update = nullptr;           // [B, capacity * (Hv + Hk * Dk + Hv * Dv)] or null
  const float* a_log = nullptr;            // [Hv]
  const float* dt_bias = nullptr;          // [Hv]
  const T* norm_weight = nullptr;          // [Dv]
  const int32_t* capture_count = nullptr;  // [B] or null
  // Deferred state updates (all three null or all three set): the first pending_count[b] captured rows of the previous
  // call are applied to the past states before the tokens run.
  const T* pending_conv = nullptr;         // [B, capacity, conv_channels]
  const float* pending_state = nullptr;    // the layout of state_update
  const int32_t* pending_count = nullptr;  // [B]; negative: nothing pending and no deferral
  bool defers = false;                     // a request keeps its past states if conv_update and state_update cover its tokens
  // The kernel may read the states, the pending updates, capture_count and the convolution weights while the preceding
  // kernel is still running.
  bool early_loads = false;
  // [B * S] or null: the parents of the rows of speculative trees (see the op); -2 in every row of a linear request.
  const int32_t* tree_parent_ids = nullptr;
  // [B + 1] or null: the first row of every request among the B * S rows, so that requests may have different numbers of
  // rows. Null: S rows each. Only the fused decode kernel takes it, with at most kMaxTokens rows per request.
  const int32_t* row_offsets = nullptr;
  // Device scalar with the number of leading rows a batch-1 verify window computes (see GatedDeltaNet); null otherwise.
  const int64_t* active_rows = nullptr;
  T* output = nullptr;  // [B, S, Hv * Dv]
  int64_t projected_stride = 0;
  int64_t z_stride = 0;
  int64_t decay_stride = 0;
  int64_t beta_stride = 0;
  int batch = 0;
  int seq_len = 0;
  int num_heads_qk = 0;
  int num_heads_v = 0;
  int state_length = 0;
  int capacity = 0;
  float scale = 0.0f;
  float epsilon = 0.0f;
  bool silu_gate = true;
  bool transpose_heads = false;
};

// Whether the fused kernel serves this geometry. sizeof_t is the element size of T: the kernel reproduces the
// 16-bit path of GatedRMSNorm.
bool SupportsFused(int batch, int seq_len, int num_heads_qk, int num_heads_v, int head_size_qk, int head_size_v,
                   int kernel_size, int state_length, size_t sizeof_t);

// Whether the device and the loaded kernel image run the fused kernel, which needs thread block clusters (sm_90+).
template <typename T>
bool FusedKernelAvailable(int sm_major);

template <typename T>
Status LaunchGatedDeltaNetMixer(const Params<T>& params, cudaStream_t stream);

// The prompt chunks the bfloat16 kernel of gated_delta_net_mixer_prompt_impl.cu serves: at least 32 tokens, all of them
// active, whose states need no pending updates.
bool SupportsPromptKernel(int sm_major, size_t max_shared_memory_per_block, int batch, int seq_len, int num_heads_qk,
                          int num_heads_v, int head_size_qk, int head_size_v, int kernel_size, int state_length,
                          int capacity);

Status LaunchGatedDeltaNetMixerPrompt(const Params<__nv_bfloat16>& params, cudaStream_t stream);

// folded = the history past_conv [B, conv_channels, state_length] after the first pending_count[b] rows of
// pending_conv.
template <typename T>
Status LaunchFoldConvHistory(const T* past_conv, const T* pending_conv, const int32_t* pending_count, T* folded,
                             int batch, int conv_channels, int state_length, int capacity, cudaStream_t stream);

// Copies folded into present_conv for the requests whose state update is deferred (see GatedDeltaNetMixer).
template <typename T>
Status LaunchKeepDeferredConvHistory(const T* folded, const int32_t* pending_count, const int32_t* capture_count,
                                     const int64_t* active_rows, T* present_conv, int batch, int seq_len,
                                     int conv_channels, int state_length, int capacity, cudaStream_t stream);

// Gated RMS normalization of the recurrence output core [tokens, Hv, 128] into output [tokens, Hv * 128] with the
// head permutation of the op and the gate z [tokens, z_stride]. Same arithmetic as GatedRMSNorm on 16-bit types.
template <typename T>
Status LaunchGatedDeltaNetMixerNorm(const T* core, const T* z, int64_t z_stride, const T* norm_weight, T* output,
                                    int64_t tokens, int num_heads_qk, int num_heads_v, float epsilon, bool silu_gate,
                                    bool transpose_heads, cudaStream_t stream);

}  // namespace gated_delta_net_mixer
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
