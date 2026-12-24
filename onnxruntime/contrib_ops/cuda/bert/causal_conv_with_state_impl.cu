// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Fused causal depthwise conv1d CUDA kernel with stateful carry and optional SiLU activation.
//
// Design: One thread block per (batch, channel). Two execution paths:
//
// 1. Decode (L=1):  The convolution window is [past_state(pad), input(1)] with
//    pad = (K-1)*dilation. Load K values into registers, compute a single dot product,
//    shift state.
//    One thread block does the entire operation — zero shared memory needed.
//
// 2. Prefill (L>1): Load past_state + input into shared memory as a padded buffer,
//    then each thread computes one output position's convolution.
//
// State is stored in type T to match the op schema convention.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <limits>
#include "core/providers/cuda/cuda_common.h"
#include "contrib_ops/cuda/bert/causal_conv_with_state_impl.h"
#include "core/platform/env_var_utils.h"
#include "core/common/safeint.h"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

template <typename T, int kPosTile = 8>
__global__ void CausalConvProjectionTiledK4Kernel(
    const T* __restrict__ input, const T* __restrict__ weight, const T* __restrict__ bias,
    const T* __restrict__ past, T* __restrict__ output, T* __restrict__ present,
    int channels, int length, int input_width, int channel_offset,
    CausalConvLayout state_layout, bool apply_silu,
    T* __restrict__ state_update = nullptr, int state_update_capacity = 0,
    const int64_t* __restrict__ active_rows = nullptr) {
  const int b = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const int pos_base = static_cast<int>(blockIdx.z) * kPosTile;

  const float b_val = bias == nullptr ? 0.0f : to_float(bias[c]);
  const float w0 = to_float(weight[static_cast<int64_t>(c) * 4 + 0]);
  const float w1 = to_float(weight[static_cast<int64_t>(c) * 4 + 1]);
  const float w2 = to_float(weight[static_cast<int64_t>(c) * 4 + 2]);
  const float w3 = to_float(weight[static_cast<int64_t>(c) * 4 + 3]);

  auto load_src = [&](int src) -> float {
    if (src >= 0) {
      return to_float(input[(static_cast<int64_t>(b) * length + src) * input_width + channel_offset + c]);
    }
    return past == nullptr ? 0.0f : to_float(past[state_layout.Offset(b, 4 + src, c)]);
  };

  float v0 = load_src(pos_base - 3);
  float v1 = load_src(pos_base - 2);
  float v2 = load_src(pos_base - 1);

#pragma unroll
  for (int p = 0; p < kPosTile; ++p) {
    const int position = pos_base + p;
    if (position >= length) break;
    const T cur_in = input[(static_cast<int64_t>(b) * length + position) * input_width + channel_offset + c];
    if (state_update != nullptr && position < state_update_capacity) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + position) * channels + c] = cur_in;
    }
    const float v3 = to_float(cur_in);
    float sum = b_val + v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3;
    if (apply_silu) sum = sum / (1.0f + expf(-sum));
    output[(static_cast<int64_t>(b) * length + position) * channels + c] = from_float<T>(sum);
    v0 = v1;
    v1 = v2;
    v2 = v3;
  }

  if (blockIdx.z != 0) return;
  int eff_length = length;
  if (active_rows != nullptr) {
    const int64_t active = *active_rows;
    if (active > 0 && active < length) eff_length = static_cast<int>(active);
  }
#pragma unroll
  for (int position = 0; position < 4; ++position) {
    const int source = eff_length - 4 + position;
    present[state_layout.Offset(b, position, c)] =
        source >= 0 ? input[(static_cast<int64_t>(b) * length + source) * input_width + channel_offset + c]
                    : (past == nullptr ? from_float<T>(0.0f) : past[state_layout.Offset(b, 4 + source, c)]);
  }
}

template <typename T, bool S2 = false>
__global__ void CausalConvProjectionKernel(
    const T* input, const T* weight, const T* bias, const T* past,
    T* output, T* present, int channels, int length,
    int kernel_size, int dilation, int input_width, int channel_offset,
    int state_length, CausalConvLayout state_layout, bool apply_silu,
    T* state_update = nullptr, int state_update_capacity = 0,
    const int64_t* active_rows = nullptr, const int32_t* tree_parent_ids = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // The small-M MatMul after the decode convolution (alpha/beta gates) is launched with programmatic dependent launch
  // and loads its constant weight before it waits for this kernel, so let it start now.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  if constexpr (S2) {
    kernel_size = state_length = 4;
    dilation = 1;
  }
  const int b = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const int pad = (kernel_size - 1) * dilation;
  const int position = blockIdx.z;
  {
    const T cur_in = input[(static_cast<int64_t>(b) * length + position) * input_width + channel_offset + c];
    if (state_update != nullptr && position < state_update_capacity) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + position) * channels + c] = cur_in;
    }
    float sum = bias == nullptr ? 0.0f : to_float(bias[c]);
    // Speculative tree: a row's history is its ancestor chain, then past_state once the chain passes the root.
    const int32_t* parents = tree_parent_ids == nullptr ? nullptr : tree_parent_ids + static_cast<int64_t>(b) * length;
    const bool tree = parents != nullptr && parents[0] != -2;
    for (int tap = 0; tap < kernel_size; ++tap) {
      int source = position - pad + tap * dilation;
      if (tree) {
        const int distance = pad - tap * dilation;
        int node = position;
        int steps = 0;
        while (steps < distance) {
          const int parent = parents[node];
          if (parent < 0 || parent >= node) break;  // a root (or an invalid parent, treated as one)
          node = parent;
          ++steps;
        }
        source = steps == distance ? node : -(distance - steps);
      }
      const float value = source >= 0
                              ? (source == position
                                     ? to_float(cur_in)
                                     : to_float(input[(static_cast<int64_t>(b) * length + source) * input_width + channel_offset + c]))
                              : (past == nullptr ? 0.0f : to_float(past[state_layout.Offset(b, state_length + source, c)]));
      sum += value * to_float(weight[static_cast<int64_t>(c) * kernel_size + tap]);
    }
    if (apply_silu) sum = sum / (1.0f + expf(-sum));
    output[(static_cast<int64_t>(b) * length + position) * channels + c] = from_float<T>(sum);
  }
  if (position != 0) return;
  int eff_length = length;
  if (active_rows != nullptr) {
    const int64_t active = *active_rows;
    if (active > 0 && active < length) eff_length = static_cast<int>(active);
  }
  for (int position = 0; position < state_length; ++position) {
    const int source = eff_length - state_length + position;
    present[state_layout.Offset(b, position, c)] =
        source >= 0 ? input[(static_cast<int64_t>(b) * length + source) * input_width + channel_offset + c]
                    : (past == nullptr ? from_float<T>(0.0f) : past[state_layout.Offset(b, state_length + source, c)]);
  }
}

__device__ __forceinline__ float silu_fn(float x) {
  return x / (1.0f + expf(-x));
}

// =============================================================================
// Decode kernel: L=1, one dot product per (batch, channel)
// Grid:  (batch_size * channels, 1, 1)
// Block: (1, 1, 1) — one thread per (batch, channel)
// No shared memory needed.
// =============================================================================
template <typename T>
__global__ void CausalConvDecodeKernel(
    const T* __restrict__ input,       // [B, C, 1]
    const T* __restrict__ weight,      // [C, 1, K]
    const T* __restrict__ bias,        // [C] or nullptr
    const T* __restrict__ past_state,  // [W, B, C, K-1] or nullptr
    T* __restrict__ output,            // [B, C, 1]
    T* __restrict__ present_state,     // [W, B, C, K-1]
    int batch_channels,                // = batch_size * channels (actual element count)
    int channels,
    int kernel_size,
    int dilation,
    CausalConvLayout act_layout,
    CausalConvLayout state_layout,
    bool apply_silu,
    int state_window) {  // W: axis-0 extent of past_state / present_state (>= 1)
  const int bc = blockIdx.x * blockDim.x + threadIdx.x;
  if (bc >= batch_channels) return;
  const int b = bc / channels;
  const int c = bc % channels;

  const int pad = (kernel_size - 1) * dilation;
  const int64_t state_pos_stride = state_layout.pos_stride;

  // Cache input value in register — avoids redundant global reads
  const int64_t act_offset = act_layout.Offset(b, 0, c);
  const float input_val = to_float(input[act_offset]);

  // seq_len == 1, so the single position is window slot W-1 for both the read and the write.
  // Window-major: one slot is a whole [B, ...] block of batch_channels*pad elements.
  const int64_t state_offset =
      (int64_t)(state_window - 1) * batch_channels * pad + state_layout.Offset(b, 0, c);

  // Cache past_state base pointer for this (b, c)
  const T* ps_in = (past_state != nullptr) ? past_state + state_offset : nullptr;

  // Load weight for this channel: [K] values
  // weight layout: [C, 1, K], so channel c starts at c * K
  float sum = (bias != nullptr) ? to_float(bias[c]) : 0.0f;

  // Convolution window: [past_state(pad), input[0]]. Tap k reads window slot k*dilation.
  for (int k = 0; k < kernel_size - 1; ++k) {
    float wk = to_float(weight[static_cast<int64_t>(c) * kernel_size + k]);
    float xk = (ps_in != nullptr) ? to_float(ps_in[k * dilation * state_pos_stride]) : 0.0f;
    sum += wk * xk;
  }
  // Last tap is the current input
  sum += to_float(weight[static_cast<int64_t>(c) * kernel_size + kernel_size - 1]) * input_val;

  if (apply_silu) {
    sum = silu_fn(sum);
  }
  output[act_offset] = from_float<T>(sum);

  // Update present_state: shift left by 1, append input
  T* ps_out = pad > 0 ? present_state + state_offset : nullptr;
  for (int k = 0; k < pad - 1; ++k) {
    ps_out[k * state_pos_stride] =
        (ps_in != nullptr) ? ps_in[(k + 1) * state_pos_stride] : from_float<T>(0.0f);
  }
  if (pad > 0) {
    ps_out[(pad - 1) * state_pos_stride] = from_float<T>(input_val);
  }
}

template <typename T, int K>
__global__ void CausalConvDecodeKernelFixedK(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    const T* __restrict__ past_state,
    T* __restrict__ output,
    T* __restrict__ present_state,
    int batch_channels,
    int channels,
    bool apply_silu,
    int state_window) {  // W: axis-0 extent of past_state / present_state (>= 1)
  const int bc = blockIdx.x * blockDim.x + threadIdx.x;
  if (bc >= batch_channels) return;

  const int b = bc / channels;
  const int c = bc % channels;
  constexpr int pad = K - 1;

  // seq_len == 1, so the single position is window slot W-1 for both the read and the write.
  // Window-major [W, B, C, K-1]: slot stride is batch_channels*pad and (b, c) flattens to bc.
  const int64_t state_offset =
      static_cast<int64_t>(state_window - 1) * batch_channels * pad + static_cast<int64_t>(bc) * pad;

  float sum = (bias != nullptr) ? to_float(bias[c]) : 0.0f;
  const T* w = weight + static_cast<int64_t>(c) * K;
  const T* ps_in = (past_state != nullptr) ? past_state + state_offset : nullptr;

  if (ps_in != nullptr) {
#pragma unroll
    for (int k = 0; k < pad; ++k) {
      sum += to_float(w[k]) * to_float(ps_in[k]);
    }
  }
  sum += to_float(w[pad]) * to_float(input[static_cast<int64_t>(b) * channels + c]);

  if (apply_silu) {
    sum = silu_fn(sum);
  }
  output[static_cast<int64_t>(b) * channels + c] = from_float<T>(sum);

  if constexpr (pad > 0) {
    T* ps_out = present_state + state_offset;
#pragma unroll
    for (int k = 0; k < pad - 1; ++k) {
      ps_out[k] = (ps_in != nullptr) ? ps_in[k + 1] : from_float<T>(0.0f);
    }
    ps_out[pad - 1] = input[static_cast<int64_t>(b) * channels + c];
  }
}

// =============================================================================
// Prefill kernel: L>1, one thread per output position within a (batch, channel)
// Grid:  (batch_size, channels, 1)
// Block: (min(L, max_threads), 1, 1)
// Shared memory: padded input buffer [K-1 + L] floats + weight [K] floats
// =============================================================================
template <typename T>
__global__ void CausalConvPrefillKernel(
    const T* __restrict__ input,       // [B, C, L]
    const T* __restrict__ weight,      // [C, 1, K]
    const T* __restrict__ bias,        // [C] or nullptr
    const T* __restrict__ past_state,  // [W, B, C, K-1] or nullptr
    T* __restrict__ output,            // [B, C, L]
    T* __restrict__ present_state,     // [W, B, C, K-1]
    int seq_len,
    int channels,
    int kernel_size,
    int dilation,
    CausalConvLayout act_layout,
    CausalConvLayout state_layout,
    bool apply_silu,
    int batch_size,
    int state_window) {  // W: axis-0 extent of past_state / present_state (>= 1)
  const int b = blockIdx.x;
  const int c = blockIdx.y;
  const int tid = threadIdx.x;

  const int pad = (kernel_size - 1) * dilation;
  const int padded_len = pad + seq_len;
  const int64_t state_pos_stride = state_layout.pos_stride;

  // Slot W-1 holds the state after the last token; that is what past_state is read from.
  // Window-major, so one slot spans the whole batch.
  const int64_t slot_stride = (int64_t)batch_size * channels * pad;
  const int64_t last_slot_offset =
      (int64_t)(state_window - 1) * slot_stride + state_layout.Offset(b, 0, c);

  // Shared memory: padded input [pad + L] floats + weight [K] floats
  extern __shared__ float smem[];
  float* s_padded = smem;
  float* s_weight = smem + padded_len;

  // Cooperatively load padded input into shared memory
  // Past state portion: [0..pad-1]
  for (int i = tid; i < pad; i += blockDim.x) {
    if (past_state != nullptr) {
      s_padded[i] = to_float(past_state[last_slot_offset + (int64_t)i * state_pos_stride]);
    } else {
      s_padded[i] = 0.0f;
    }
  }
  // Current input portion: [pad..pad+L-1]
  for (int i = tid; i < seq_len; i += blockDim.x) {
    s_padded[pad + i] = to_float(input[act_layout.Offset(b, i, c)]);
  }
  // Load weight into shared memory
  for (int i = tid; i < kernel_size; i += blockDim.x) {
    s_weight[i] = to_float(weight[(int64_t)c * kernel_size + i]);
  }
  __syncthreads();

  // Each thread computes one output position
  float bias_val = (bias != nullptr) ? to_float(bias[c]) : 0.0f;
  for (int l = tid; l < seq_len; l += blockDim.x) {
    float sum = bias_val;
    for (int k = 0; k < kernel_size; ++k) {
      sum += s_weight[k] * s_padded[l + k * dilation];
    }
    if (apply_silu) {
      sum = silu_fn(sum);
    }
    output[act_layout.Offset(b, l, c)] = from_float<T>(sum);
  }

  // Save present_state. The carry state after token t is the pad-length window ending at position
  // t in the [past_state, input] stream, i.e. s_padded[t + 1 .. t + pad]; it goes into the
  // right-aligned slot t + W - seq_len, and earlier tokens fall outside the window. The last
  // token always maps to slot W-1.
  __syncthreads();
  const int first = seq_len > state_window ? seq_len - state_window : 0;
  for (int t = first + tid; pad > 0 && t < seq_len; t += blockDim.x) {
    T* ps = present_state + (static_cast<int64_t>(t) + state_window - seq_len) * slot_stride +
            state_layout.Offset(b, 0, c);
    for (int p = 0; p < pad; ++p) {
      ps[(int64_t)p * state_pos_stride] = from_float<T>(s_padded[t + 1 + p]);
    }
  }
}

// =============================================================================
// Batched prefill kernel: processes CHANNELS_PER_BLOCK channels per block
// to improve occupancy when per-channel work is small (short sequences).
//
// Grid:  (batch_size, ceil(channels / CPB), 1)
// Block: (threads, 1, 1) — threads are split across CPB channels
//
// Each channel gets (blockDim.x / CPB) threads. Weight is loaded into
// registers (small K), input+state goes through shared memory.
// =============================================================================
template <typename T, int CPB>
__global__ void CausalConvPrefillKernelBatched(
    const T* __restrict__ input,       // [B, C, L]
    const T* __restrict__ weight,      // [C, 1, K]
    const T* __restrict__ bias,        // [C] or nullptr
    const T* __restrict__ past_state,  // [W, B, C, K-1] or nullptr
    T* __restrict__ output,            // [B, C, L]
    T* __restrict__ present_state,     // [W, B, C, K-1]
    int seq_len,
    int channels,
    int kernel_size,
    int dilation,
    CausalConvLayout act_layout,
    CausalConvLayout state_layout,
    bool apply_silu,
    int batch_size,
    int state_window) {  // W: axis-0 extent of past_state / present_state (>= 1)
  const int b = blockIdx.x;
  const int c_base = blockIdx.y * CPB;
  const int tid = threadIdx.x;

  const int pad = (kernel_size - 1) * dilation;
  const int padded_len = pad + seq_len;
  const int64_t state_pos_stride = state_layout.pos_stride;

  // Window-major: one slot spans the whole batch.
  const int64_t slot_stride = (int64_t)batch_size * channels * pad;

  // Which channel within this block's CPB group does this thread serve?
  const int threads_per_channel = blockDim.x / CPB;
  const int local_ch = tid / threads_per_channel;   // 0..CPB-1
  const int local_tid = tid % threads_per_channel;  // thread index within channel
  const int c = c_base + local_ch;

  // Shared memory: CPB * (padded_len + kernel_size) floats
  extern __shared__ float smem[];
  const int smem_per_ch = padded_len + kernel_size;
  float* s_padded = smem + local_ch * smem_per_ch;
  float* s_weight = s_padded + padded_len;

  if (c < channels) {
    // Load past state from window slot W-1 (the state after the last token of the previous step)
    const int64_t last_slot_offset =
        (int64_t)(state_window - 1) * slot_stride + state_layout.Offset(b, 0, c);
    for (int i = local_tid; i < pad; i += threads_per_channel) {
      if (past_state != nullptr) {
        s_padded[i] = to_float(past_state[last_slot_offset + (int64_t)i * state_pos_stride]);
      } else {
        s_padded[i] = 0.0f;
      }
    }
    // Load input
    for (int i = local_tid; i < seq_len; i += threads_per_channel) {
      s_padded[pad + i] = to_float(input[act_layout.Offset(b, i, c)]);
    }
    // Load weight
    for (int i = local_tid; i < kernel_size; i += threads_per_channel) {
      s_weight[i] = to_float(weight[(int64_t)c * kernel_size + i]);
    }
  }
  __syncthreads();

  if (c < channels) {
    float bias_val = (bias != nullptr) ? to_float(bias[c]) : 0.0f;
    for (int l = local_tid; l < seq_len; l += threads_per_channel) {
      float sum = bias_val;
      for (int k = 0; k < kernel_size; ++k) {
        sum += s_weight[k] * s_padded[l + k * dilation];
      }
      if (apply_silu) {
        sum = silu_fn(sum);
      }
      output[act_layout.Offset(b, l, c)] = from_float<T>(sum);
    }
  }

  // Unconditional barrier — s_padded is read-only after the cooperative load,
  // so this is safe even when c >= channels.  Hoisted out of the conditional
  // to avoid divergent __syncthreads() (undefined behavior in CUDA).
  __syncthreads();

  if (c < channels) {
    // Save the carry state after token t (window s_padded[t+1 .. t+pad]) into the right-aligned
    // slot t + W - seq_len; earlier tokens fall outside the window. The last token maps to W-1.
    const int first = seq_len > state_window ? seq_len - state_window : 0;
    for (int t = first + local_tid; pad > 0 && t < seq_len; t += threads_per_channel) {
      T* ps = present_state + (static_cast<int64_t>(t) + state_window - seq_len) * slot_stride +
              state_layout.Offset(b, 0, c);
      for (int p = 0; p < pad; ++p) {
        ps[(int64_t)p * state_pos_stride] = from_float<T>(s_padded[t + 1 + p]);
      }
    }
  }
}

// =============================================================================
// Direct prefill kernel: L>1, one thread per (batch, position, channel)
// with the channel as the fastest-moving thread axis.
//
// Grid:  (ceil(channels / threads), min(seq_len,65535), min(batch_size,65535))
// Block: (threads, 1, 1)
// Shared memory: none
//
// The shared-memory kernels above stage one channel per block and walk positions, which is
// coalesced only when positions are contiguous. Under channels_last the contiguous axis is the
// channel, so that access pattern turns every load and store into a strided gather. Here adjacent
// threads hold adjacent channels, so each convolution tap, each state read and every store is a
// single contiguous transaction. Staging is unnecessary because the overlapping taps of
// neighbouring positions are served by L1/L2 rather than shared memory.
// The strided views also support channels-first as a resource-safe fallback. Grid-stride
// loops cover all positions and batches without requiring extended shared memory.
// =============================================================================
template <typename T>
__global__ void CausalConvPrefillKernelChannelsLast(
    const T* __restrict__ input,       // [B, L, C]
    const T* __restrict__ weight,      // [C, 1, K]
    const T* __restrict__ bias,        // [C] or nullptr
    const T* __restrict__ past_state,  // [W, B, K-1, C] or nullptr
    T* __restrict__ output,            // [B, L, C]
    T* __restrict__ present_state,     // [W, B, K-1, C]
    int seq_len,
    int channels,
    int kernel_size,
    int dilation,
    CausalConvLayout act_layout,
    CausalConvLayout state_layout,
    bool apply_silu,
    int batch_size,
    int state_window) {  // W: axis-0 extent of past_state / present_state (>= 1)
  const int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= channels) {
    return;
  }
  const int c = static_cast<int>(channel);
  const int64_t pad = (static_cast<int64_t>(kernel_size) - 1) * dilation;
  const int64_t state_pos_stride = state_layout.pos_stride;
  // Window-major: one slot spans the whole batch. Slot W-1 holds the state after the last token of
  // the previous step, which is the only slot past_state is read from.
  const int64_t slot_stride = (int64_t)batch_size * channels * pad;
  for (int64_t batch = blockIdx.z; batch < batch_size; batch += gridDim.z) {
    const int b = static_cast<int>(batch);
    const int64_t last_slot_offset =
        (static_cast<int64_t>(state_window) - 1) * slot_stride + state_layout.Offset(b, 0, c);
    // Select history versus input before narrowing a virtual position to an input position.
    auto sample = [&](int64_t vp) -> float {
      if (vp >= pad) {
        return to_float(input[act_layout.Offset(b, static_cast<int>(vp - pad), c)]);
      }
      return past_state != nullptr
                 ? to_float(past_state[last_slot_offset + vp * state_pos_stride])
                 : 0.0f;
    };
    for (int64_t l = blockIdx.y; l < seq_len; l += gridDim.y) {
      float sum = (bias != nullptr) ? to_float(bias[c]) : 0.0f;
      for (int k = 0; k < kernel_size; ++k) {
        sum += to_float(weight[static_cast<int64_t>(c) * kernel_size + k]) *
               sample(l + static_cast<int64_t>(k) * dilation);
      }
      if (apply_silu) sum = silu_fn(sum);
      output[act_layout.Offset(b, static_cast<int>(l), c)] = from_float<T>(sum);

      // Exactly one writer per right-aligned state slot; leading W>L slots are initialized
      // by the host. Widen before virtual-position and slot arithmetic.
      const int64_t first = seq_len > state_window ? static_cast<int64_t>(seq_len) - state_window : 0;
      if (pad > 0 && l >= first) {
        T* ps = present_state + (l + state_window - seq_len) * slot_stride + state_layout.Offset(b, 0, c);
        for (int64_t p = 0; p < pad; ++p) {
          ps[p * state_pos_stride] = from_float<T>(sample(l + 1 + p));
        }
      }
    }
  }
}

}  // anonymous namespace

template <typename T>
Status LaunchCausalConvProjectionKernel(
    cudaStream_t stream, const T* input, const T* weight, const T* bias, const T* past,
    T* output, T* present, int batch, int channels, int length,
    int kernel_size, int dilation, int input_width, int channel_offset,
    int state_length, bool state_channels_last, bool apply_silu,
    T* state_update, int state_update_capacity,
    const int64_t* active_rows, const int32_t* tree_parent_ids) {
  const dim3 grid((channels - 1) / 128 + 1, batch, length);
  if (state_update != nullptr && length < state_update_capacity) {
    // The kernels write only the first min(length, capacity) rows per batch; zero the rest so the
    // output does not expose stale allocator contents. A strided memset keeps this graph-capturable.
    const size_t row_bytes = static_cast<size_t>(channels) * sizeof(T);
    CUDA_RETURN_IF_ERROR(cudaMemset2DAsync(
        state_update + static_cast<size_t>(length) * channels,
        static_cast<size_t>(state_update_capacity) * row_bytes, 0,
        static_cast<size_t>(state_update_capacity - length) * row_bytes, static_cast<size_t>(batch), stream));
  }
  static const int specialize = ParseEnvironmentVariableWithDefault<int>("ORT_CAUSAL_CONV_S2_SPECIALIZE", 1);
  ORT_ENFORCE(specialize == 0 || specialize == 1, "ORT_CAUSAL_CONV_S2_SPECIALIZE must be 0 or 1.");
  if (specialize && tree_parent_ids == nullptr && length >= 1 && kernel_size == 4 && dilation == 1 &&
      state_length == 4) {
    if (length >= 16) {
      constexpr int kPosTile = 8;
      const dim3 tiled_grid((channels - 1) / 128 + 1, batch, (length + kPosTile - 1) / kPosTile);
      CausalConvProjectionTiledK4Kernel<T, kPosTile><<<tiled_grid, 128, 0, stream>>>(
          input, weight, bias, past, output, present, channels, length,
          input_width, channel_offset,
          MakeCausalConvLayout(state_channels_last, channels, state_length), apply_silu,
          state_update, state_update_capacity, active_rows);
      return CUDA_CALL(cudaGetLastError());
    }
    CausalConvProjectionKernel<T, true><<<grid, 128, 0, stream>>>(
        input, weight, bias, past, output, present, channels, length,
        kernel_size, dilation, input_width, channel_offset, state_length,
        MakeCausalConvLayout(state_channels_last, channels, state_length), apply_silu,
        state_update, state_update_capacity, active_rows);
    return CUDA_CALL(cudaGetLastError());
  }
  CausalConvProjectionKernel<T><<<grid, 128, 0, stream>>>(
      input, weight, bias, past, output, present, channels, length,
      kernel_size, dilation, input_width, channel_offset, state_length,
      MakeCausalConvLayout(state_channels_last, channels, state_length), apply_silu,
      state_update, state_update_capacity, active_rows, tree_parent_ids);
  return CUDA_CALL(cudaGetLastError());
}

#define INSTANTIATE_PROJECTION(T)                                   \
  template Status LaunchCausalConvProjectionKernel<T>(              \
      cudaStream_t, const T*, const T*, const T*, const T*, T*, T*, \
      int, int, int, int, int, int, int, int, bool, bool, T*, int, const int64_t*, const int32_t*);
INSTANTIATE_PROJECTION(float)
INSTANTIATE_PROJECTION(half)
INSTANTIATE_PROJECTION(__nv_bfloat16)
#undef INSTANTIATE_PROJECTION

template <typename Kernel>
Status ConfigureCausalConvSharedMemory(cudaStream_t stream, Kernel kernel, size_t required,
                                       size_t per_block_limit, bool& available) {
  available = false;
  cudaFuncAttributes attributes{};
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, kernel));
  if (attributes.sharedSizeBytes > per_block_limit ||
      required > per_block_limit - attributes.sharedSizeBytes) return Status::OK();
  ORT_RETURN_IF_NOT(attributes.maxDynamicSharedSizeBytes >= 0,
                    "CausalConvWithState: invalid dynamic shared-memory capacity.");
  if (required > static_cast<size_t>(attributes.maxDynamicSharedSizeBytes)) {
    cudaStreamCaptureStatus capture_status;
    CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone) return Status::OK();
    // A fixed per-function/device capacity never lowers another concurrent launch's limit.
    // Query the live function rather than caching across CUDA context lifetimes.
    const size_t capacity = per_block_limit - attributes.sharedSizeBytes;
    ORT_RETURN_IF_NOT(capacity <= static_cast<size_t>(std::numeric_limits<int>::max()),
                      "CausalConvWithState: dynamic shared-memory capacity exceeds int.");
    CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(capacity)));
  }
  available = true;
  return Status::OK();
}

template <typename T>
Status LaunchCausalConvWithStateKernel(
    cudaStream_t stream,
    const T* input,
    const T* weight,
    const T* bias,
    const T* past_state,
    T* output,
    T* present_state,
    int batch_size,
    int channels,
    int seq_len,
    int kernel_size,
    int dilation,
    CausalConvLayout act_layout,
    CausalConvLayout state_layout,
    bool apply_silu,
    int max_threads_per_block,
    size_t max_dynamic_shared_memory_bytes,
    int state_window) {
  const int64_t total = static_cast<int64_t>(batch_size) * channels;
  if (seq_len == 1 && CausalConvDecodeFitsNativeIndex(batch_size, channels)) {
    // Decode fast-path: one thread per (batch, channel)
    int threads = 256;
    int blocks = static_cast<int>((total - 1) / threads + 1);
    // The fixed-K decode kernels hard-code pad == K - 1 and a contiguous state row, so they only
    // apply to the undilated channels-first case (pos_stride is 1 there, and `channels` in the
    // channels-last one).
    switch ((dilation == 1 && state_layout.pos_stride == 1) ? kernel_size : 0) {
      case 2:
        CausalConvDecodeKernelFixedK<T, 2><<<blocks, threads, 0, stream>>>(
            input, weight, bias, past_state, output, present_state,
            static_cast<int>(total), channels, apply_silu, state_window);
        break;
      case 3:
        CausalConvDecodeKernelFixedK<T, 3><<<blocks, threads, 0, stream>>>(
            input, weight, bias, past_state, output, present_state,
            static_cast<int>(total), channels, apply_silu, state_window);
        break;
      case 4:
        CausalConvDecodeKernelFixedK<T, 4><<<blocks, threads, 0, stream>>>(
            input, weight, bias, past_state, output, present_state,
            static_cast<int>(total), channels, apply_silu, state_window);
        break;
      case 5:
        CausalConvDecodeKernelFixedK<T, 5><<<blocks, threads, 0, stream>>>(
            input, weight, bias, past_state, output, present_state,
            static_cast<int>(total), channels, apply_silu, state_window);
        break;
      default:
        CausalConvDecodeKernel<T><<<blocks, threads, 0, stream>>>(
            input, weight, bias, past_state, output, present_state,
            static_cast<int>(total), channels, kernel_size, dilation, act_layout, state_layout, apply_silu,
            state_window);
        break;
    }
  } else {
    // Prefill path: choose between batched (short seq) or single-channel (long seq) kernel
    constexpr int CPB = 4;
    const bool batched = seq_len <= 128 && channels >= CPB;
    const size_t smem_size = ((SafeInt<size_t>(kernel_size) - 1) * dilation + seq_len + kernel_size) *
                             sizeof(float) * (batched ? CPB : 1);

    // Under channels_last the contiguous axis is the channel, so use the kernel whose fastest
    // thread axis is the channel; the shared-memory kernels below would gather every access.
    constexpr int kMaxGridDim = 65535;
    const int channel_blocks = batched ? (channels - 1) / CPB + 1 : channels;
    // Shared device indices (including CPB offsets) are int. The direct path also handles
    // S=1 when B*C exceeds the decode kernel's native index domain.
    const int64_t shared_elements = (static_cast<int64_t>(kernel_size) - 1) * dilation + seq_len + kernel_size;
    bool use_shared = seq_len != 1 && act_layout.chan_stride != 1 && channel_blocks <= kMaxGridDim &&
                      shared_elements <= std::numeric_limits<int>::max() / (batched ? CPB : 1) &&
                      smem_size <= max_dynamic_shared_memory_bytes;
    if (use_shared) {
      if (batched) {
        ORT_RETURN_IF_ERROR(ConfigureCausalConvSharedMemory(
            stream, CausalConvPrefillKernelBatched<T, CPB>, smem_size, max_dynamic_shared_memory_bytes, use_shared));
      } else {
        ORT_RETURN_IF_ERROR(ConfigureCausalConvSharedMemory(
            stream, CausalConvPrefillKernel<T>, smem_size, max_dynamic_shared_memory_bytes, use_shared));
      }
    }
    if (!use_shared) {
      int threads = channels >= 256 ? 256 : ((channels - 1) / 32 + 1) * 32;
      threads = std::min(threads, max_threads_per_block);
      const dim3 grid((channels - 1) / threads + 1, std::min(seq_len, kMaxGridDim),
                      std::min(batch_size, kMaxGridDim));
      CausalConvPrefillKernelChannelsLast<T><<<grid, threads, 0, stream>>>(
          input, weight, bias, past_state, output, present_state,
          seq_len, channels, kernel_size, dilation, act_layout, state_layout, apply_silu,
          batch_size, state_window);
      return CUDA_CALL(cudaGetLastError());
    }

    // For short sequences, batch multiple channels per block to improve occupancy.
    // CPB=4: each block handles 4 channels, reducing block count by 4x.
    // Threshold: use batched when seq_len <= 128 (small per-channel work).
    if (batched) {
      const dim3 grid(batch_size, channel_blocks, 1);
      // Each channel gets threads/CPB threads
      int threads_per_ch = std::min(seq_len, max_threads_per_block / CPB);
      threads_per_ch = ((threads_per_ch + 31) / 32) * 32;
      if (threads_per_ch < 32) threads_per_ch = 32;
      int total_threads = threads_per_ch * CPB;
      if (total_threads > max_threads_per_block) {
        total_threads = (max_threads_per_block / CPB) * CPB;  // round down to multiple of CPB
      }
      const dim3 block(total_threads, 1, 1);
      CausalConvPrefillKernelBatched<T, CPB><<<grid, block, smem_size, stream>>>(
          input, weight, bias, past_state, output, present_state,
          seq_len, channels, kernel_size, dilation, act_layout, state_layout, apply_silu,
          batch_size, state_window);
    } else {
      // Original single-channel-per-block path for long sequences
      const dim3 grid(batch_size, channels, 1);
      int threads = std::min(seq_len, max_threads_per_block);
      threads = ((threads + 31) / 32) * 32;  // round to warp
      if (threads > max_threads_per_block) threads = max_threads_per_block;
      const dim3 block(threads, 1, 1);

      CausalConvPrefillKernel<T><<<grid, block, smem_size, stream>>>(
          input, weight, bias, past_state, output, present_state,
          seq_len, channels, kernel_size, dilation, act_layout, state_layout, apply_silu,
          batch_size, state_window);
    }
  }

  return CUDA_CALL(cudaGetLastError());
}

// Explicit instantiations
template Status LaunchCausalConvWithStateKernel<float>(
    cudaStream_t, const float*, const float*, const float*, const float*,
    float*, float*, int, int, int, int, int, CausalConvLayout, CausalConvLayout, bool, int, size_t, int);

template Status LaunchCausalConvWithStateKernel<half>(
    cudaStream_t, const half*, const half*, const half*, const half*,
    half*, half*, int, int, int, int, int, CausalConvLayout, CausalConvLayout, bool, int, size_t, int);

#if __CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__)
template Status LaunchCausalConvWithStateKernel<__nv_bfloat16>(
    cudaStream_t, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
    __nv_bfloat16*, __nv_bfloat16*, int, int, int, int, int, CausalConvLayout, CausalConvLayout,
    bool, int, size_t, int);
#endif

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
