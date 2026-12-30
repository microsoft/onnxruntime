// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Packed variable-length causal depthwise convolution. The general path assigns
// one block to a (request, channel tile), so warp lanes access token-major rows
// contiguously while request boundaries and state ownership remain isolated.

#include <algorithm>
#include <cstdint>
#include <limits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include "contrib_ops/cuda/bert/varlen_causal_conv_with_state.h"
#include "contrib_ops/cuda/bert/tree_parent_ids_device.cuh"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

__device__ __forceinline__ float VarlenSilu(float x) {
  return x / (1.0f + expf(-x));
}

template <typename T>
__device__ __forceinline__ T VarlenDynamicConvValue(
    T current, T previous, float base_current, float base_previous,
    T delta_current, T delta_previous, T mask) {
  const T coefficient_current = from_float<T>(__fadd_rn(base_current, to_float(delta_current)));
  const T coefficient_previous = from_float<T>(__fadd_rn(base_previous, to_float(delta_previous)));
  const T term_current = from_float<T>(__fmul_rn(to_float(current), to_float(coefficient_current)));
  const T term_previous = from_float<T>(__fmul_rn(to_float(previous), to_float(coefficient_previous)));
  const T term_masked = from_float<T>(__fmul_rn(to_float(term_previous), to_float(mask)));
  return from_float<T>(__fadd_rn(to_float(term_current), to_float(term_masked)));
}

template <typename T, bool AllOnes>
__global__ void VarlenDynamicCausalConvKernel(
    const T* __restrict__ input, const T* __restrict__ weight,
    const T* initial_state, T* __restrict__ output, T* final_state,
    T* state_update, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ capture_count,
    const T* __restrict__ kernel_delta, const T* __restrict__ previous_mask,
    int batch_size, int total_tokens, int channels, int projected_taps,
    int groups, int group_size, int delta_offset, int state_update_capacity) {
  int batch;
  int channel;
  if constexpr (AllOnes) {
    const int64_t linear_thread = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear_thread >= static_cast<int64_t>(batch_size) * channels) return;
    batch = static_cast<int>(linear_thread / channels);
    channel = static_cast<int>(linear_thread % channels);
  } else {
    const int channel_tiles = static_cast<int>((static_cast<int64_t>(channels) + blockDim.x - 1) / blockDim.x);
    batch = static_cast<int>(blockIdx.x) / channel_tiles;
    channel = (static_cast<int>(blockIdx.x) % channel_tiles) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
  }

  const int32_t start = cu_seqlens[batch];
  const int32_t end = cu_seqlens[batch + 1];
  // Empty rows are valid: they keep their state. total_tokens == batch_size (AllOnes) does not guarantee one token
  // per row, so every row runs its own token count serially below.
  if (cu_seqlens[0] != 0 || cu_seqlens[batch_size] != total_tokens ||
      start < 0 || start > end || end > total_tokens) return;

  const int64_t state_index = static_cast<int64_t>(batch) * channels + channel;
  T previous = initial_state[state_index];
  const float base_previous = to_float(weight[static_cast<int64_t>(channel) * 2]);
  const float base_current = to_float(weight[static_cast<int64_t>(channel) * 2 + 1]);
  const int group = channel / group_size;
  const int local_length = end - start;
  const int captured = state_update == nullptr
                           ? 0
                           : max(0, min(min(capture_count[batch], state_update_capacity), local_length));
  for (int position = 0; position < local_length; ++position) {
    const int token = start + position;
    const int64_t input_index = static_cast<int64_t>(token) * channels + channel;
    const int64_t delta_index = (static_cast<int64_t>(token) * projected_taps + delta_offset) * groups + group;
    const T current = input[input_index];
    output[input_index] = VarlenDynamicConvValue(
        current, previous, base_current, base_previous,
        kernel_delta[delta_index], kernel_delta[delta_index + groups], previous_mask[token]);
    if (position < captured) {
      state_update[(static_cast<int64_t>(batch) * state_update_capacity + position) * channels + channel] = current;
    }
    previous = current;
  }
  final_state[state_index] = previous;
}

// One launch for rows of any length. Items [0, total_tokens * channels) are the
// tokens; item (token, channel) of a row's first token also writes the row's final state (its last input), after it
// read the initial state, so initial_state and final_state may alias as in the prefix kernel. Items past the tokens
// are the (request, channel) pairs, and keep the state of an empty row.
template <typename T>
__global__ void VarlenDynamicCausalConvFusedKernel(
    const T* __restrict__ input, const T* __restrict__ weight,
    const T* initial_state, T* __restrict__ output, T* final_state,
    T* state_update, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ capture_count,
    const T* __restrict__ kernel_delta, const T* __restrict__ previous_mask,
    int batch_size, int total_tokens, int channels, int projected_taps,
    int groups, int group_size, int delta_offset, int state_update_capacity) {
  if (cu_seqlens[0] != 0 || cu_seqlens[batch_size] != total_tokens) return;
  const int64_t token_items = static_cast<int64_t>(total_tokens) * channels;
  const int64_t total_items = token_items + static_cast<int64_t>(batch_size) * channels;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total_items; index += stride) {
    if (index >= token_items) {
      const int64_t pair = index - token_items;
      const int batch = static_cast<int>(pair / channels);
      if (cu_seqlens[batch] == cu_seqlens[batch + 1]) final_state[pair] = initial_state[pair];
      continue;
    }
    const int token = static_cast<int>(index / channels);
    const int channel = static_cast<int>(index % channels);
    int batch = 0;
    int right = batch_size;
    while (batch < right) {
      const int middle = batch + (right - batch) / 2;
      if (token < cu_seqlens[middle + 1])
        right = middle;
      else
        batch = middle + 1;
    }
    if (batch >= batch_size) continue;
    const int start = cu_seqlens[batch];
    const int end = cu_seqlens[batch + 1];
    if (start < 0 || start >= end || end > total_tokens) continue;
    const int64_t state_index = static_cast<int64_t>(batch) * channels + channel;
    const T current = input[index];
    const T previous = token == start ? initial_state[state_index] : input[index - channels];
    const int64_t delta_index =
        (static_cast<int64_t>(token) * projected_taps + delta_offset) * groups + channel / group_size;
    output[index] = VarlenDynamicConvValue(
        current, previous,
        to_float(weight[static_cast<int64_t>(channel) * 2 + 1]),
        to_float(weight[static_cast<int64_t>(channel) * 2]),
        kernel_delta[delta_index], kernel_delta[delta_index + groups], previous_mask[token]);
    const int captured = state_update == nullptr
                             ? 0
                             : max(0, min(min(capture_count[batch], state_update_capacity), end - start));
    const int position = token - start;
    if (position < captured) {
      state_update[(static_cast<int64_t>(batch) * state_update_capacity + position) * channels + channel] = current;
    }
    if (token == start) {
      final_state[state_index] = input[static_cast<int64_t>(end - 1) * channels + channel];
    }
  }
}

// One (request, channel) of a row with any token count, serially in one thread. Every read of initial_state happens
// before the final_state writes of the same (request, channel), so the two may alias.
template <typename T>
__device__ void VarlenCausalConvSerialRow(
    const T* __restrict__ input, const T* __restrict__ weight, const T* __restrict__ bias, const T* initial_state,
    T* __restrict__ output, T* final_state, T* state_update, const int32_t* __restrict__ capture_count, int b, int c,
    int32_t start, int local_length, int channels, int kernel_size, int dilation, bool apply_silu,
    int state_update_capacity, const int32_t* __restrict__ tree_parent_ids) {
  const int pad = (kernel_size - 1) * dilation;
  const int64_t state_offset = (static_cast<int64_t>(b) * channels + c) * pad;
  const int64_t weight_offset = static_cast<int64_t>(c) * kernel_size;
  const tree_verify_device::TreeRowKind row_kind =
      tree_verify_device::TreeRowKindSerial(tree_parent_ids, start, local_length);
  if (row_kind == tree_verify_device::TreeRowKind::kInvalid) {
    for (int t = 0; t < local_length; ++t) {
      output[(static_cast<int64_t>(start) + t) * channels + c] =
          from_float<T>(tree_verify_device::InvalidTreeRowOutput());
    }
    if (final_state != initial_state) {
      for (int k = 0; k < pad; ++k) final_state[state_offset + k] = initial_state[state_offset + k];
    }
    return;
  }
  // Local position p < 0 is state sample p + pad; p >= 0 is token p of the row.
  auto sample = [&](int p) -> T {
    return p < 0 ? initial_state[state_offset + p + pad] : input[(static_cast<int64_t>(start) + p) * channels + c];
  };
  // Tree rows (dilation 1, kernel_size <= 8) read their taps along the parent chain.
  auto tree_taps = [&](int t, int count, T* taps) {
    int cur = t;
    int state_slot = pad - 1;
    for (int k = count - 1; k >= 0; --k) {
      if (cur >= 0) {
        taps[k] = sample(cur);
        const int next_parent = tree_parent_ids[start + cur];
        cur = (next_parent >= 0 && next_parent < cur) ? next_parent : -1;
      } else {
        taps[k] = state_slot >= 0 ? sample(state_slot - pad) : from_float<T>(0.0f);
        --state_slot;
      }
    }
  };
  const bool is_tree = row_kind == tree_verify_device::TreeRowKind::kTree && dilation == 1 && kernel_size <= 8;
  const int captured =
      state_update == nullptr ? 0 : max(0, min(min(capture_count[b], state_update_capacity), local_length));
  const float bias_value = bias != nullptr ? to_float(bias[c]) : 0.0f;
  for (int t = 0; t < local_length; ++t) {
    float sum = bias_value;
    if (is_tree) {
      T taps[8];
      tree_taps(t, kernel_size, taps);
      for (int k = 0; k < kernel_size; ++k) sum += to_float(weight[weight_offset + k]) * to_float(taps[k]);
    } else {
      for (int k = 0; k < kernel_size; ++k) {
        sum += to_float(weight[weight_offset + k]) * to_float(sample(t - pad + k * dilation));
      }
    }
    if (apply_silu) sum = VarlenSilu(sum);
    output[(static_cast<int64_t>(start) + t) * channels + c] = from_float<T>(sum);
    if (t < captured) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + t) * channels + c] = sample(t);
    }
  }
  if (pad == 0) return;
  if (is_tree) {
    T final_taps[8];
    tree_taps(local_length - 1, pad, final_taps);
    for (int k = 0; k < pad; ++k) final_state[state_offset + k] = final_taps[k];
  } else {
    // Ascending order: final_state[k] reads state sample k + local_length >= k, which is not yet overwritten.
    for (int k = 0; k < pad; ++k) final_state[state_offset + k] = sample(local_length - pad + k);
  }
}

// The all-one path (total_tokens == batch_size) takes the one-token fast path only for an exact row [b, b + 1]; any
// other valid row, including an empty one, runs serially, and malformed offsets do no work.
template <typename T>
__global__ void VarlenCausalConvDecodeKernel(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    const T* initial_state,
    T* __restrict__ output,
    T* final_state,
    T* state_update,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ capture_count,
    int batch_channels,
    int batch_size,
    int total_tokens,
    int channels,
    int kernel_size,
    int dilation,
    bool apply_silu,
    int state_update_capacity,
    const int32_t* __restrict__ tree_parent_ids) {
  const int bc = blockIdx.x * blockDim.x + threadIdx.x;
  if (bc >= batch_channels) {
    return;
  }

  const int b = bc / channels;
  const int c = bc % channels;
  const int32_t first = cu_seqlens[0];
  const int32_t last = cu_seqlens[batch_size];
  const int32_t start = cu_seqlens[b];
  const int32_t end = cu_seqlens[b + 1];
  if (first != 0 || last != total_tokens || start < 0 || start > end || end > total_tokens) {
    return;
  }
  if (start != b || end != b + 1) {
    // total_tokens == batch_size does not guarantee one token per row: a batch can pair an empty row with a longer
    // one. Such rows run their own token count here instead of being skipped.
    VarlenCausalConvSerialRow(input, weight, bias, initial_state, output, final_state, state_update, capture_count,
                              b, c, start, end - start, channels, kernel_size, dilation, apply_silu,
                              state_update_capacity, tree_parent_ids);
    return;
  }

  const int pad = (kernel_size - 1) * dilation;
  const int64_t state_offset = static_cast<int64_t>(bc) * pad;
  const int64_t weight_offset = static_cast<int64_t>(c) * kernel_size;
  if (tree_verify_device::TreeRowKindSerial(tree_parent_ids, start, 1) ==
      tree_verify_device::TreeRowKind::kInvalid) {
    // See VarlenCausalConvKernel: NaN output, final_state equal to initial_state, nothing captured.
    output[static_cast<int64_t>(b) * channels + c] = from_float<T>(tree_verify_device::InvalidTreeRowOutput());
    if (final_state != initial_state) {
      for (int k = 0; k < pad; ++k) {
        final_state[state_offset + k] = initial_state[state_offset + k];
      }
    }
    return;
  }
  const T input_value = input[static_cast<int64_t>(b) * channels + c];
  if (state_update != nullptr && capture_count[b] > 0) {
    state_update[static_cast<int64_t>(b) * state_update_capacity * channels + c] = input_value;
  }

  float sum = bias != nullptr ? to_float(bias[c]) : 0.0f;
  if (pad == 0) {
    // K=1 has no state storage and therefore no aliasing access.
    sum += to_float(weight[weight_offset]) * to_float(input_value);
  } else {
    // Compute the complete result from the old state before shifting in ascending order. Every
    // destination is written only after its source was consumed by the dot product, and
    // state[k + 1] is read before state[k] is overwritten, so initial_state == final_state is
    // explicitly safe. Tap k reads the state element dilation positions apart; the newest tap
    // (k = kernel_size - 1) is the incoming token itself.
    //
    // The state stores every one of the last pad raw samples, not only the dilated tap positions,
    // so the shift is always by one sample regardless of dilation: a slot that is between two taps
    // now becomes a tap slot on a later token. Shifting by dilation would drop those samples.
    for (int k = 0; k < kernel_size - 1; ++k) {
      sum += to_float(weight[weight_offset + k]) *
             to_float(initial_state[state_offset + static_cast<int64_t>(k) * dilation]);
    }
    sum += to_float(weight[weight_offset + kernel_size - 1]) * to_float(input_value);
    for (int k = 0; k < pad - 1; ++k) {
      final_state[state_offset + k] = initial_state[state_offset + k + 1];
    }
    final_state[state_offset + pad - 1] = input_value;
  }

  if (apply_silu) {
    sum = VarlenSilu(sum);
  }
  output[static_cast<int64_t>(b) * channels + c] = from_float<T>(sum);
}

// Deferred state updates: a request starts from its stored window shifted by the first
// pending_count[b] pending input values (pending layout [batch, state_update_capacity, channels]).
template <typename T>
struct ConvPending {
  const T* values = nullptr;
  const int32_t* count = nullptr;
};

template <typename T>
__device__ __forceinline__ int ConvPendingCount(const ConvPending<T>& pending, int b, int state_update_capacity) {
  return pending.count == nullptr ? 0 : max(0, min(pending.count[b], state_update_capacity));
}

// Element i of a channel-major ([channel][pad]) state tile that starts at tile_first_channel of request b.
template <typename T>
__device__ __forceinline__ T StageWindowElement(const T* initial_state, const ConvPending<T>& pending, int n,
                                                int b, int64_t tile_first_channel, int channels, int pad,
                                                int state_update_capacity, int64_t i) {
  const int64_t state_tile_offset = (static_cast<int64_t>(b) * channels + tile_first_channel) * pad;
  if (n == 0) {
    return initial_state[state_tile_offset + i];
  }
  const int64_t ct = i / pad;
  const int j = static_cast<int>(i - ct * pad) + n;
  if (j < pad) {
    return initial_state[state_tile_offset + ct * pad + j];
  }
  return pending.values[(static_cast<int64_t>(b) * state_update_capacity + (j - pad)) * channels +
                        tile_first_channel + ct];
}

template <typename T>
__device__ __forceinline__ T ReadStateOrInput(
    const T* __restrict__ input,
    const T* staged_state,
    int32_t start,
    int channels,
    int c,
    int pad,
    int local_position) {
  if (local_position < 0) {
    return staged_state[local_position + pad];
  }
  return input[(static_cast<int64_t>(start) + local_position) * channels + c];
}

// General ragged path. Each thread owns one channel and processes all tokens in
// the request serially. Consequently, lanes in a warp read and write contiguous
// channels of each packed token row instead of striding across rows by C.
//
// Dynamic shared memory contains the complete old K-1 state for every channel
// in the tile. All active threads finish staging and the complete block
// synchronizes before any output or final-state write. A channel
// belongs to exactly one tile, so this also makes initial_state == final_state
// safe without synchronization between blocks.
template <typename T>
__global__ void VarlenCausalConvKernel(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    const T* initial_state,
    T* __restrict__ output,
    T* final_state,
    T* state_update,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ capture_count,
    int batch_size,
    int total_tokens,
    int channels,
    int kernel_size,
    int dilation,
    bool apply_silu,
    int state_update_capacity,
    ConvPending<T> pending,
    const int32_t* __restrict__ tree_parent_ids) {
  const int tid = threadIdx.x;
  const int channel_tiles = static_cast<int>(
      (static_cast<int64_t>(channels) + blockDim.x - 1) / blockDim.x);
  const int64_t linear_block = static_cast<int64_t>(blockIdx.x);
  const int b = static_cast<int>(linear_block / channel_tiles);
  const int channel_tile = static_cast<int>(linear_block % channel_tiles);
  const int64_t tile_first_channel = static_cast<int64_t>(channel_tile) * blockDim.x;
  const int64_t c64 = tile_first_channel + tid;
  const bool channel_active = c64 < channels;
  const int c = channel_active ? static_cast<int>(c64) : 0;
  const int pad = (kernel_size - 1) * dilation;

  // These values are block-uniform. A malformed interval returns the complete
  // block before any input, state, or output access. An empty row is valid: it still shifts in its pending
  // updates and writes final_state, as on CPU.
  const int32_t first = cu_seqlens[0];
  const int32_t last = cu_seqlens[batch_size];
  const int32_t start = cu_seqlens[b];
  const int32_t end = cu_seqlens[b + 1];
  if (first != 0 || last != total_tokens ||
      start < 0 || start > end || end > total_tokens) {
    return;
  }
  const int local_length = end - start;
  const int captured = state_update == nullptr
                           ? 0
                           : max(0, min(min(capture_count[b], state_update_capacity), local_length));

  // Reached by every thread of the block: the interval check above is block-uniform. A malformed tree can only
  // reach the kernel on CUDA graph replay. Like an eager rejection it consumes nothing: NaN output, final_state
  // equal to initial_state (pending inputs not shifted in), no state_update capture.
  const tree_verify_device::TreeRowKind row_kind =
      tree_verify_device::TreeRowKindBlock(tree_parent_ids, start, local_length);
  if (row_kind == tree_verify_device::TreeRowKind::kInvalid) {
    if (!channel_active) {
      return;
    }
    const T nan_output = from_float<T>(tree_verify_device::InvalidTreeRowOutput());
    for (int t = 0; t < local_length; ++t) {
      output[(static_cast<int64_t>(start) + t) * channels + c] = nan_output;
    }
    if (final_state != initial_state) {
      const int64_t channel_state_offset = (static_cast<int64_t>(b) * channels + c) * pad;
      for (int k = 0; k < pad; ++k) {
        final_state[channel_state_offset + k] = initial_state[channel_state_offset + k];
      }
    }
    return;
  }

  extern __shared__ __align__(16) unsigned char shared_bytes[];
  T* staged_state = reinterpret_cast<T*>(shared_bytes);
  T* channel_state = staged_state + static_cast<int64_t>(tid) * pad;
  const int64_t state_offset =
      (static_cast<int64_t>(b) * channels + c) * pad;
  if (pad > 0) {
    // Cooperatively copy the channel-major state tile as one contiguous range.
    // channel_state remains the private per-thread view after the barrier.
    const int active_channels =
        min(static_cast<int>(blockDim.x), channels - static_cast<int>(tile_first_channel));
    const int64_t staged_elements = static_cast<int64_t>(active_channels) * pad;
    const int64_t state_tile_offset =
        (static_cast<int64_t>(b) * channels + tile_first_channel) * pad;
    // Keep this read in the same block that writes final_state below. CUDA
    // provides no cross-block ordering, so splitting token work across blocks
    // would race when initial_state and final_state alias.
    const int pending_n = ConvPendingCount(pending, b, state_update_capacity);
    for (int64_t i = tid; i < staged_elements; i += blockDim.x) {
      staged_state[i] = pending_n == 0
                            ? initial_state[state_tile_offset + i]
                            : StageWindowElement(initial_state, pending, pending_n, b, tile_first_channel, channels,
                                                 pad, state_update_capacity, i);
    }
    __syncthreads();
  }

  if (!channel_active) {
    return;
  }

  const int64_t weight_offset = static_cast<int64_t>(c) * kernel_size;
  const float bias_value = bias != nullptr ? to_float(bias[c]) : 0.0f;
  const int token_limit = local_length;
  const bool is_tree = row_kind == tree_verify_device::TreeRowKind::kTree && dilation == 1;
  if (is_tree) {
    for (int t = 0; t < token_limit; ++t) {
      T taps[8];
      int cur = t;
      int state_slot = pad - 1;
      for (int k = kernel_size - 1; k >= 0; --k) {
        if (cur >= 0 && cur < local_length) {
          taps[k] = input[(static_cast<int64_t>(start) + cur) * channels + c];
          const int next_parent = tree_parent_ids[start + cur];
          cur = (next_parent >= 0 && next_parent < cur) ? next_parent : -1;
        } else {
          taps[k] = (state_slot >= 0) ? channel_state[state_slot] : from_float<T>(0.0f);
          --state_slot;
        }
      }
      float sum = bias_value;
      for (int k = 0; k < kernel_size; ++k) {
        sum += to_float(weight[weight_offset + k]) * to_float(taps[k]);
      }
      if (apply_silu) {
        sum = VarlenSilu(sum);
      }
      output[(static_cast<int64_t>(start) + t) * channels + c] = from_float<T>(sum);
      if (t < captured) {
        state_update[(static_cast<int64_t>(b) * state_update_capacity + t) * channels + c] =
            input[(static_cast<int64_t>(start) + t) * channels + c];
      }
    }
    if (pad == 0) {
      return;
    }
    const bool deferred_row = pending.count != nullptr && state_update != nullptr && local_length > 0 &&
                              min(capture_count[b], state_update_capacity) == local_length;
    if (deferred_row) {
      for (int k = 0; k < pad; ++k) {
        final_state[state_offset + k] = channel_state[k];
      }
    } else {
      T final_taps[8];
      int cur = local_length - 1;
      int state_slot = pad - 1;
      for (int k = pad - 1; k >= 0; --k) {
        if (cur >= 0 && cur < local_length) {
          final_taps[k] = input[(static_cast<int64_t>(start) + cur) * channels + c];
          const int next_parent = tree_parent_ids[start + cur];
          cur = (next_parent >= 0 && next_parent < cur) ? next_parent : -1;
        } else {
          final_taps[k] = (state_slot >= 0) ? channel_state[state_slot] : from_float<T>(0.0f);
          --state_slot;
        }
      }
      for (int k = 0; k < pad; ++k) {
        final_state[state_offset + k] = final_taps[k];
      }
    }
    return;
  }
  for (int t = 0; t < token_limit; ++t) {
    float sum = bias_value;
    for (int k = 0; k < kernel_size; ++k) {
      sum += to_float(weight[weight_offset + k]) *
             to_float(ReadStateOrInput(input, channel_state, start, channels, c, pad,
                                       t - pad + k * dilation));
    }
    if (apply_silu) {
      sum = VarlenSilu(sum);
    }
    output[(static_cast<int64_t>(start) + t) * channels + c] = from_float<T>(sum);
    if (t < captured) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + t) * channels + c] =
          input[(static_cast<int64_t>(start) + t) * channels + c];
    }
  }

  if (pad == 0) {
    return;
  }

  // final_state is always fully written, including when local_length < pad.
  // This block staged the corresponding initial_state tile before any write,
  // which is required by the documented same-allocation contract.
  // A deferred row (every token captured) keeps the window it started from; the caller applies its
  // captured inputs as pending updates on the next step.
  const bool deferred_row = pending.count != nullptr && state_update != nullptr && local_length > 0 &&
                            min(capture_count[b], state_update_capacity) == local_length;
  for (int k = 0; k < pad; ++k) {
    final_state[state_offset + k] =
        deferred_row ? channel_state[k]
                     : ReadStateOrInput(input, channel_state, start, channels, c, pad, local_length - pad + k);
  }
}

constexpr int kConvBodyTokensPerTile = 16;

// Phase 1 of the two-phase prefill path: stages initial_state, computes the leading
// prefix tokens (t < max(pad, state_update_capacity)) that depend on initial_state or
// write state_update, and writes final_state. Because only t < pad reads initial_state,
// Phase 2 (t >= prefix_limit) can then run across 2D (channel, token) tiles with no
// cross-block aliasing hazard even when initial_state == final_state.
template <typename T>
__global__ void VarlenCausalConvPrefixAndStateKernel(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    const T* initial_state,
    T* __restrict__ output,
    T* final_state,
    T* state_update,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ capture_count,
    int batch_size,
    int total_tokens,
    int channels,
    int kernel_size,
    int dilation,
    bool apply_silu,
    int state_update_capacity,
    ConvPending<T> pending) {
  const int tid = threadIdx.x;
  const int channel_tiles = static_cast<int>(
      (static_cast<int64_t>(channels) + blockDim.x - 1) / blockDim.x);
  const int64_t linear_block = static_cast<int64_t>(blockIdx.x);
  const int b = static_cast<int>(linear_block / channel_tiles);
  const int channel_tile = static_cast<int>(linear_block % channel_tiles);
  const int64_t tile_first_channel = static_cast<int64_t>(channel_tile) * blockDim.x;
  const int64_t c64 = tile_first_channel + tid;
  const bool channel_active = c64 < channels;
  const int c = channel_active ? static_cast<int>(c64) : 0;
  const int pad = (kernel_size - 1) * dilation;

  const int32_t first = cu_seqlens[0];
  const int32_t last = cu_seqlens[batch_size];
  const int32_t start = cu_seqlens[b];
  const int32_t end = cu_seqlens[b + 1];
  // An empty row is valid: it still shifts in its pending updates and writes final_state.
  if (first != 0 || last != total_tokens ||
      start < 0 || start > end || end > total_tokens) {
    return;
  }
  const int local_length = end - start;
  const int captured = state_update == nullptr
                           ? 0
                           : max(0, min(min(capture_count[b], state_update_capacity), local_length));
  const int prefix_limit = min(local_length, max(pad, state_update_capacity));

  extern __shared__ __align__(16) unsigned char shared_bytes[];
  T* staged_state = reinterpret_cast<T*>(shared_bytes);
  T* channel_state = staged_state + static_cast<int64_t>(tid) * pad;
  const int64_t state_offset =
      (static_cast<int64_t>(b) * channels + c) * pad;
  if (pad > 0) {
    const int active_channels =
        min(static_cast<int>(blockDim.x), channels - static_cast<int>(tile_first_channel));
    const int64_t staged_elements = static_cast<int64_t>(active_channels) * pad;
    const int64_t state_tile_offset =
        (static_cast<int64_t>(b) * channels + tile_first_channel) * pad;
    const int pending_n = ConvPendingCount(pending, b, state_update_capacity);
    for (int64_t i = tid; i < staged_elements; i += blockDim.x) {
      staged_state[i] = pending_n == 0
                            ? initial_state[state_tile_offset + i]
                            : StageWindowElement(initial_state, pending, pending_n, b, tile_first_channel, channels,
                                                 pad, state_update_capacity, i);
    }
    __syncthreads();
  }

  if (!channel_active) {
    return;
  }

  const int64_t weight_offset = static_cast<int64_t>(c) * kernel_size;
  const float bias_value = bias != nullptr ? to_float(bias[c]) : 0.0f;
  for (int t = 0; t < prefix_limit; ++t) {
    float sum = bias_value;
    for (int k = 0; k < kernel_size; ++k) {
      sum += to_float(weight[weight_offset + k]) *
             to_float(ReadStateOrInput(input, channel_state, start, channels, c, pad,
                                       t - pad + k * dilation));
    }
    if (apply_silu) {
      sum = VarlenSilu(sum);
    }
    output[(static_cast<int64_t>(start) + t) * channels + c] = from_float<T>(sum);
    if (t < captured) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + t) * channels + c] =
          input[(static_cast<int64_t>(start) + t) * channels + c];
    }
  }

  if (pad == 0) {
    return;
  }

  // A deferred row (every token captured) keeps the window it started from; the caller applies its
  // captured inputs as pending updates on the next step.
  const bool deferred_row = pending.count != nullptr && state_update != nullptr && local_length > 0 &&
                            min(capture_count[b], state_update_capacity) == local_length;
  for (int k = 0; k < pad; ++k) {
    final_state[state_offset + k] =
        deferred_row ? channel_state[k]
                     : ReadStateOrInput(input, channel_state, start, channels, c, pad, local_length - pad + k);
  }
}

// Packed token tiles are shared across requests, rather than replicated for each request.
// Each tile clips its work to request boundaries and skips the state-dependent prefix.
template <typename T>
__global__ void VarlenCausalConvBodyKernel(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ output,
    const int32_t* __restrict__ cu_seqlens,
    int batch_size,
    int total_tokens,
    int channels,
    int kernel_size,
    int dilation,
    bool apply_silu,
    int state_update_capacity) {
  const int32_t first = cu_seqlens[0];
  const int32_t last = cu_seqlens[batch_size];
  if (first != 0 || last != total_tokens) {
    return;
  }

  const int64_t packed_begin_64 = static_cast<int64_t>(blockIdx.y) * kConvBodyTokensPerTile;
  if (packed_begin_64 >= total_tokens) {
    return;
  }
  const int packed_begin = static_cast<int>(packed_begin_64);
  const int packed_end = static_cast<int>(
      min(static_cast<int64_t>(total_tokens), packed_begin_64 + kConvBodyTokensPerTile));
  int b = 0;
  int upper = batch_size;
  while (b + 1 < upper) {
    const int mid = b + (upper - b) / 2;
    if (cu_seqlens[mid] <= packed_begin) {
      b = mid;
    } else {
      upper = mid;
    }
  }

  const int pad = (kernel_size - 1) * dilation;
  const int prefix_limit = max(pad, state_update_capacity);
  const int64_t c64 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c64 >= channels) {
    return;
  }
  const int c = static_cast<int>(c64);

  const int64_t weight_offset = static_cast<int64_t>(c) * kernel_size;
  const float bias_value = bias != nullptr ? to_float(bias[c]) : 0.0f;

  for (; b < batch_size; ++b) {
    const int32_t start = cu_seqlens[b];
    const int32_t end = cu_seqlens[b + 1];
    // An empty row is valid and must not end the tile: it has t_end == 0 below, so the loop moves on to the next row.
    if (start < 0 || start > end || end > total_tokens || end <= packed_begin) {
      return;
    }
    if (start >= packed_end) {
      return;
    }
    const int t_begin = max(prefix_limit, packed_begin - start);
    const int t_end = min(end, packed_end) - start;
    if (t_begin >= t_end) {
      continue;
    }

    if (kernel_size == 4 && dilation == 1) {
      const float w0 = to_float(weight[weight_offset + 0]);
      const float w1 = to_float(weight[weight_offset + 1]);
      const float w2 = to_float(weight[weight_offset + 2]);
      const float w3 = to_float(weight[weight_offset + 3]);
      float x0 = to_float(input[(static_cast<int64_t>(start) + t_begin - 3) * channels + c]);
      float x1 = to_float(input[(static_cast<int64_t>(start) + t_begin - 2) * channels + c]);
      float x2 = to_float(input[(static_cast<int64_t>(start) + t_begin - 1) * channels + c]);
      for (int t = t_begin; t < t_end; ++t) {
        const float x3 = to_float(input[(static_cast<int64_t>(start) + t) * channels + c]);
        float sum = bias_value + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        if (apply_silu) {
          sum = VarlenSilu(sum);
        }
        output[(static_cast<int64_t>(start) + t) * channels + c] = from_float<T>(sum);
        x0 = x1;
        x1 = x2;
        x2 = x3;
      }
      continue;
    }

    for (int t = t_begin; t < t_end; ++t) {
      float sum = bias_value;
      for (int k = 0; k < kernel_size; ++k) {
        sum += to_float(weight[weight_offset + k]) *
               to_float(input[(static_cast<int64_t>(start) + t - pad + k * dilation) * channels + c]);
      }
      if (apply_silu) {
        sum = VarlenSilu(sum);
      }
      output[(static_cast<int64_t>(start) + t) * channels + c] = from_float<T>(sum);
    }
  }
}

__device__ __forceinline__ int FindVarlenSeqIndex(
    const int32_t* __restrict__ cu_seqlens, int batch_size, int tok) {
  int lo = 0;
  int hi = batch_size;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (__ldg(cu_seqlens + mid) <= tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

template <typename T>
__device__ __forceinline__ float ReadConvWeightElem(
    const T* __restrict__ weight_t, const float* __restrict__ weight_f32, int64_t idx) {
  return weight_f32 != nullptr ? __ldg(weight_f32 + idx) : to_float(weight_t[idx]);
}

template <typename T>
__global__ __launch_bounds__(256) void VarlenExtendedConvSerialK4Kernel(
    const T* __restrict__ input,
    const T* __restrict__ weight_t,
    const float* __restrict__ weight_f32,
    const T* __restrict__ bias,
    const T* initial_state,
    const T* __restrict__ kernel_delta,
    const T* __restrict__ residual,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ capture_count,
    bool fill_non_slice_state,
    const T* copy_base_state,
    bool fill_non_slice_upd,
    const T* copy_base_upd,
    T* __restrict__ output,
    T* final_state,
    T* __restrict__ state_update,
    int batch_size,
    int total_tokens,
    int channels,
    bool apply_silu,
    bool skip_connection,
    float output_scale,
    int state_update_capacity,
    int projected_taps,
    int groups,
    int group_size,
    int delta_offset,
    bool delta_group_major,
    int past_state_channels,
    int state_slice_offset,
    int out_state_channels,
    int out_slice_offset) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t slice_items = static_cast<int64_t>(batch_size) * channels;
  if (idx >= slice_items) {
    const int non_slice_channels = out_state_channels - channels;
    const int64_t rem_idx = idx - slice_items;
    if (non_slice_channels <= 0 || rem_idx >= static_cast<int64_t>(batch_size) * non_slice_channels) return;
    const int b = static_cast<int>(rem_idx / non_slice_channels);
    const int rem = static_cast<int>(rem_idx % non_slice_channels);
    const int c_out = (rem < out_slice_offset) ? rem : (rem + channels);
    if (fill_non_slice_state && final_state != nullptr) {
      const int64_t off = (static_cast<int64_t>(b) * out_state_channels + c_out) * 3;
      const T zero = from_float<T>(0.0f);
      final_state[off + 0] = (copy_base_state != nullptr) ? copy_base_state[off + 0] : zero;
      final_state[off + 1] = (copy_base_state != nullptr) ? copy_base_state[off + 1] : zero;
      final_state[off + 2] = (copy_base_state != nullptr) ? copy_base_state[off + 2] : zero;
    }
    if (fill_non_slice_upd && state_update != nullptr) {
      const T zero = from_float<T>(0.0f);
      for (int p = 0; p < state_update_capacity; ++p) {
        const int64_t u_off = (static_cast<int64_t>(b) * state_update_capacity + p) * out_state_channels + c_out;
        state_update[u_off] = (copy_base_upd != nullptr) ? copy_base_upd[u_off] : zero;
      }
    }
    return;
  }
  const int b = static_cast<int>(idx / channels);
  const int c = static_cast<int>(idx % channels);

  const int32_t first = __ldg(cu_seqlens);
  const int32_t last = __ldg(cu_seqlens + batch_size);
  const int32_t start = __ldg(cu_seqlens + b);
  const int32_t end = __ldg(cu_seqlens + b + 1);
  if (first != 0 || last != total_tokens || start < 0 || start > end || end > total_tokens) return;

  const int seq_len = end - start;
  const int captured = (state_update != nullptr && capture_count != nullptr)
                           ? max(0, min(min(__ldg(capture_count + b), state_update_capacity), seq_len))
                           : 0;
  const float bias_val = bias != nullptr ? to_float(bias[c]) : 0.0f;

  const T* p_ptr =
      initial_state + (static_cast<int64_t>(b) * past_state_channels + state_slice_offset + c) * 3;
  float s0 = to_float(p_ptr[0]);
  float s1 = to_float(p_ptr[1]);
  float s2 = to_float(p_ptr[2]);

  const int64_t w_base = static_cast<int64_t>(c) * 4;
  const float w0 = ReadConvWeightElem(weight_t, weight_f32, w_base + 0);
  const float w1 = ReadConvWeightElem(weight_t, weight_f32, w_base + 1);
  const float w2 = ReadConvWeightElem(weight_t, weight_f32, w_base + 2);
  const float w3 = ReadConvWeightElem(weight_t, weight_f32, w_base + 3);
  const int grp = (kernel_delta != nullptr) ? (c / group_size) : 0;

  for (int pos = 0; pos < seq_len; ++pos) {
    const int tok = start + pos;
    const T cur_t = input[static_cast<int64_t>(tok) * channels + c];
    const float cur = to_float(cur_t);
    float acc = bias_val + w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
    if (kernel_delta != nullptr) {
      if (delta_group_major) {
        const int64_t d_base =
            (static_cast<int64_t>(tok) * groups + grp) * projected_taps + delta_offset;
        acc += to_float(kernel_delta[d_base + 0]) * cur +
               to_float(kernel_delta[d_base + 1]) * s2 +
               to_float(kernel_delta[d_base + 2]) * s1 +
               to_float(kernel_delta[d_base + 3]) * s0;
      } else {
        const int64_t d_base =
            (static_cast<int64_t>(tok) * projected_taps + delta_offset) * groups + grp;
        acc += to_float(kernel_delta[d_base + 0 * groups]) * cur +
               to_float(kernel_delta[d_base + 1 * groups]) * s2 +
               to_float(kernel_delta[d_base + 2 * groups]) * s1 +
               to_float(kernel_delta[d_base + 3 * groups]) * s0;
      }
    }
    if (skip_connection) acc += cur;
    acc *= output_scale;
    if (apply_silu) acc = VarlenSilu(acc);
    T y = from_float<T>(acc);
    if (residual != nullptr) {
      y = from_float<T>(to_float(residual[static_cast<int64_t>(tok) * channels + c]) + to_float(y));
    }
    output[static_cast<int64_t>(tok) * channels + c] = y;
    if (pos < captured) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + pos) * out_state_channels +
                   out_slice_offset + c] = cur_t;
    }
    s0 = s1;
    s1 = s2;
    s2 = cur;
  }
  if (state_update != nullptr) {
    for (int pos = captured; pos < state_update_capacity; ++pos) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + pos) * out_state_channels +
                   out_slice_offset + c] = from_float<T>(0.0f);
    }
  }
  T* ns_ptr =
      final_state + (static_cast<int64_t>(b) * out_state_channels + out_slice_offset + c) * 3;
  ns_ptr[0] = from_float<T>(s0);
  ns_ptr[1] = from_float<T>(s1);
  ns_ptr[2] = from_float<T>(s2);
}

template <typename T>
__global__ __launch_bounds__(256) void VarlenExtendedConvSerialKernel(
    const T* __restrict__ input,
    const T* __restrict__ weight_t,
    const float* __restrict__ weight_f32,
    const T* __restrict__ bias,
    const T* initial_state,
    const T* __restrict__ kernel_delta,
    const T* __restrict__ residual,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ capture_count,
    T* __restrict__ output,
    T* final_state,
    T* __restrict__ state_update,
    int batch_size,
    int total_tokens,
    int channels,
    int kernel_size,
    int dilation,
    bool apply_silu,
    bool skip_connection,
    float output_scale,
    int state_update_capacity,
    int projected_taps,
    int groups,
    int group_size,
    int delta_offset,
    bool delta_group_major,
    int past_state_channels,
    int state_slice_offset,
    int out_state_channels,
    int out_slice_offset) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(batch_size) * channels) return;
  const int b = static_cast<int>(idx / channels);
  const int c = static_cast<int>(idx % channels);

  const int32_t first = __ldg(cu_seqlens);
  const int32_t last = __ldg(cu_seqlens + batch_size);
  const int32_t start = __ldg(cu_seqlens + b);
  const int32_t end = __ldg(cu_seqlens + b + 1);
  if (first != 0 || last != total_tokens || start < 0 || start > end || end > total_tokens) return;

  const int seq_len = end - start;
  const int captured = (state_update != nullptr && capture_count != nullptr)
                           ? max(0, min(min(__ldg(capture_count + b), state_update_capacity), seq_len))
                           : 0;
  const float bias_val = bias != nullptr ? to_float(bias[c]) : 0.0f;

  if (kernel_size == 4 && dilation == 1) {
    const T* p_ptr =
        initial_state + (static_cast<int64_t>(b) * past_state_channels + state_slice_offset + c) * 3;
    float s0 = to_float(p_ptr[0]);
    float s1 = to_float(p_ptr[1]);
    float s2 = to_float(p_ptr[2]);

    const int64_t w_base = static_cast<int64_t>(c) * 4;
    const float w0 = ReadConvWeightElem(weight_t, weight_f32, w_base + 0);
    const float w1 = ReadConvWeightElem(weight_t, weight_f32, w_base + 1);
    const float w2 = ReadConvWeightElem(weight_t, weight_f32, w_base + 2);
    const float w3 = ReadConvWeightElem(weight_t, weight_f32, w_base + 3);
    const int grp = (kernel_delta != nullptr) ? (c / group_size) : 0;

    for (int pos = 0; pos < seq_len; ++pos) {
      const int tok = start + pos;
      const T cur_t = input[static_cast<int64_t>(tok) * channels + c];
      const float cur = to_float(cur_t);
      float acc = bias_val + w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
      if (kernel_delta != nullptr) {
        if (delta_group_major) {
          const int64_t d_base =
              (static_cast<int64_t>(tok) * groups + grp) * projected_taps + delta_offset;
          acc += to_float(kernel_delta[d_base + 0]) * cur +
                 to_float(kernel_delta[d_base + 1]) * s2 +
                 to_float(kernel_delta[d_base + 2]) * s1 +
                 to_float(kernel_delta[d_base + 3]) * s0;
        } else {
          const int64_t d_base =
              (static_cast<int64_t>(tok) * projected_taps + delta_offset) * groups + grp;
          acc += to_float(kernel_delta[d_base + 0 * groups]) * cur +
                 to_float(kernel_delta[d_base + 1 * groups]) * s2 +
                 to_float(kernel_delta[d_base + 2 * groups]) * s1 +
                 to_float(kernel_delta[d_base + 3 * groups]) * s0;
        }
      }
      if (skip_connection) acc += cur;
      acc *= output_scale;
      if (apply_silu) acc = VarlenSilu(acc);
      T y = from_float<T>(acc);
      if (residual != nullptr) {
        y = from_float<T>(to_float(residual[static_cast<int64_t>(tok) * channels + c]) + to_float(y));
      }
      output[static_cast<int64_t>(tok) * channels + c] = y;
      if (pos < captured) {
        state_update[(static_cast<int64_t>(b) * state_update_capacity + pos) * out_state_channels +
                     out_slice_offset + c] = cur_t;
      }
      s0 = s1;
      s1 = s2;
      s2 = cur;
    }
    if (state_update != nullptr) {
      for (int pos = captured; pos < state_update_capacity; ++pos) {
        state_update[(static_cast<int64_t>(b) * state_update_capacity + pos) * out_state_channels +
                     out_slice_offset + c] = from_float<T>(0.0f);
      }
    }
    T* ns_ptr =
        final_state + (static_cast<int64_t>(b) * out_state_channels + out_slice_offset + c) * 3;
    ns_ptr[0] = from_float<T>(s0);
    ns_ptr[1] = from_float<T>(s1);
    ns_ptr[2] = from_float<T>(s2);
    return;
  }

  // General kernel_size in 1..8 with dilation == 1 (unrolled fixed arrays -> STACK:0)
  const int pad = kernel_size - 1;
  const T* p_ptr =
      initial_state + (static_cast<int64_t>(b) * past_state_channels + state_slice_offset + c) * pad;
  float st[7] = {};
  float wt[8] = {};
#pragma unroll
  for (int k = 0; k < 7; ++k) {
    if (k < pad) st[k] = to_float(p_ptr[k]);
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < kernel_size) wt[k] = ReadConvWeightElem(weight_t, weight_f32, static_cast<int64_t>(c) * kernel_size + k);
  }
  const int grp = (kernel_delta != nullptr) ? (c / group_size) : 0;

  for (int pos = 0; pos < seq_len; ++pos) {
    const int tok = start + pos;
    const T cur_t = input[static_cast<int64_t>(tok) * channels + c];
    const float cur = to_float(cur_t);
    float acc = bias_val;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k < pad) {
        acc += wt[k] * st[k];
      } else if (k == pad) {
        acc += wt[k] * cur;
      }
    }
    if (kernel_delta != nullptr) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j < kernel_size) {
          float sample = cur;
          if (j > 0) {
#pragma unroll
            for (int k = 0; k < 7; ++k) {
              if (k == pad - j) sample = st[k];
            }
          }
          const int64_t d_idx = delta_group_major
                                    ? ((static_cast<int64_t>(tok) * groups + grp) * projected_taps + delta_offset + j)
                                    : ((static_cast<int64_t>(tok) * projected_taps + delta_offset + j) * groups + grp);
          acc += to_float(kernel_delta[d_idx]) * sample;
        }
      }
    }
    if (skip_connection) acc += cur;
    acc *= output_scale;
    if (apply_silu) acc = VarlenSilu(acc);
    T y = from_float<T>(acc);
    if (residual != nullptr) {
      y = from_float<T>(to_float(residual[static_cast<int64_t>(tok) * channels + c]) + to_float(y));
    }
    output[static_cast<int64_t>(tok) * channels + c] = y;
    if (pos < captured) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + pos) * out_state_channels +
                   out_slice_offset + c] = cur_t;
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      if (k + 1 < pad) st[k] = st[k + 1];
    }
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      if (k == pad - 1) st[k] = cur;
    }
  }
  if (state_update != nullptr) {
    for (int pos = captured; pos < state_update_capacity; ++pos) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + pos) * out_state_channels +
                   out_slice_offset + c] = from_float<T>(0.0f);
    }
  }
  T* ns_ptr =
      final_state + (static_cast<int64_t>(b) * out_state_channels + out_slice_offset + c) * pad;
#pragma unroll
  for (int k = 0; k < 7; ++k) {
    if (k < pad) ns_ptr[k] = from_float<T>(st[k]);
  }
}

template <typename T>
__global__ __launch_bounds__(256) void VarlenExtendedConvPrefillKernel(
    const T* __restrict__ input,
    const T* __restrict__ weight_t,
    const float* __restrict__ weight_f32,
    const T* __restrict__ bias,
    const T* __restrict__ initial_state,
    const T* __restrict__ kernel_delta,
    const T* __restrict__ residual,
    const int32_t* __restrict__ cu_seqlens,
    T* __restrict__ output,
    int batch_size,
    int total_tokens,
    int channels,
    int kernel_size,
    bool apply_silu,
    bool skip_connection,
    float output_scale,
    int projected_taps,
    int groups,
    int group_size,
    int delta_offset,
    bool delta_group_major,
    int past_state_channels,
    int state_slice_offset) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= channels) return;
  if (__ldg(cu_seqlens) != 0 || __ldg(cu_seqlens + batch_size) != total_tokens) return;

  const float bias_val = bias != nullptr ? to_float(bias[c]) : 0.0f;
  const int grp = (kernel_delta != nullptr) ? (c / group_size) : 0;

  if (kernel_size == 4) {
    constexpr int kTokensPerBlock = 32;
    const int64_t w_base = static_cast<int64_t>(c) * 4;
    const float w0 = ReadConvWeightElem(weight_t, weight_f32, w_base + 0);
    const float w1 = ReadConvWeightElem(weight_t, weight_f32, w_base + 1);
    const float w2 = ReadConvWeightElem(weight_t, weight_f32, w_base + 2);
    const float w3 = ReadConvWeightElem(weight_t, weight_f32, w_base + 3);
    const int num_chunks = (total_tokens + kTokensPerBlock - 1) / kTokensPerBlock;

    for (int chunk = static_cast<int>(blockIdx.y); chunk < num_chunks; chunk += static_cast<int>(gridDim.y)) {
      const int tok_begin = chunk * kTokensPerBlock;
      const int tok_limit = min(total_tokens, tok_begin + kTokensPerBlock);
      int tok = tok_begin;
      while (tok < tok_limit) {
        const int b = FindVarlenSeqIndex(cu_seqlens, batch_size, tok);
        const int32_t start = __ldg(cu_seqlens + b);
        const int32_t end = __ldg(cu_seqlens + b + 1);
        if (start < 0 || tok < start || tok >= end || end > total_tokens) {
          ++tok;
          continue;
        }
        const int run_end = min(tok_limit, static_cast<int>(end));
        const int pos0 = tok - start;
        const T* p_ptr =
            initial_state + (static_cast<int64_t>(b) * past_state_channels + state_slice_offset + c) * 3;
        float s0 = (pos0 >= 3) ? to_float(input[static_cast<int64_t>(tok - 3) * channels + c])
                               : to_float(p_ptr[pos0]);
        float s1 = (pos0 >= 2) ? to_float(input[static_cast<int64_t>(tok - 2) * channels + c])
                               : to_float(p_ptr[pos0 + 1]);
        float s2 = (pos0 >= 1) ? to_float(input[static_cast<int64_t>(tok - 1) * channels + c])
                               : to_float(p_ptr[pos0 + 2]);
        for (; tok < run_end; ++tok) {
          const float cur = to_float(input[static_cast<int64_t>(tok) * channels + c]);
          float acc = bias_val + w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
          if (kernel_delta != nullptr) {
            if (delta_group_major) {
              const int64_t d_base =
                  (static_cast<int64_t>(tok) * groups + grp) * projected_taps + delta_offset;
              acc += to_float(kernel_delta[d_base + 0]) * cur +
                     to_float(kernel_delta[d_base + 1]) * s2 +
                     to_float(kernel_delta[d_base + 2]) * s1 +
                     to_float(kernel_delta[d_base + 3]) * s0;
            } else {
              const int64_t d_base =
                  (static_cast<int64_t>(tok) * projected_taps + delta_offset) * groups + grp;
              acc += to_float(kernel_delta[d_base + 0 * groups]) * cur +
                     to_float(kernel_delta[d_base + 1 * groups]) * s2 +
                     to_float(kernel_delta[d_base + 2 * groups]) * s1 +
                     to_float(kernel_delta[d_base + 3 * groups]) * s0;
            }
          }
          if (skip_connection) acc += cur;
          acc *= output_scale;
          if (apply_silu) acc = VarlenSilu(acc);
          T y = from_float<T>(acc);
          if (residual != nullptr) {
            y = from_float<T>(to_float(residual[static_cast<int64_t>(tok) * channels + c]) + to_float(y));
          }
          output[static_cast<int64_t>(tok) * channels + c] = y;
          s0 = s1;
          s1 = s2;
          s2 = cur;
        }
      }
    }
    return;
  }

  const int pad = kernel_size - 1;
  float wt[8] = {};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < kernel_size) wt[k] = ReadConvWeightElem(weight_t, weight_f32, static_cast<int64_t>(c) * kernel_size + k);
  }
  for (int tok = static_cast<int>(blockIdx.y); tok < total_tokens; tok += static_cast<int>(gridDim.y)) {
    const int b = FindVarlenSeqIndex(cu_seqlens, batch_size, tok);
    const int32_t start = __ldg(cu_seqlens + b);
    const int32_t end = __ldg(cu_seqlens + b + 1);
    if (start < 0 || tok < start || tok >= end || end > total_tokens) continue;
    const int pos = tok - start;
    const T* p_ptr =
        initial_state + (static_cast<int64_t>(b) * past_state_channels + state_slice_offset + c) * pad;
    const float cur = to_float(input[static_cast<int64_t>(tok) * channels + c]);
    float acc = bias_val;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k < pad) {
        const int rel = pos - (pad - k);
        const float sv = (rel >= 0) ? to_float(input[static_cast<int64_t>(start + rel) * channels + c])
                                    : to_float(p_ptr[rel + pad]);
        acc += wt[k] * sv;
      } else if (k == pad) {
        acc += wt[k] * cur;
      }
    }
    if (kernel_delta != nullptr) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j < kernel_size) {
          const int rel = pos - j;
          const float sv = (rel >= 0) ? to_float(input[static_cast<int64_t>(start + rel) * channels + c])
                                      : to_float(p_ptr[rel + pad]);
          const int64_t d_idx = delta_group_major
                                    ? ((static_cast<int64_t>(tok) * groups + grp) * projected_taps + delta_offset + j)
                                    : ((static_cast<int64_t>(tok) * projected_taps + delta_offset + j) * groups + grp);
          acc += to_float(kernel_delta[d_idx]) * sv;
        }
      }
    }
    if (skip_connection) acc += cur;
    acc *= output_scale;
    if (apply_silu) acc = VarlenSilu(acc);
    T y = from_float<T>(acc);
    if (residual != nullptr) {
      y = from_float<T>(to_float(residual[static_cast<int64_t>(tok) * channels + c]) + to_float(y));
    }
    output[static_cast<int64_t>(tok) * channels + c] = y;
  }
}

template <typename T>
__global__ __launch_bounds__(256) void VarlenExtendedConvPrefillStateKernel(
    const T* __restrict__ input,
    const T* initial_state,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ capture_count,
    bool fill_non_slice_state,
    const T* copy_base_state,
    bool fill_non_slice_upd,
    const T* copy_base_upd,
    T* final_state,
    T* __restrict__ state_update,
    int batch_size,
    int total_tokens,
    int channels,
    int pad,
    int past_state_channels,
    int state_slice_offset,
    int out_state_channels,
    int out_slice_offset,
    int state_update_capacity) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= batch_size) return;
  if (c >= channels) {
    const int non_slice_channels = out_state_channels - channels;
    const int rem = c - channels;
    if (non_slice_channels <= 0 || rem >= non_slice_channels) return;
    const int c_out = (rem < out_slice_offset) ? rem : (rem + channels);
    if (fill_non_slice_state && final_state != nullptr) {
      const int64_t off = (static_cast<int64_t>(b) * out_state_channels + c_out) * pad;
      const T zero = from_float<T>(0.0f);
      for (int k = 0; k < pad; ++k) {
        final_state[off + k] = (copy_base_state != nullptr) ? copy_base_state[off + k] : zero;
      }
    }
    if (fill_non_slice_upd && state_update != nullptr) {
      const T zero = from_float<T>(0.0f);
      for (int pos = 0; pos < state_update_capacity; ++pos) {
        const int64_t u_off = (static_cast<int64_t>(b) * state_update_capacity + pos) * out_state_channels + c_out;
        state_update[u_off] = (copy_base_upd != nullptr) ? copy_base_upd[u_off] : zero;
      }
    }
    return;
  }
  if (__ldg(cu_seqlens) != 0 || __ldg(cu_seqlens + batch_size) != total_tokens) return;

  const int32_t start = __ldg(cu_seqlens + b);
  const int32_t end = __ldg(cu_seqlens + b + 1);
  if (start < 0 || start > end || end > total_tokens) return;
  const int seq_len = end - start;

  const T* p_ptr =
      initial_state + (static_cast<int64_t>(b) * past_state_channels + state_slice_offset + c) * pad;
  T ns[7];
#pragma unroll
  for (int k = 0; k < 7; ++k) {
    if (k < pad) {
      const int rel = seq_len - (pad - k);
      ns[k] = (rel >= 0) ? input[static_cast<int64_t>(start + rel) * channels + c] : p_ptr[rel + pad];
    }
  }
  T* ns_ptr =
      final_state + (static_cast<int64_t>(b) * out_state_channels + out_slice_offset + c) * pad;
#pragma unroll
  for (int k = 0; k < 7; ++k) {
    if (k < pad) ns_ptr[k] = ns[k];
  }

  if (state_update != nullptr) {
    const int captured = (capture_count != nullptr)
                             ? max(0, min(min(__ldg(capture_count + b), state_update_capacity), seq_len))
                             : 0;
    for (int pos = 0; pos < state_update_capacity; ++pos) {
      state_update[(static_cast<int64_t>(b) * state_update_capacity + pos) * out_state_channels +
                   out_slice_offset + c] =
          (pos < captured) ? input[static_cast<int64_t>(start + pos) * channels + c]
                           : from_float<T>(0.0f);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void VarlenCopyStateNonSliceKernel(
    bool fill_state,
    const T* base_state,
    bool fill_upd,
    const T* base_upd,
    T* final_state,
    T* __restrict__ state_update,
    int batch_size,
    int slice_offset,
    int slice_channels,
    int out_state_channels,
    int pad,
    int cap) {
  const int non_slice_channels = out_state_channels - slice_channels;
  if (non_slice_channels <= 0) return;
  const int64_t total_items = static_cast<int64_t>(batch_size) * non_slice_channels;
  const T zero = from_float<T>(0.0f);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_items; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int b = static_cast<int>(idx / non_slice_channels);
    const int rem = static_cast<int>(idx % non_slice_channels);
    const int c = (rem < slice_offset) ? rem : (rem + slice_channels);
    if (fill_state && final_state != nullptr && base_state != final_state) {
      const int64_t off = (static_cast<int64_t>(b) * out_state_channels + c) * pad;
      for (int k = 0; k < pad; ++k) {
        final_state[off + k] = (base_state != nullptr) ? base_state[off + k] : zero;
      }
    }
    if (fill_upd && state_update != nullptr && base_upd != state_update) {
      for (int p = 0; p < cap; ++p) {
        const int64_t u_off = (static_cast<int64_t>(b) * cap + p) * out_state_channels + c;
        state_update[u_off] = (base_upd != nullptr) ? base_upd[u_off] : zero;
      }
    }
  }
}

}  // namespace

template <typename T>
Status LaunchVarlenCausalConvWithStateKernel(
    cudaStream_t stream,
    const T* input,
    const T* weight,
    const T* bias,
    const T* initial_state,
    T* output,
    T* final_state,
    T* state_update,
    const int32_t* cu_seqlens,
    const int32_t* capture_count,
    int batch_size,
    int total_tokens,
    bool all_ones,
    int channels,
    int kernel_size,
    int dilation,
    bool apply_silu,
    int max_threads_per_block,
    int state_update_capacity,
    const T* kernel_delta,
    const T* previous_mask,
    int projected_taps,
    int groups,
    int group_size,
    int delta_offset,
    const VarlenCausalConvExtendedParams* ext,
    const T* pending_state_update,
    const int32_t* pending_count,
    const int32_t* tree_parent_ids) {
  ConvPending<T> pending;
  pending.values = pending_state_update;
  pending.count = pending_count;
  ORT_RETURN_IF_NOT((pending_state_update == nullptr) == (pending_count == nullptr),
                    "VarlenCausalConvWithState pending_state_update and pending_count must be set together");
  ORT_RETURN_IF(pending_count != nullptr && (ext != nullptr || kernel_delta != nullptr || state_update_capacity <= 0),
                "VarlenCausalConvWithState pending state updates require the basic conv path and a positive capacity");
  if (ext != nullptr) {
    ORT_RETURN_IF_NOT(kernel_size >= 1 && kernel_size <= 8 && dilation == 1,
                      "VarlenCausalConvWithState extended mode requires kernel_size in 1..8 and dilation=1");
    const int pad = kernel_size - 1;
    const T* residual = static_cast<const T*>(ext->residual);
    const T* base_st = static_cast<const T*>(ext->base_final_state);
    const T* base_up = static_cast<const T*>(ext->base_state_update);
    const int non_slice_channels = ext->out_state_channels - channels;
    const bool need_st_fill =
        non_slice_channels > 0 && final_state != nullptr && pad > 0 && (base_st == nullptr || base_st != final_state);
    const bool need_up_fill =
        non_slice_channels > 0 && state_update != nullptr && state_update_capacity > 0 &&
        (base_up == nullptr || base_up != state_update);
    const bool want_copy = (need_st_fill || need_up_fill) && non_slice_channels > 0;
    const bool can_fuse_copy =
        want_copy && (!need_st_fill || initial_state != final_state || ext->state_slice_offset == ext->out_slice_offset);
    bool copy_fused = false;

    if (total_tokens > batch_size * 16 && batch_size <= 65535) {
      const unsigned int ch_blocks = static_cast<unsigned int>((channels + 255) / 256);
      const int tok_units = (kernel_size == 4) ? ((total_tokens + 31) / 32) : total_tokens;
      const unsigned int tok_grid = static_cast<unsigned int>(std::min(std::max(1, tok_units), 65535));
      VarlenExtendedConvPrefillKernel<T><<<dim3(ch_blocks, tok_grid), 256, 0, stream>>>(
          input, weight, ext->weight_f32, bias, initial_state, kernel_delta, residual,
          cu_seqlens, output, batch_size, total_tokens, channels, kernel_size, apply_silu,
          ext->skip_connection, ext->output_scale, projected_taps, groups, group_size,
          delta_offset, ext->delta_group_major, ext->past_state_channels, ext->state_slice_offset);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      const unsigned int st_ch_blocks = can_fuse_copy
                                            ? static_cast<unsigned int>((ext->out_state_channels + 255) / 256)
                                            : ch_blocks;
      VarlenExtendedConvPrefillStateKernel<T><<<dim3(st_ch_blocks, static_cast<unsigned int>(batch_size)), 256, 0, stream>>>(
          input, initial_state, cu_seqlens, capture_count,
          can_fuse_copy && need_st_fill,
          can_fuse_copy && need_st_fill ? base_st : nullptr,
          can_fuse_copy && need_up_fill,
          can_fuse_copy && need_up_fill ? base_up : nullptr,
          final_state, state_update,
          batch_size, total_tokens, channels, pad, ext->past_state_channels, ext->state_slice_offset,
          ext->out_state_channels, ext->out_slice_offset, state_update_capacity);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      copy_fused = can_fuse_copy;
    } else if (kernel_size == 4 && dilation == 1) {
      const int64_t total_bc = static_cast<int64_t>(batch_size) * (can_fuse_copy ? ext->out_state_channels : channels);
      const int64_t blocks = (total_bc + 255) / 256;
      ORT_RETURN_IF_NOT(blocks <= std::numeric_limits<int>::max(),
                        "VarlenCausalConvWithState grid exceeds INT_MAX blocks");
      const unsigned int grid = static_cast<unsigned int>(blocks);
      VarlenExtendedConvSerialK4Kernel<T><<<grid, 256, 0, stream>>>(
          input, weight, ext->weight_f32, bias, initial_state, kernel_delta, residual,
          cu_seqlens, capture_count,
          can_fuse_copy && need_st_fill,
          can_fuse_copy && need_st_fill ? base_st : nullptr,
          can_fuse_copy && need_up_fill,
          can_fuse_copy && need_up_fill ? base_up : nullptr,
          output, final_state, state_update,
          batch_size, total_tokens, channels, apply_silu,
          ext->skip_connection, ext->output_scale, state_update_capacity,
          projected_taps, groups, group_size, delta_offset, ext->delta_group_major,
          ext->past_state_channels, ext->state_slice_offset, ext->out_state_channels, ext->out_slice_offset);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      copy_fused = can_fuse_copy;
    } else {
      const int64_t total_bc = static_cast<int64_t>(batch_size) * channels;
      const int64_t blocks = (total_bc + 255) / 256;
      ORT_RETURN_IF_NOT(blocks <= std::numeric_limits<int>::max(),
                        "VarlenCausalConvWithState grid exceeds INT_MAX blocks");
      const unsigned int grid = static_cast<unsigned int>(blocks);
      VarlenExtendedConvSerialKernel<T><<<grid, 256, 0, stream>>>(
          input, weight, ext->weight_f32, bias, initial_state, kernel_delta, residual,
          cu_seqlens, capture_count, output, final_state, state_update,
          batch_size, total_tokens, channels, kernel_size, dilation, apply_silu,
          ext->skip_connection, ext->output_scale, state_update_capacity,
          projected_taps, groups, group_size, delta_offset, ext->delta_group_major,
          ext->past_state_channels, ext->state_slice_offset, ext->out_state_channels, ext->out_slice_offset);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (want_copy && !copy_fused) {
      const int64_t copy_items = static_cast<int64_t>(batch_size) * non_slice_channels;
      const unsigned int copy_grid = static_cast<unsigned int>(std::min<int64_t>(256, (copy_items + 255) / 256));
      VarlenCopyStateNonSliceKernel<T><<<copy_grid, 256, 0, stream>>>(
          need_st_fill,
          need_st_fill ? base_st : nullptr,
          need_up_fill,
          need_up_fill ? base_up : nullptr,
          final_state,
          state_update,
          batch_size,
          ext->out_slice_offset,
          channels,
          ext->out_state_channels,
          pad,
          state_update_capacity);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return Status::OK();
  }
  if (kernel_delta != nullptr) {
    const int threads = std::min(256, max_threads_per_block);
    const int64_t channel_tiles = (static_cast<int64_t>(channels) + threads - 1) / threads;
    const int64_t work = all_ones ? static_cast<int64_t>(batch_size) * channels
                                  : static_cast<int64_t>(batch_size) * channel_tiles;
    const int64_t blocks = all_ones ? (work + threads - 1) / threads : work;
    ORT_RETURN_IF_NOT(blocks <= std::numeric_limits<int>::max(),
                      "VarlenCausalConvWithState: dynamic kernel grid exceeds INT_MAX blocks");
    if (!all_ones && total_tokens > static_cast<int64_t>(batch_size) * 8) {
      const int64_t items = (static_cast<int64_t>(total_tokens) + batch_size) * channels;
      const int fused_blocks = static_cast<int>(std::min<int64_t>((items + threads - 1) / threads, 65535));
      VarlenDynamicCausalConvFusedKernel<T><<<fused_blocks, threads, 0, stream>>>(
          input, weight, initial_state, output, final_state, state_update, cu_seqlens, capture_count,
          kernel_delta, previous_mask, batch_size, total_tokens, channels, projected_taps,
          groups, group_size, delta_offset, state_update_capacity);
    } else if (all_ones) {
      VarlenDynamicCausalConvKernel<T, true><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
          input, weight, initial_state, output, final_state, state_update, cu_seqlens, capture_count,
          kernel_delta, previous_mask, batch_size, total_tokens, channels, projected_taps,
          groups, group_size, delta_offset, state_update_capacity);
    } else {
      VarlenDynamicCausalConvKernel<T, false><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
          input, weight, initial_state, output, final_state, state_update, cu_seqlens, capture_count,
          kernel_delta, previous_mask, batch_size, total_tokens, channels, projected_taps,
          groups, group_size, delta_offset, state_update_capacity);
    }
    return CUDA_CALL(cudaGetLastError());
  }

  // The single-token kernel reads the stored window directly; pending updates use the staged kernel.
  if (all_ones && pending_count == nullptr) {
    const int64_t batch_channels = static_cast<int64_t>(batch_size) * channels;
    ORT_RETURN_IF_NOT(batch_channels <= std::numeric_limits<int>::max(),
                      "VarlenCausalConvWithState: batch_size * channels exceeds INT_MAX");
    const int threads = std::min(256, max_threads_per_block);
    const int blocks = static_cast<int>((batch_channels + threads - 1) / threads);
    VarlenCausalConvDecodeKernel<T><<<blocks, threads, 0, stream>>>(
        input, weight, bias, initial_state, output, final_state, state_update,
        cu_seqlens, capture_count, static_cast<int>(batch_channels), batch_size, total_tokens,
        channels, kernel_size, dilation, apply_silu, state_update_capacity, tree_parent_ids);
    return CUDA_CALL(cudaGetLastError());
  }

  constexpr size_t kMaxStagedStateBytes = 48 * 1024;
  const size_t state_bytes_per_channel =
      static_cast<size_t>(kernel_size - 1) * static_cast<size_t>(dilation) * sizeof(T);
  // Stay within CUDA's portable 48-KiB per-block shared-memory budget instead
  // of requiring a device-specific dynamic-shared-memory opt-in. Practical
  // Qwen kernels use only a few state elements per channel and retain the full
  // 256-channel tile. For unusually wide kernels, reduce the tile; reject only
  // when one channel's old state alone cannot fit.
  ORT_RETURN_IF_NOT(state_bytes_per_channel <= kMaxStagedStateBytes,
                    "VarlenCausalConvWithState: one channel's kernel state requires more than 48 KiB");

  int threads_limit = std::min({256, max_threads_per_block, channels});
  if (state_bytes_per_channel > 0) {
    threads_limit = std::min(
        threads_limit, static_cast<int>(kMaxStagedStateBytes / state_bytes_per_channel));
  }
  ORT_RETURN_IF_NOT(threads_limit > 0,
                    "VarlenCausalConvWithState: no channel state fits in the shared-memory budget");

  int threads = threads_limit;
  if (threads_limit >= 32) {
    const int warp_aligned_limit = (threads_limit / 32) * 32;
    threads = channels < 32
                  ? 32
                  : std::min(warp_aligned_limit, ((channels + 31) / 32) * 32);
  }

  const int64_t channel_tiles = (static_cast<int64_t>(channels) + threads - 1) / threads;
  const int64_t general_blocks = static_cast<int64_t>(batch_size) * channel_tiles;
  ORT_RETURN_IF_NOT(general_blocks <= std::numeric_limits<int>::max(),
                    "VarlenCausalConvWithState: general kernel grid exceeds INT_MAX blocks");
  const size_t shared_memory_bytes = static_cast<size_t>(threads) * state_bytes_per_channel;

  const int pad = (kernel_size - 1) * dilation;
  const int prefix_limit = std::max(pad, state_update_capacity);
  // Short batched requests do not amortize a separate prefix/state launch; tree_parent_ids always uses the
  // unified kernel so branching rows are never convolved linearly by the body kernel.
  if (tree_parent_ids == nullptr &&
      total_tokens > static_cast<int64_t>(batch_size) *
                         (static_cast<int64_t>(prefix_limit) + kConvBodyTokensPerTile)) {
    const int64_t token_tiles =
        (static_cast<int64_t>(total_tokens) + kConvBodyTokensPerTile - 1) / kConvBodyTokensPerTile;
    if (token_tiles > 0 && token_tiles <= 65535) {
      VarlenCausalConvPrefixAndStateKernel<T><<<static_cast<unsigned int>(general_blocks), threads,
                                                shared_memory_bytes, stream>>>(
          input, weight, bias, initial_state, output, final_state, state_update,
          cu_seqlens, capture_count, batch_size, total_tokens, channels, kernel_size, dilation,
          apply_silu, state_update_capacity, pending);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      const dim3 body_grid(static_cast<unsigned int>(channel_tiles),
                           static_cast<unsigned int>(token_tiles));
      VarlenCausalConvBodyKernel<T><<<body_grid, threads, 0, stream>>>(
          input, weight, bias, output, cu_seqlens, batch_size, total_tokens, channels,
          kernel_size, dilation, apply_silu, state_update_capacity);
      return CUDA_CALL(cudaGetLastError());
    }
  }

  VarlenCausalConvKernel<T><<<static_cast<unsigned int>(general_blocks), threads,
                              shared_memory_bytes, stream>>>(
      input, weight, bias, initial_state, output, final_state, state_update,
      cu_seqlens, capture_count, batch_size, total_tokens, channels, kernel_size, dilation,
      apply_silu, state_update_capacity, pending, tree_parent_ids);
  return CUDA_CALL(cudaGetLastError());
}

template Status LaunchVarlenCausalConvWithStateKernel<float>(
    cudaStream_t, const float*, const float*, const float*, const float*,
    float*, float*, float*, const int32_t*, const int32_t*,
    int, int, bool, int, int, int, bool, int, int, const float*, const float*, int, int, int, int,
    const VarlenCausalConvExtendedParams*, const float*, const int32_t*, const int32_t*);

template Status LaunchVarlenCausalConvWithStateKernel<half>(
    cudaStream_t, const half*, const half*, const half*, const half*,
    half*, half*, half*, const int32_t*, const int32_t*,
    int, int, bool, int, int, int, bool, int, int, const half*, const half*, int, int, int, int,
    const VarlenCausalConvExtendedParams*, const half*, const int32_t*, const int32_t*);

template Status LaunchVarlenCausalConvWithStateKernel<__nv_bfloat16>(
    cudaStream_t, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
    const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*,
    const int32_t*, const int32_t*, int, int, bool, int, int, int, bool, int, int,
    const __nv_bfloat16*, const __nv_bfloat16*, int, int, int, int,
    const VarlenCausalConvExtendedParams*, const __nv_bfloat16*, const int32_t*, const int32_t*);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
