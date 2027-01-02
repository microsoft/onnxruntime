// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// GatedDeltaNetMixer for a speculative decoding verify window: the causal convolution, the gated delta rule and the
// gated RMS normalization of a Gated DeltaNet layer in one kernel (sm_90+; older GPUs run the unfused composition).
//
// A thread block cluster of one or two CTAs (kGroups) owns a value head of one sequence. Each CTA convolves the query
// and key channels of the head's key head and its own 128 / kGroups value channels, rounded to T as CausalConvWithState
// does, normalizes query and key and runs the recurrence with the arithmetic of the staged decode kernel of
// GatedDeltaNet: eight lanes carry a value column with its state in registers, and each group of eight lanes carries 4
// / kGroups columns, which share the loads of the key and query. Two CTAs write the rounded output rows into each
// other's shared memory, and a warp then normalizes a row of the head with the arithmetic of GatedRMSNormWarp128Kernel.
//
// A CTA nearly fills the registers of an SM, so two CTAs per head pay off only when the device has an SM for each of
// them: a second wave of CTAs doubles the latency. Both layouts give the same bits.
//
// The previous kernel may still run and write any input but a constant one, so only constant weights are loaded before
// the wait (griddepcontrol.wait). The states and the pending state updates usually have to come from memory. Before it
// waits, the kernel requests their cache lines for the L2 cache, which reads no value. It triggers its dependents when it
// starts: the output projection loads its weights while this kernel runs.
//
// kTree: the rows of a request form a speculative tree (Params::tree_parent_ids), and a row continues the path of its
// ancestors instead of the row before it. A convolution tap reads the ancestor at its distance. The recurrence keeps the
// incoming state S and adds what the ancestors contributed: after the path a_1 .. a_n the state is
//   W_0 S + sum_i W_i delta_i k_i^T    with W_i the product of the decays after a_i,
// so a row needs S k and S q, the products of its key and query with the keys of its ancestors, and their deltas.

#include "contrib_ops/cuda/bert/gated_delta_net_mixer_impl.h"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

#include "contrib_ops/cuda/bert/gated_delta_net_impl.h"
#include "contrib_ops/cuda/bert/gated_delta_net_mma.cuh"
#include "contrib_ops/cuda/bert/tree_parent_ids_device.cuh"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace gated_delta_net_mixer {

namespace {

namespace cg = cooperative_groups;
namespace gdn = gated_delta_net;

constexpr int kLanesPerCol = 8;                // lanes that share a value column in the recurrence
constexpr int kColGroups = 32 / kLanesPerCol;  // lane groups per warp
constexpr int kColStride = 32;                 // distance of the columns a lane group carries
constexpr int kRegs = kHeadSize / 32;          // query/key elements per lane in the normalization

// kGroups: CTAs per value head, the cluster size.
template <int kGroups>
struct Layout {
  static constexpr int kGroupCols = kHeadSize / kGroups;         // value columns per CTA
  static constexpr int kColsPerGroup = kGroupCols / kColStride;  // columns a lane group carries (same key and query)
  static constexpr int kRecurrenceWarps = kColStride / kColGroups;
  static constexpr int kConvChannels = 2 * kHeadSize + kGroupCols;  // query, key and this CTA's value channels
  static constexpr int kConvSlots = kGroups == 1 ? 2 : 1;           // channels per thread
  static constexpr int kWarps = kGroups == 1 ? 8 : (kConvChannels + kMaxTokens + 31) / 32;
  static constexpr int kThreads = kWarps * 32;
  static constexpr int kNormRows = (kMaxTokens + kGroups - 1) / kGroups;  // output rows each CTA normalizes
  // The (slot, thread) pairs after the channels compute a token's gates.
  static constexpr int kGateThread0 = kConvChannels - (kConvSlots - 1) * kThreads;
  // Pending transitions that are in registers at once.
  static constexpr int kFoldRegs = kGroups == 1 ? 2 : 4;
  static_assert(kWarps >= kMaxTokens && kWarps >= kRecurrenceWarps && kWarps >= kNormRows,
                "a warp per token, per recurrence column block and per output row");
  static_assert(kConvSlots * kThreads >= kConvChannels + kMaxTokens, "a thread per channel and per token's gates");
};

__device__ __forceinline__ float WarpReduce(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// SigmoidFloat of linear_attention_gates_impl.cu, which keeps the exponent argument non-positive. Both sides are
// computed and selected, so the lanes of a warp do not diverge on the sign.
__device__ __forceinline__ float SigmoidFloat(float x) {
  const float positive = 1.0f / (1.0f + expf(-x));
  const float e = expf(x);
  const float negative = e / (1.0f + e);
  return x > 0.0f ? positive : negative;
}

template <typename T>
__device__ __forceinline__ void Unpack4(uint2 u, float (&v)[4]) {
  const uint16_t b0 = static_cast<uint16_t>(u.x & 0xffffu);
  const uint16_t b1 = static_cast<uint16_t>(u.x >> 16);
  const uint16_t b2 = static_cast<uint16_t>(u.y & 0xffffu);
  const uint16_t b3 = static_cast<uint16_t>(u.y >> 16);
  v[0] = to_float(*reinterpret_cast<const T*>(&b0));
  v[1] = to_float(*reinterpret_cast<const T*>(&b1));
  v[2] = to_float(*reinterpret_cast<const T*>(&b2));
  v[3] = to_float(*reinterpret_cast<const T*>(&b3));
}

template <typename T>
__device__ __forceinline__ uint2 Pack4(const float (&v)[4]) {
  const T t0 = from_float<T>(v[0]);
  const T t1 = from_float<T>(v[1]);
  const T t2 = from_float<T>(v[2]);
  const T t3 = from_float<T>(v[3]);
  uint2 u;
  u.x = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&t0)) |
        (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&t1)) << 16);
  u.y = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&t2)) |
        (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&t3)) << 16);
  return u;
}

// One warp normalizes one 128-wide row: lane l owns elements 4l..4l+3. This is the arithmetic of
// GatedRMSNormWarp128Kernel.
template <typename T, bool kSilu>
__device__ __forceinline__ uint2 GatedNormRow(uint2 xv2, uint2 gv2, uint2 sv2, float epsilon) {
  float xv[4], gv[4], sv[4];
  Unpack4<T>(xv2, xv);
  Unpack4<T>(gv2, gv);
  Unpack4<T>(sv2, sv);
  float sum_sq = (xv[0] * xv[0] + xv[1] * xv[1]) + (xv[2] * xv[2] + xv[3] * xv[3]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + epsilon);
  float yv[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const float z = gv[m];
    const float normalized = xv[m] * inv_rms * sv[m];
    const float activated_gate = kSilu ? (z * SigmoidFloat(z)) : SigmoidFloat(z);
    yv[m] = normalized * activated_gate;
  }
  return Pack4<T>(yv);
}

__device__ __forceinline__ int OutputHead(int hv, int num_heads_qk, int group_size, bool transpose) {
  if (!transpose) return hv;
  const int hk = hv / group_size;
  return (hv - hk * group_size) * num_heads_qk + hk;
}

template <typename T>
__device__ __forceinline__ uint2 LoadU2(const T* p) {
  return *reinterpret_cast<const uint2*>(p);
}

// Convolution of one channel: the CausalConvWithState projection kernel's arithmetic for a 4-tap kernel.
template <typename T>
struct ConvChannel {
  float w[kKernelSize];
  float bias;
  T history[kMaxStateLength];   // the channel's history before the first token, oldest first
  float last[kKernelSize - 1];  // its last kernel_size - 1 entries
};

template <typename T>
__device__ __forceinline__ void LoadConvWeights(const Params<T>& p, int ch, ConvChannel<T>& c) {
#pragma unroll
  for (int tap = 0; tap < kKernelSize; ++tap) c.w[tap] = to_float(p.conv_weight[static_cast<int64_t>(ch) * kKernelSize + tap]);
  c.bias = p.conv_bias == nullptr ? 0.0f : to_float(p.conv_bias[ch]);
}

template <typename T>
__device__ __forceinline__ void LoadConvHistory(const Params<T>& p, int b, int conv_channels, int ch, int pending,
                                                ConvChannel<T>& c) {
  const T* past = p.past_conv + (static_cast<int64_t>(b) * conv_channels + ch) * p.state_length;
#pragma unroll
  for (int i = 0; i < kMaxStateLength; ++i) {
    if (i >= p.state_length) break;
    const int source = i + pending;
    c.history[i] =
        source < p.state_length
            ? past[source]
            : p.pending_conv[(static_cast<int64_t>(b) * p.capacity + source - p.state_length) * conv_channels + ch];
  }
#pragma unroll
  for (int i = 0; i < kKernelSize - 1; ++i) c.last[i] = to_float(c.history[p.state_length - (kKernelSize - 1) + i]);
}

// Output of position t, reading the channel's inputs x[0..t] (x[s] for s < 0 come from the history).
template <typename T>
__device__ __forceinline__ float ConvAt(const ConvChannel<T>& c, const float (&x)[kMaxTokens], int t) {
  float sum = c.bias;
#pragma unroll
  for (int tap = 0; tap < kKernelSize; ++tap) {
    const int source = t - (kKernelSize - 1) + tap;
    sum += (source >= 0 ? x[source >= 0 ? source : 0] : c.last[source < 0 ? kKernelSize - 1 + source : 0]) * c.w[tap];
  }
  sum = sum / (1.0f + expf(-sum));
  return to_float(from_float<T>(sum));
}

// The parents of a request's rows in one register: byte t holds 1 + the parent of row t. The row before the first one of a
// path is -1, the last entry of the past, and the one before that is -2.
__device__ __forceinline__ int ParentRow(uint64_t parents, int t) {
  return t < 0 ? t - 1 : static_cast<int>((parents >> (8 * t)) & 0xffu) - 1;
}

// ConvAt for row t of a tree. x points to the channel's input of row 0, `stride` elements apart from the next row's.
template <typename T>
__device__ __forceinline__ float ConvOnPath(const ConvChannel<T>& c, const float* x, int stride, uint64_t parents,
                                            int t) {
  static_assert(kKernelSize == 4, "three entries of the past");
  int row[kKernelSize];
  row[kKernelSize - 1] = t;
#pragma unroll
  for (int tap = kKernelSize - 2; tap >= 0; --tap) row[tap] = ParentRow(parents, row[tap + 1]);
  float sum = c.bias;
#pragma unroll
  for (int tap = 0; tap < kKernelSize; ++tap) {
    const float past = row[tap] == -1 ? c.last[2] : row[tap] == -2 ? c.last[1]
                                                                   : c.last[0];
    sum += (row[tap] >= 0 ? x[row[tap] * stride] : past) * c.w[tap];
  }
  sum = sum / (1.0f + expf(-sum));
  return to_float(from_float<T>(sum));
}

// Writes the channel's present state, which ends with its last state_length active inputs, and its compact state update.
template <typename T>
__device__ __forceinline__ void StoreConvState(const Params<T>& p, int b, int conv_channels, int ch,
                                               const ConvChannel<T>& c, const T (&x_raw)[kMaxTokens], int eff_len,
                                               bool deferred, bool malformed) {
  const int64_t row = (static_cast<int64_t>(b) * conv_channels + ch) * p.state_length;
  T* present = p.present_conv + row;
  // Position pos holds history entry pos + advance, or an input past the end of the history. A deferred request keeps
  // the history before its tokens.
  const int advance = deferred ? 0 : eff_len;
#pragma unroll
  for (int pos = 0; pos < kMaxStateLength; ++pos) {
    if (pos >= p.state_length) break;
    const int source = pos + advance;
    present[pos] = source < p.state_length ? c.history[source] : x_raw[source - p.state_length];
  }
  if (p.conv_update != nullptr && !malformed) {
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t < p.capacity) {
        p.conv_update[(static_cast<int64_t>(b) * p.capacity + t) * conv_channels + ch] =
            t < p.seq_len ? x_raw[t] : from_float<T>(0.0f);
      }
    }
  }
}

// Offsets of a transition's decay, key and delta in the compact recurrent state update.
template <typename T>
__device__ __forceinline__ int64_t UpdateDecayOffset(const Params<T>& p, int b, int t, int hv) {
  const int64_t row = static_cast<int64_t>(p.capacity) *
                      (p.num_heads_v + (p.num_heads_qk + p.num_heads_v) * static_cast<int64_t>(kHeadSize));
  return b * row + static_cast<int64_t>(t) * p.num_heads_v + hv;
}

template <typename T>
__device__ __forceinline__ int64_t UpdateKeyOffset(const Params<T>& p, int b, int t, int hk) {
  const int64_t row = static_cast<int64_t>(p.capacity) *
                      (p.num_heads_v + (p.num_heads_qk + p.num_heads_v) * static_cast<int64_t>(kHeadSize));
  return b * row + static_cast<int64_t>(p.capacity) * p.num_heads_v +
         (static_cast<int64_t>(t) * p.num_heads_qk + hk) * kHeadSize;
}

template <typename T>
__device__ __forceinline__ int64_t UpdateDeltaOffset(const Params<T>& p, int b, int t, int hv) {
  const int64_t row = static_cast<int64_t>(p.capacity) *
                      (p.num_heads_v + (p.num_heads_qk + p.num_heads_v) * static_cast<int64_t>(kHeadSize));
  return b * row +
         static_cast<int64_t>(p.capacity) * (p.num_heads_v + static_cast<int64_t>(p.num_heads_qk) * kHeadSize) +
         (static_cast<int64_t>(t) * p.num_heads_v + hv) * kHeadSize;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
// Split cluster barrier: arrive makes this thread's prior shared memory writes visible to the threads of the cluster
// that wait on the barrier afterwards.
__device__ __forceinline__ void ClusterArrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void ClusterArriveRelaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void ClusterWait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
#endif

// Requests the 128-byte lines of a range for the L2 cache. Each of `count` threads requests every count-th line.
__device__ __forceinline__ void PrefetchLines(const void* data, int64_t bytes, int index, int count) {
  for (int64_t offset = index * 128; offset < bytes; offset += count * 128) {
    onnxruntime::cuda::PrefetchL2(static_cast<const char*>(data) + offset);
  }
}

// Replays one captured transition on the value columns of a lane: S = decay * S + outer(key, delta).
template <int kCols>
__device__ __forceinline__ void ApplyTransition(float4 (&st)[kCols][4], const float4 (&key)[4], float decay,
                                                const float (&delta)[kCols]) {
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      st[c][i].x = fmaf(key[i].x, delta[c], st[c][i].x * decay);
      st[c][i].y = fmaf(key[i].y, delta[c], st[c][i].y * decay);
      st[c][i].z = fmaf(key[i].z, delta[c], st[c][i].z * decay);
      st[c][i].w = fmaf(key[i].w, delta[c], st[c][i].w * decay);
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
// Clusters and griddepcontrol need sm_90; the host launches this kernel only for an image built for sm_90+.
template <typename T, bool kSilu, int kGroups, bool kTree>
__global__ void GatedDeltaNetMixerKernel(const Params<T>) {}
#else
template <typename T, bool kSilu, int kGroups, bool kTree>
__global__ void __launch_bounds__(Layout<kGroups>::kThreads) __cluster_dims__(kGroups, 1, 1)
    GatedDeltaNetMixerKernel(const Params<T> p) {
  using L = Layout<kGroups>;
  constexpr int kGroupCols = L::kGroupCols;
  constexpr int kColsPerGroup = L::kColsPerGroup;
  constexpr int kConvChannels = L::kConvChannels;
  constexpr int kConvSlots = L::kConvSlots;
  constexpr int kThreads = L::kThreads;
  constexpr int kFoldRegs = L::kFoldRegs;
  __shared__ __align__(16) float s_q[kMaxTokens][kHeadSize];
  __shared__ __align__(16) float s_k[kMaxTokens][kHeadSize];
  __shared__ float s_v[kMaxTokens][kGroupCols];
  __shared__ float s_delta[kMaxTokens][kGroupCols];
  __shared__ float s_decay[kMaxTokens];
  __shared__ float s_beta[kMaxTokens];
  // The rounded recurrence output of the whole head: each CTA writes its columns here and into its peers' copies.
  __shared__ __align__(16) T s_row[kMaxTokens][kHeadSize];
  // Trees: k_a . k_t and k_a . q_t times the decays after row a for the rows a on the path to row t, 0 for other rows,
  // and the product of all decays of that path.
  __shared__ __align__(16) float s_key_key[kTree ? kMaxTokens : 1][kMaxTokens];
  __shared__ __align__(16) float s_key_query[kTree ? kMaxTokens : 1][kMaxTokens];
  __shared__ float s_path_decay[kTree ? kMaxTokens : 1];

  // Every CTA of the cluster must have started before a peer writes its shared memory; the wait is before the
  // recurrence.
  if constexpr (kGroups > 1) ClusterArriveRelaxed();
  cg::cluster_group cluster = cg::this_cluster();
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * 32 + lane;
  const int rank = static_cast<int>(cluster.block_rank());  // the column group, blockIdx.x
  const int hv = blockIdx.y;
  const int b = blockIdx.z;
  const int group_size = p.num_heads_v / p.num_heads_qk;
  const int hk = hv / group_size;
  const bool first_of_key_head = hv == hk * group_size;
  const int seq_len = p.seq_len;
  const int key_width = p.num_heads_qk * kHeadSize;
  const int conv_channels = 2 * key_width + p.num_heads_v * kHeadSize;
  // Recurrence warp w carries local columns w * kColGroups + lane / kLanesPerCol + c * kColStride.
  const bool recurrence = warp < L::kRecurrenceWarps;
  const int local_col = warp * kColGroups + lane / kLanesPerCol;
  const int j = lane % kLanesPerCol;

  // Convolution channel u = tid + slot * kThreads of the CTA: [0, 128) the key head's query, [128, 256) its key, then
  // this CTA's values. Rank 0 of the first value head of each key head writes the query and key states.
  int ch[kConvSlots];
  bool writes_state[kConvSlots];
#pragma unroll
  for (int slot = 0; slot < kConvSlots; ++slot) {
    const int u = tid + slot * kThreads;
    ch[slot] = u < kHeadSize       ? hk * kHeadSize + u
               : u < 2 * kHeadSize ? key_width + hk * kHeadSize + u - kHeadSize
               : u < kConvChannels ? 2 * key_width + hv * kHeadSize + rank * kGroupCols + u - 2 * kHeadSize
                                   : -1;
    writes_state[slot] = ch[slot] >= 0 && (u >= 2 * kHeadSize || (rank == 0 && first_of_key_head));
  }

  // The output projection is launched with programmatic dependent launch: it loads its constant weights before it waits
  // for this kernel, so it may start before this kernel has waited for its own producers.
  onnxruntime::cuda::GridLaunchDependents();
  // Request what this CTA loads of the states and the pending rows, one row per warp, after the wait.
  const bool has_pending = p.pending_count != nullptr;
  const int64_t state0 = ((static_cast<int64_t>(b) * p.num_heads_v + hv) * kHeadSize + rank * kGroupCols) * kHeadSize;
  PrefetchLines(p.past_state + state0, kGroupCols * kHeadSize * sizeof(float), tid, kThreads);
  if (has_pending && warp < p.capacity) {
    PrefetchLines(p.pending_state + UpdateDecayOffset(p, b, warp, hv), sizeof(float), lane, 32);
    PrefetchLines(p.pending_state + UpdateKeyOffset(p, b, warp, hk), kHeadSize * sizeof(float), lane, 32);
    PrefetchLines(p.pending_state + UpdateDeltaOffset(p, b, warp, hv) + rank * kGroupCols, kGroupCols * sizeof(float),
                  lane, 32);
  }
#pragma unroll
  for (int stream = 0; stream < 3; ++stream) {
    const int64_t channel0 = stream == 0   ? hk * kHeadSize
                             : stream == 1 ? key_width + hk * kHeadSize
                                           : 2 * key_width + hv * kHeadSize + rank * kGroupCols;
    const int64_t channels = stream < 2 ? kHeadSize : kGroupCols;
    if (warp == stream) {
      PrefetchLines(p.past_conv + (static_cast<int64_t>(b) * conv_channels + channel0) * p.state_length,
                    channels * p.state_length * sizeof(T), lane, 32);
    }
    if (has_pending && warp < p.capacity) {
      PrefetchLines(p.pending_conv + (static_cast<int64_t>(b) * p.capacity + warp) * conv_channels + channel0,
                    channels * sizeof(T), lane, 32);
    }
  }
  if (tid == 0) {
    if (has_pending) onnxruntime::cuda::PrefetchL2(p.pending_count + b);
    if (p.capture_count != nullptr) onnxruntime::cuda::PrefetchL2(p.capture_count + b);
    if constexpr (kTree) onnxruntime::cuda::PrefetchL2(p.tree_parent_ids + static_cast<int64_t>(b) * seq_len);
  }

  const int gate_token = tid - L::kGateThread0;
  const bool gate_thread = gate_token >= 0 && gate_token < seq_len;
  // Warp w normalizes output row kGroups * w + rank (see the end).
  const int norm_row = kGroups * warp + rank;
  const bool has_row = warp < L::kNormRows && norm_row < seq_len;
  // Only constant weights are read before the wait.
  if (!p.constant_weights) onnxruntime::cuda::GridWait();
  ConvChannel<T> conv[kConvSlots];
#pragma unroll
  for (int slot = 0; slot < kConvSlots; ++slot) {
    if (ch[slot] >= 0) LoadConvWeights(p, ch[slot], conv[slot]);
  }
  const float a_log = gate_thread ? p.a_log[hv] : 0.0f;
  const float dt_bias = gate_thread ? p.dt_bias[hv] : 0.0f;
  const uint2 sv2 = has_row ? LoadU2(p.norm_weight + lane * 4) : make_uint2(0u, 0u);
  if (p.constant_weights) onnxruntime::cuda::GridWait();

  // Issue the other loads before any of them is used. That includes the first transitions, whether pending or not.
  const bool captures = p.state_update != nullptr && p.capture_count != nullptr && p.capacity > 0;
  const int requested_captures = captures ? p.capture_count[b] : 0;
  const int requested_pending = has_pending ? p.pending_count[b] : -1;
  uint64_t parents = 0;
  bool malformed = false;  // as in GatedDeltaNet: NaN outputs, and the past states stay
  if constexpr (kTree) {
    // Every thread loads all parents, along with the counts above.
    int32_t parent[kMaxTokens];
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      parent[t] = t < seq_len ? p.tree_parent_ids[static_cast<int64_t>(b) * seq_len + t] : 0;
    }
    const bool linear = parent[0] == tree_verify::kLinearRowSentinel;
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t < seq_len) {
        const bool valid = tree_verify_device::TreeParentIsValid(parent[t], t, linear);
        malformed |= !valid;
        if (valid) parents |= static_cast<uint64_t>(linear ? t : parent[t] + 1) << (8 * t);
      }
    }
    if (malformed) parents = 0;
  }
  float4 fold_key[kFoldRegs][4];
  float fold_decay[kFoldRegs];
  float fold_delta[kFoldRegs][kColsPerGroup];
  const auto load_transitions = [&](int first, int count) {
#pragma unroll
    for (int r = 0; r < kFoldRegs; ++r) {
      const int t = first + r;
      if (t < count) {
        const float* key = p.pending_state + UpdateKeyOffset(p, b, t, hk) + 4 * j;
#pragma unroll
        for (int i = 0; i < 4; ++i) fold_key[r][i] = *reinterpret_cast<const float4*>(key + 32 * i);
        fold_decay[r] = p.pending_state[UpdateDecayOffset(p, b, t, hv)];
        const float* delta = p.pending_state + UpdateDeltaOffset(p, b, t, hv) + rank * kGroupCols + local_col;
#pragma unroll
        for (int c = 0; c < kColsPerGroup; ++c) fold_delta[r][c] = delta[c * kColStride];
      }
    }
  };
  if (recurrence) load_transitions(0, has_pending ? p.capacity : 0);

  // Read the whole incoming state before writing any of it, as the state may be updated in place.
  float4 st[kColsPerGroup][4];
  if (recurrence) {
#pragma unroll
    for (int c = 0; c < kColsPerGroup; ++c) {
      const float* state_row = p.past_state + state0 + (local_col + c * kColStride) * kHeadSize;
#pragma unroll
      for (int i = 0; i < 4; ++i) st[c][i] = *reinterpret_cast<const float4*>(state_row + 32 * i + 4 * j);
    }
  }
  // The convolution outputs and compact conv_update cover the whole window, while present_conv and the recurrence
  // advance only by run_len.
  const int64_t token0 = static_cast<int64_t>(b) * seq_len;
  T raw[kConvSlots][kMaxTokens];
#pragma unroll
  for (int slot = 0; slot < kConvSlots; ++slot) {
    const T* in = p.projected + token0 * p.projected_stride + ch[slot];
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      raw[slot][t] = ch[slot] >= 0 && t < seq_len ? in[t * p.projected_stride] : from_float<T>(0.0f);
    }
  }
  float raw_decay = 0.0f, raw_beta = 0.0f;
  if (gate_thread) {
    raw_decay = gdn::LoadGate<T>(p.decay, (token0 + gate_token) * p.decay_stride + hv, p.gates_in_input_type);
    raw_beta = gdn::LoadGate<T>(p.beta, (token0 + gate_token) * p.beta_stride + hv, p.gates_in_input_type);
  }
  const int head = OutputHead(hv, p.num_heads_qk, group_size, p.transpose_heads);
  uint2 gv2 = make_uint2(0u, 0u);
  if (has_row) gv2 = LoadU2(p.z + (token0 + norm_row) * p.z_stride + head * kHeadSize + lane * 4);
  int run_len = seq_len;
  if (p.active_rows != nullptr) {
    const int64_t active = *p.active_rows;
    if (active > 0 && active < seq_len) run_len = static_cast<int>(active);
  }
  if (malformed) run_len = 0;
  const int pending = malformed ? 0 : max(0, min(requested_pending, p.capacity));
  const bool deferred = p.defers && requested_pending >= 0 && min(requested_captures, p.capacity) >= run_len;
#pragma unroll
  for (int slot = 0; slot < kConvSlots; ++slot) {
    if (ch[slot] >= 0) LoadConvHistory(p, b, conv_channels, ch[slot], pending, conv[slot]);
  }

  const auto store_state = [&]() {
#pragma unroll
    for (int c = 0; c < kColsPerGroup; ++c) {
      float* state_row = p.present_state + state0 + (local_col + c * kColStride) * kHeadSize;
#pragma unroll
      for (int i = 0; i < 4; ++i) *reinterpret_cast<float4*>(state_row + 32 * i + 4 * j) = st[c][i];
    }
  };
  if (recurrence) {
    for (int first = 0; first < pending; first += kFoldRegs) {
      if (first > 0) load_transitions(first, pending);
#pragma unroll
      for (int r = 0; r < kFoldRegs; ++r) {
        if (first + r < pending) ApplyTransition(st, fold_key[r], fold_decay[r], fold_delta[r]);
      }
    }
    if (deferred) store_state();
  }

  if (gate_thread) {
    // The gates of the token, as GatedDeltaNet computes them. The softplus decay has no lower bound.
    s_decay[gate_token] = __expf(
        gdn::EffectiveDecay(raw_decay, &a_log, &dt_bias, 0, gdn::GateActivation::kSoftplusDecay, 0.0f));
    s_beta[gate_token] = gdn::EffectiveBeta(raw_beta, gdn::BetaActivation::kSigmoid);
  }
#pragma unroll
  for (int slot = 0; slot < kConvSlots; ++slot) {
    if (ch[slot] < 0) continue;
    const int u = tid + slot * kThreads;
    float x[kMaxTokens];
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) x[t] = to_float(raw[slot][t]);
    if constexpr (kTree) {
      // The ancestors differ per row, so the taps read the inputs from the place of the outputs.
      float* column =
          u < kHeadSize ? &s_q[0][u] : u < 2 * kHeadSize ? &s_k[0][u - kHeadSize]
                                                         : &s_v[0][u - 2 * kHeadSize];
      const int stride = u < 2 * kHeadSize ? kHeadSize : kGroupCols;
      float out[kMaxTokens];
#pragma unroll
      for (int t = 0; t < kMaxTokens; ++t) {
        if (t < seq_len) column[t * stride] = x[t];
      }
#pragma unroll
      for (int t = 0; t < kMaxTokens; ++t) {
        out[t] = t < seq_len ? ConvOnPath<T>(conv[slot], column, stride, parents, t) : 0.0f;
      }
#pragma unroll
      for (int t = 0; t < kMaxTokens; ++t) {
        if (t < seq_len) column[t * stride] = out[t];
      }
    }
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      if (!kTree && t < seq_len) {
        const float out = ConvAt<T>(conv[slot], x, t);
        if (u < kHeadSize) {
          s_q[t][u] = out;
        } else if (u < 2 * kHeadSize) {
          s_k[t][u - kHeadSize] = out;
        } else {
          s_v[t][u - 2 * kHeadSize] = out;
        }
      }
    }
    if (writes_state[slot]) {
      StoreConvState(p, b, conv_channels, ch[slot], conv[slot], raw[slot], run_len, deferred, malformed);
    }
  }
  __syncthreads();

  // L2-normalize query and key, one warp per token, as GatedDeltaNet does.
  if (warp < seq_len) {
    const int t = warp;
    float kv[kRegs], qv[kRegs];
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      kv[i] = s_k[t][lane + i * 32];
      qv[i] = s_q[t][lane + i * 32];
    }
    float nq = 0.0f, nk = 0.0f;
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      nq += qv[i] * qv[i];
      nk += kv[i] * kv[i];
    }
    const float rq = rsqrtf(WarpReduce(nq) + 1e-12f);
    const float rk = rsqrtf(WarpReduce(nk) + 1e-12f);
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
      s_q[t][lane + i * 32] = qv[i] * rq;
      s_k[t][lane + i * 32] = kv[i] * rk;
    }
  }
  __syncthreads();
  if constexpr (kTree) {
    if (warp < run_len) {
      const int t = warp;
      const float4 kt = *reinterpret_cast<const float4*>(&s_k[t][4 * lane]);
      const float4 qt = *reinterpret_cast<const float4*>(&s_q[t][4 * lane]);
      float weight[kMaxTokens], key_key[kMaxTokens], key_query[kMaxTokens];
      float path_decay = 1.0f;
      int ancestor = t;
#pragma unroll
      for (int a = kMaxTokens - 1; a >= 0; --a) {
        weight[a] = key_key[a] = key_query[a] = 0.0f;
        if (a == ancestor) {
          const float4 ka = *reinterpret_cast<const float4*>(&s_k[a][4 * lane]);
          key_key[a] = ka.x * kt.x + ka.y * kt.y + ka.z * kt.z + ka.w * kt.w;
          key_query[a] = ka.x * qt.x + ka.y * qt.y + ka.z * qt.z + ka.w * qt.w;
          weight[a] = path_decay;
          path_decay *= s_decay[a];
          ancestor = ParentRow(parents, a);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int a = 0; a < kMaxTokens; ++a) {
          key_key[a] += __shfl_xor_sync(0xffffffffu, key_key[a], off);
          key_query[a] += __shfl_xor_sync(0xffffffffu, key_query[a], off);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int a = 0; a < kMaxTokens; ++a) {
          s_key_key[t][a] = weight[a] * key_key[a];
          s_key_query[t][a] = weight[a] * key_query[a];
        }
        s_path_decay[t] = path_decay;
      }
    }
    __syncthreads();
  }
  if constexpr (kGroups > 1) ClusterWait();

  if (recurrence) {
    if constexpr (kTree) {
      // st stays the incoming state. Lane j of a group finishes column c = j, so it keeps that column's deltas.
      float deltas[kMaxTokens];
#pragma unroll
      for (int t = 0; t < kMaxTokens; ++t) {
        if (t >= run_len) break;
        float4 kk[4], qq[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          kk[i] = *reinterpret_cast<const float4*>(&s_k[t][32 * i + 4 * j]);
          qq[i] = *reinterpret_cast<const float4*>(&s_q[t][32 * i + 4 * j]);
        }
        float state_key = 0.0f, state_query = 0.0f;
#pragma unroll
        for (int c = 0; c < kColsPerGroup; ++c) {
          const float column_key = gdn::ColumnDot8Lanes(st[c], kk);
          const float column_query = gdn::ColumnDot8Lanes(st[c], qq);
          if (j == c) {
            state_key = column_key;
            state_query = column_query;
          }
        }
        if (j < kColsPerGroup) {
          const int col = local_col + j * kColStride;
          float retrieved = s_path_decay[t] * state_key;
          float out = s_path_decay[t] * state_query;
#pragma unroll
          for (int a = 0; a < t; ++a) {
            retrieved = fmaf(s_key_key[t][a], deltas[a], retrieved);
            out = fmaf(s_key_query[t][a], deltas[a], out);
          }
          deltas[t] = s_beta[t] * (s_v[t][col] - retrieved);
          out = fmaf(s_key_query[t][t], deltas[t], out);
          s_delta[t][col] = deltas[t];
          s_row[t][rank * kGroupCols + col] = static_cast<T>(p.scale * out);
        }
      }
    } else {
      for (int t = 0; t < run_len; ++t) {
        float4 kk[4], qq[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          kk[i] = *reinterpret_cast<const float4*>(&s_k[t][32 * i + 4 * j]);
          qq[i] = *reinterpret_cast<const float4*>(&s_q[t][32 * i + 4 * j]);
        }
        const float decay = s_decay[t];
        const float beta = s_beta[t];
#pragma unroll
        for (int c = 0; c < kColsPerGroup; ++c) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            st[c][i].x *= decay;
            st[c][i].y *= decay;
            st[c][i].z *= decay;
            st[c][i].w *= decay;
          }
        }
        float delta[kColsPerGroup];
#pragma unroll
        for (int c = 0; c < kColsPerGroup; ++c) {
          const float retrieved = gdn::ColumnDot8Lanes(st[c], kk);
          delta[c] = beta * (s_v[t][local_col + c * kColStride] - retrieved);
        }
#pragma unroll
        for (int c = 0; c < kColsPerGroup; ++c) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            st[c][i].x = fmaf(kk[i].x, delta[c], st[c][i].x);
            st[c][i].y = fmaf(kk[i].y, delta[c], st[c][i].y);
            st[c][i].z = fmaf(kk[i].z, delta[c], st[c][i].z);
            st[c][i].w = fmaf(kk[i].w, delta[c], st[c][i].w);
          }
        }
#pragma unroll
        for (int c = 0; c < kColsPerGroup; ++c) {
          const float out = gdn::ColumnDot8Lanes(st[c], qq);
          if (j == 0) {
            const int col = local_col + c * kColStride;
            s_row[t][rank * kGroupCols + col] = static_cast<T>(p.scale * out);
            s_delta[t][col] = delta[c];
          }
        }
      }
    }
    if (j == 0) {
      const T unused = static_cast<T>(malformed ? tree_verify_device::InvalidTreeRowOutput() : 0.0f);
      for (int t = run_len; t < seq_len; ++t) {
#pragma unroll
        for (int c = 0; c < kColsPerGroup; ++c) {
          s_row[t][rank * kGroupCols + local_col + c * kColStride] = unused;
        }
      }
    }
  }
  __syncthreads();
  if constexpr (kGroups > 1) {
    // Copy this CTA's columns of the rows into the peers' copies, 16 bytes per thread.
    constexpr int kChunksPerRow = kGroupCols * static_cast<int>(sizeof(T)) / 16;
    if (tid < seq_len * kChunksPerRow) {
      const int t = tid / kChunksPerRow;
      const int offset = t * kHeadSize + rank * kGroupCols + (tid % kChunksPerRow) * (16 / static_cast<int>(sizeof(T)));
      const uint4 chunk = *reinterpret_cast<const uint4*>(&s_row[0][0] + offset);
#pragma unroll
      for (int r = 1; r < kGroups; ++r) {
        *reinterpret_cast<uint4*>(cluster.map_shared_rank(&s_row[0][0], (rank + r) % kGroups) + offset) = chunk;
      }
    }
    // After this barrier every CTA holds the whole rows and no CTA touches a peer's shared memory again. No global
    // store is pending here, which keeps the fence of the arrive cheap.
    ClusterArrive();
    ClusterWait();
  }

  if (has_row) {
    // Rank r normalizes rows r, r + kGroups, ...
    *reinterpret_cast<uint2*>(p.output + ((token0 + norm_row) * p.num_heads_v + head) * kHeadSize + lane * 4) =
        GatedNormRow<T, kSilu>(LoadU2(&s_row[norm_row][lane * 4]), gv2, sv2, p.epsilon);
  }
  if (recurrence && !deferred) {
    if constexpr (kTree) {
      // The state after the last row: the transitions of its path, the one of the root first.
      uint64_t path = 0;
      int length = 0;
      for (int a = run_len - 1; a >= 0; a = ParentRow(parents, a)) {
        path = (path << 8) | static_cast<uint64_t>(a);
        ++length;
      }
      for (int i = 0; i < length; ++i, path >>= 8) {
        const int a = static_cast<int>(path & 0xffu);
        float4 key[4];
        float delta[kColsPerGroup];
#pragma unroll
        for (int r = 0; r < 4; ++r) key[r] = *reinterpret_cast<const float4*>(&s_k[a][32 * r + 4 * j]);
#pragma unroll
        for (int c = 0; c < kColsPerGroup; ++c) delta[c] = s_delta[a][local_col + c * kColStride];
        ApplyTransition(st, key, s_decay[a], delta);
      }
    }
    store_state();
  }
  if (captures) {
    const int capture_count = min(max(0, min(min(requested_captures, p.capacity), seq_len)), run_len);
    for (int idx = tid; idx < capture_count * kGroupCols; idx += kThreads) {
      const int t = idx / kGroupCols;
      p.state_update[UpdateDeltaOffset(p, b, t, hv) + rank * kGroupCols + idx % kGroupCols] =
          s_delta[t][idx % kGroupCols];
    }
    if (rank == 0) {
      if (tid < capture_count) p.state_update[UpdateDecayOffset(p, b, tid, hv)] = s_decay[tid];
      if (first_of_key_head) {
        for (int idx = tid; idx < capture_count * kHeadSize; idx += kThreads) {
          p.state_update[UpdateKeyOffset(p, b, idx / kHeadSize, hk) + idx % kHeadSize] =
              s_k[idx / kHeadSize][idx % kHeadSize];
        }
      }
    }
  }
}
#endif

template <typename T>
__global__ void FoldConvHistoryKernel(const T* past_conv, const T* pending_conv, const int32_t* pending_count,
                                      const int32_t* tree_parent_ids, T* folded, int seq_len, int conv_channels,
                                      int state_length, int capacity) {
  const int b = blockIdx.y;
  const bool invalid = tree_parent_ids != nullptr &&
                       tree_verify_device::TreeRowKindBlock(tree_parent_ids, static_cast<int64_t>(b) * seq_len,
                                                            seq_len) == tree_verify_device::TreeRowKind::kInvalid;
  const int pending = invalid ? 0 : max(0, min(pending_count[b], capacity));
  const int64_t row = static_cast<int64_t>(b) * conv_channels * state_length;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<int64_t>(conv_channels) * state_length; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int ch = static_cast<int>(i / state_length);
    const int source = static_cast<int>(i - static_cast<int64_t>(ch) * state_length) + pending;
    folded[row + i] =
        source < state_length
            ? past_conv[row + static_cast<int64_t>(ch) * state_length + source]
            : pending_conv[(static_cast<int64_t>(b) * capacity + source - state_length) * conv_channels + ch];
  }
}

template <typename T>
__global__ void KeepDeferredConvHistoryKernel(const T* folded, const int32_t* pending_count,
                                              const int32_t* capture_count, const int64_t* active_rows,
                                              const int32_t* tree_parent_ids, T* present_conv, int seq_len,
                                              int64_t elements_per_request, int capacity) {
  const int b = blockIdx.y;
  const bool invalid = tree_parent_ids != nullptr &&
                       tree_verify_device::TreeRowKindBlock(tree_parent_ids, static_cast<int64_t>(b) * seq_len,
                                                            seq_len) == tree_verify_device::TreeRowKind::kInvalid;
  int run_len = seq_len;
  if (active_rows != nullptr && *active_rows > 0 && *active_rows < seq_len) run_len = static_cast<int>(*active_rows);
  if (!invalid && (pending_count == nullptr || pending_count[b] < 0 || min(capture_count[b], capacity) < run_len)) {
    return;
  }
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < elements_per_request;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    present_conv[b * elements_per_request + i] = folded[b * elements_per_request + i];
  }
}

// One warp per (token, value head): normalizes the recurrence output core [tokens, Hv, 128] into output at the head's
// output position.
template <typename T, bool kSilu>
__global__ void __launch_bounds__(128) GatedDeltaNetMixerNormKernel(const T* core, const T* z, int64_t z_stride,
                                                                    const T* norm_weight, T* output, int64_t rows,
                                                                    int num_heads_qk, int num_heads_v, float epsilon,
                                                                    bool transpose_heads) {
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int64_t token = row / num_heads_v;
  const int hv = static_cast<int>(row - token * num_heads_v);
  const int head = OutputHead(hv, num_heads_qk, num_heads_v / num_heads_qk, transpose_heads);
  const uint2 xv2 = LoadU2(core + row * kHeadSize + lane * 4);
  const uint2 gv2 = LoadU2(z + token * z_stride + head * kHeadSize + lane * 4);
  const uint2 sv2 = LoadU2(norm_weight + lane * 4);
  *reinterpret_cast<uint2*>(output + (token * num_heads_v + head) * kHeadSize + lane * 4) =
      GatedNormRow<T, kSilu>(xv2, gv2, sv2, epsilon);
}

template <typename T, bool kSilu, int kGroups, bool kTree>
cudaError_t LaunchFused(const Params<T>& p, cudaStream_t stream) {
  onnxruntime::cuda::PreferSharedMemory<GatedDeltaNetMixerKernel<T, kSilu, kGroups, kTree>>();
  return onnxruntime::cuda::LaunchKernel(
      GatedDeltaNetMixerKernel<T, kSilu, kGroups, kTree>,
      dim3(kGroups, static_cast<unsigned int>(p.num_heads_v), static_cast<unsigned int>(p.batch)),
      dim3(32, Layout<kGroups>::kWarps, 1), stream, true, p);
}

template <typename T, bool kSilu, int kGroups>
cudaError_t LaunchFused(const Params<T>& p, cudaStream_t stream) {
  return p.tree_parent_ids != nullptr ? LaunchFused<T, kSilu, kGroups, true>(p, stream)
                                      : LaunchFused<T, kSilu, kGroups, false>(p, stream);
}

int DeviceSmCount() {
  static thread_local int cached_device = -1;
  static thread_local int cached_count = 0;
  int device = -1;
  if (cudaGetDevice(&device) == cudaSuccess && device != cached_device &&
      cudaDeviceGetAttribute(&cached_count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess) {
    cached_device = device;
  }
  return cached_count;
}

}  // namespace

bool SupportsFused(int batch, int seq_len, int num_heads_qk, int num_heads_v, int head_size_qk, int head_size_v,
                   int kernel_size, int state_length, size_t sizeof_t) {
  return batch > 0 && batch <= 65535 && seq_len > 0 && seq_len <= kMaxTokens && num_heads_qk > 0 &&
         num_heads_v > 0 && num_heads_v <= 65535 && num_heads_v % num_heads_qk == 0 &&
         head_size_qk == kHeadSize && head_size_v == kHeadSize && kernel_size == kKernelSize &&
         state_length >= kKernelSize - 1 && state_length <= kMaxStateLength && sizeof_t == 2;
}

// Clusters and griddepcontrol are compiled only for sm_90+. A kernel image JIT-compiled from older PTX holds the empty
// stub, so the fused kernel runs only when the loaded image was built for sm_90+.
template <typename T>
bool FusedKernelAvailable(int sm_major) {
  if (sm_major < 9) return false;
  static thread_local int cached_device = -1;
  static thread_local bool cached_available = false;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  if (device != cached_device) {
    auto image_ok = [](auto kernel) {
      cudaFuncAttributes attributes{};
      return cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= 90 &&
             attributes.binaryVersion >= 90;
    };
    cached_available =
        image_ok(GatedDeltaNetMixerKernel<T, true, 1, false>) &&
        image_ok(GatedDeltaNetMixerKernel<T, false, 1, false>) &&
        image_ok(GatedDeltaNetMixerKernel<T, true, 2, false>) &&
        image_ok(GatedDeltaNetMixerKernel<T, false, 2, false>) &&
        image_ok(GatedDeltaNetMixerKernel<T, true, 1, true>) &&
        image_ok(GatedDeltaNetMixerKernel<T, false, 1, true>) &&
        image_ok(GatedDeltaNetMixerKernel<T, true, 2, true>) &&
        image_ok(GatedDeltaNetMixerKernel<T, false, 2, true>);
    static_cast<void>(cudaGetLastError());
    cached_device = device;
  }
  return cached_available;
}

template <typename T>
Status LaunchGatedDeltaNetMixer(const Params<T>& p, cudaStream_t stream) {
  // An SM runs one block at a time. A head takes one block or a cluster of two, which needs about 5/8 of the time.
  const int64_t blocks = static_cast<int64_t>(p.num_heads_v) * p.batch;
  const int64_t sms = std::max(DeviceSmCount(), 1);
  const auto waves = [sms](int64_t count) { return (count + sms - 1) / sms; };
  const bool two_groups = 5 * waves(2 * blocks) < 8 * waves(blocks);
  const cudaError_t err =
      p.silu_gate ? (two_groups ? LaunchFused<T, true, 2>(p, stream) : LaunchFused<T, true, 1>(p, stream))
                  : (two_groups ? LaunchFused<T, false, 2>(p, stream) : LaunchFused<T, false, 1>(p, stream));
  CUDA_RETURN_IF_ERROR(err);
  return Status::OK();
}

template <typename T>
Status LaunchFoldConvHistory(const T* past_conv, const T* pending_conv, const int32_t* pending_count,
                             const int32_t* tree_parent_ids, T* folded, int batch, int seq_len, int conv_channels,
                             int state_length, int capacity, cudaStream_t stream) {
  const dim3 grid(32, static_cast<unsigned int>(batch));
  FoldConvHistoryKernel<T><<<grid, 256, 0, stream>>>(past_conv, pending_conv, pending_count, tree_parent_ids, folded,
                                                     seq_len, conv_channels, state_length, capacity);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::OK();
}

template <typename T>
Status LaunchKeepDeferredConvHistory(const T* folded, const int32_t* pending_count, const int32_t* capture_count,
                                     const int64_t* active_rows, const int32_t* tree_parent_ids, T* present_conv,
                                     int batch, int seq_len, int conv_channels, int state_length, int capacity,
                                     cudaStream_t stream) {
  const dim3 grid(32, static_cast<unsigned int>(batch));
  KeepDeferredConvHistoryKernel<T>
      <<<grid, 256, 0, stream>>>(folded, pending_count, capture_count, active_rows, tree_parent_ids, present_conv,
                                 seq_len, static_cast<int64_t>(conv_channels) * state_length, capacity);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::OK();
}

template <typename T>
Status LaunchGatedDeltaNetMixerNorm(const T* core, const T* z, int64_t z_stride, const T* norm_weight, T* output,
                                    int64_t tokens, int num_heads_qk, int num_heads_v, float epsilon, bool silu_gate,
                                    bool transpose_heads, cudaStream_t stream) {
  const int64_t rows = tokens * num_heads_v;
  const unsigned int blocks = static_cast<unsigned int>((rows + 3) / 4);
  if (silu_gate) {
    GatedDeltaNetMixerNormKernel<T, true><<<blocks, 128, 0, stream>>>(core, z, z_stride, norm_weight, output, rows,
                                                                      num_heads_qk, num_heads_v, epsilon,
                                                                      transpose_heads);
  } else {
    GatedDeltaNetMixerNormKernel<T, false><<<blocks, 128, 0, stream>>>(core, z, z_stride, norm_weight, output, rows,
                                                                       num_heads_qk, num_heads_v, epsilon,
                                                                       transpose_heads);
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::OK();
}

#define INSTANTIATE(T)                                                                                                 \
  template bool FusedKernelAvailable<T>(int);                                                                          \
  template Status LaunchGatedDeltaNetMixer<T>(const Params<T>&, cudaStream_t);                                         \
  template Status LaunchGatedDeltaNetMixerNorm<T>(const T*, const T*, int64_t, const T*, T*, int64_t, int, int, float, \
                                                  bool, bool, cudaStream_t);
INSTANTIATE(half)
INSTANTIATE(__nv_bfloat16)
#undef INSTANTIATE

#define INSTANTIATE_DEFERRED(T)                                                                                   \
  template Status LaunchFoldConvHistory<T>(const T*, const T*, const int32_t*, const int32_t*, T*, int, int, int, \
                                           int, int, cudaStream_t);                                               \
  template Status LaunchKeepDeferredConvHistory<T>(const T*, const int32_t*, const int32_t*, const int64_t*,      \
                                                   const int32_t*, T*, int, int, int, int, int, cudaStream_t);
INSTANTIATE_DEFERRED(float)
INSTANTIATE_DEFERRED(half)
INSTANTIATE_DEFERRED(__nv_bfloat16)
#undef INSTANTIATE_DEFERRED

}  // namespace gated_delta_net_mixer
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
