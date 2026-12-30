// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// EngramInjection in two kernels. Every intermediate value is rounded to T as the separate operators round it.
//
// The first kernel has a block per row and branch: it finishes the streams of the hyper connection, gates the value and
// normalizes it. The second one runs the causal convolution of the normalized values, adds everything up and writes the
// states. It overlaps the first one, which lets it start only after its own wait: whatever ran before the first kernel
// has finished then, so the second one reads the old state and the tree before it waits.
//
// A decode step runs these kernels once, between gigabytes of weights that replace the contents of the L2 cache. The
// kernels therefore fetch their instructions from device memory, which takes longer than running them. So the code is
// short, and the blocks of a short step run it twice: first while they wait for the kernel in front of them, without
// storing anything.

#include "contrib_ops/cuda/bert/engram_injection_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace engram {

namespace {

using onnxruntime::cuda::GridLaunchDependents;
using onnxruntime::cuda::GridWait;

constexpr int kConvThreads = 256;

template <typename T>
struct Vec {
  T v[kVector];
};

// kAligned: p is on an 8-byte boundary. A tensor bound at an element offset is read and written value by value.
template <bool kAligned, typename T>
__device__ __forceinline__ Vec<T> Load(const T* p) {
  Vec<T> r;
  if constexpr (kAligned) {
    *reinterpret_cast<uint2*>(&r) = *reinterpret_cast<const uint2*>(p);
  } else {
#pragma unroll
    for (int e = 0; e < kVector; ++e) r.v[e] = p[e];
  }
  return r;
}

template <bool kAligned, typename T>
__device__ __forceinline__ void Store(T* p, const Vec<T>& r) {
  if constexpr (kAligned) {
    *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(&r);
  } else {
#pragma unroll
    for (int e = 0; e < kVector; ++e) p[e] = r.v[e];
  }
}

template <typename T>
__device__ __forceinline__ float F(T v) {
  return static_cast<float>(v);
}

__device__ __forceinline__ float BlockSum(float value, float (&partial)[kGateThreads / 32]) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset);
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = value;
  __syncthreads();
  value = 0.0f;
#pragma unroll
  for (int w = 0; w < kGateThreads / 32; ++w) value += partial[w];
  __syncthreads();
  return value;
}

template <typename T, bool kAligned>
__global__ void __launch_bounds__(kGateThreads) EngramGateKernel(Args<T> a, int first_pass) {
  __shared__ float partial[kGateThreads / 32];
  __shared__ float partial2[kGateThreads / 32];
  const int64_t row = blockIdx.x / a.branches;
  const int branch = blockIdx.x % a.branches;
  const int column = threadIdx.x * kVector;
  const bool used = column < a.hidden;
  const int channels = a.branches * a.hidden;
  const int scale_offset = branch * a.hidden + column;
  float4 key_scale{}, query_scale{}, value_scale{};
  if (used) {
    key_scale = make_float4(a.key_scale[scale_offset], a.key_scale[scale_offset + 1], a.key_scale[scale_offset + 2],
                            a.key_scale[scale_offset + 3]);
    query_scale = make_float4(a.query_scale[scale_offset], a.query_scale[scale_offset + 1],
                              a.query_scale[scale_offset + 2], a.query_scale[scale_offset + 3]);
    value_scale = make_float4(a.value_scale[scale_offset], a.value_scale[scale_offset + 1],
                              a.value_scale[scale_offset + 2], a.value_scale[scale_offset + 3]);
  }
  const int64_t stream_offset = row * channels + scale_offset;
  const T* memory = a.memory + row * (channels + a.hidden);
#pragma unroll 1
  for (int pass = first_pass; pass < 2; ++pass) {
    const bool stores = pass == 1;
    if (stores) {
      GridWait();
      GridLaunchDependents();
    }
    Vec<T> x{}, key{}, value{}, block{};
    float block_gate = 0.0f;
    if (used) {
      x = Load<kAligned>(a.streams + stream_offset);
      key = Load<kAligned>(memory + scale_offset);
      value = Load<kAligned>(memory + channels + column);
      if (a.block_output != nullptr) {
        block = Load<kAligned>(a.block_output + row * a.hidden + column);
        block_gate = F(a.post_gate[row * a.branches + branch]);
      }
    }
    float key_square = 0.0f, query_square = 0.0f;
#pragma unroll
    for (int e = 0; e < kVector; ++e) {
      if (a.block_output != nullptr) {
        x.v[e] = static_cast<T>(F(x.v[e]) + F(static_cast<T>(block_gate * F(block.v[e]))));
      }
      key_square += F(key.v[e]) * F(key.v[e]);
      query_square += F(x.v[e]) * F(x.v[e]);
    }
    // The second kernel adds the rest in place.
    if (used && stores) Store<kAligned>(a.output + stream_offset, x);
    const float key_factor = rsqrtf(BlockSum(key_square, partial) / a.hidden + a.epsilon);
    const float query_factor = rsqrtf(BlockSum(query_square, partial2) / a.hidden + a.epsilon);
    float score = 0.0f;
#pragma unroll
    for (int e = 0; e < kVector; ++e) {
      const T k = static_cast<T>(F(key.v[e]) * key_factor * (&key_scale.x)[e]);
      const T q = static_cast<T>(F(x.v[e]) * query_factor * (&query_scale.x)[e]);
      score += F(static_cast<T>(F(k) * F(q)));
    }
    score = BlockSum(score, partial);
    // The signed square root of the score, behind a sigmoid.
    const float s = F(static_cast<T>(F(static_cast<T>(score)) / F(static_cast<T>(a.score_divisor))));
    const float root = F(static_cast<T>(sqrtf(fmaxf(fabsf(s), F(static_cast<T>(a.score_epsilon))))));
    const float logit = s > 0.0f ? root : (s < 0.0f ? -root : 0.0f);
    const float exponent = expf(-fabsf(logit));
    const T gate = static_cast<T>((logit > 0.0f ? 1.0f : exponent) / (1.0f + exponent));
    if (threadIdx.x == 0 && stores) a.gates[row * a.branches + branch] = gate;

    float value_square = 0.0f;
#pragma unroll
    for (int e = 0; e < kVector; ++e) {
      value.v[e] = static_cast<T>(F(gate) * F(value.v[e]));
      value_square += F(value.v[e]) * F(value.v[e]);
    }
    const float value_factor = rsqrtf(BlockSum(value_square, partial2) / a.hidden + a.epsilon);
#pragma unroll
    for (int e = 0; e < kVector; ++e) {
      value.v[e] = static_cast<T>(F(value.v[e]) * value_factor * (&value_scale.x)[e]);
    }
    if (used && stores) Store<kAligned>(a.normed + stream_offset, value);
  }
}

// The row that is `distance` steps before `row`: its ancestor in a tree, or minus the number of steps before the first
// row, which count back from the end of the old state.
__device__ __forceinline__ int SourceRow(const int* parents, bool tree, int row, int distance) {
  if (!tree) return row - distance;
  int steps = 0;
#pragma unroll 1
  while (steps < distance) {
    const int parent = parents[row];
    if (parent < 0 || parent >= row) break;  // a root, or an invalid parent, which counts as one
    row = parent;
    ++steps;
  }
  return steps == distance ? row : steps - distance;
}

// A thread per channel. grid.z covers the batches, grid.y the positions and then the rows of the new state.
template <typename T>
__global__ void __launch_bounds__(kConvThreads) EngramConvKernel(Args<T> a, int first_pass) {
  __shared__ int parents[kMaxTreeRows];
  GridLaunchDependents();
  const int channels = a.branches * a.hidden;
  const int channel = blockIdx.x * kConvThreads + threadIdx.x;
  const int64_t batch = blockIdx.z;
  const int position = blockIdx.y;
  const bool used = channel < channels;
  const int64_t first_row = a.row_offsets != nullptr ? a.row_offsets[batch] : batch * a.length;
  const int length = a.row_offsets != nullptr ? max(0, min(a.row_offsets[batch + 1] - a.row_offsets[batch], a.max_length)) : a.length;
  const T* rows = a.normed + first_row * channels + channel;
  const int64_t state_offset = (batch * channels + channel) * a.state_length;
  // The old state counts back from its end: source -1 is the row in front of the first one.
  const auto old_value = [&](int source) {
    return a.past_state != nullptr ? a.past_state[state_offset + a.state_length + source] : static_cast<T>(0.0f);
  };

  if (position >= a.max_length) {
    const int slot = position - a.max_length;
    const int source = slot + length - a.state_length;
    T value = used && source < 0 ? old_value(source) : static_cast<T>(0.0f);
    GridWait();
    if (used) {
      if (source >= 0) value = rows[static_cast<int64_t>(source) * channels];
      a.present_state[state_offset + slot] = value;
    }
    return;
  }

  if (position >= length) {  // a request with fewer rows than the grid
    GridWait();
    return;
  }
  bool tree = false;
  if (a.tree_parents != nullptr) {
    if (threadIdx.x < length) parents[threadIdx.x] = a.tree_parents[first_row + threadIdx.x];
    __syncthreads();
    tree = parents[0] != -2;
  }
  float weight[kTaps]{}, input[kTaps]{};
  int source[kTaps];
#pragma unroll
  for (int tap = 0; tap < kTaps; ++tap) {
    source[tap] = SourceRow(parents, tree, position, (kTaps - 1 - tap) * a.dilation);
    if (used) {
      weight[tap] = F(a.conv_weight[static_cast<int64_t>(channel) * kTaps + tap]);
      if (source[tap] < 0) input[tap] = F(old_value(source[tap]));
    }
  }
  const int64_t row = first_row + position;
#pragma unroll 1
  for (int pass = first_pass; pass < 2; ++pass) {
    const bool stores = pass == 1;
    if (stores) GridWait();
    if (!used) continue;
    const T own = rows[static_cast<int64_t>(position) * channels];
#pragma unroll
    for (int tap = 0; tap < kTaps - 1; ++tap) {
      if (source[tap] >= 0) input[tap] = F(rows[static_cast<int64_t>(source[tap]) * channels]);
    }
    const float x = F(a.output[row * channels + channel]);
    const float value = F(a.memory[row * (channels + a.hidden) + channels + channel % a.hidden]);
    const float gate = F(a.gates[row * a.branches + channel / a.hidden]);
    input[kTaps - 1] = F(own);
    float sum = 0.0f;
#pragma unroll
    for (int tap = 0; tap < kTaps; ++tap) sum += input[tap] * weight[tap];
    const T activated = static_cast<T>(sum / (1.0f + expf(-sum)));
    const T added = static_cast<T>(F(static_cast<T>(gate * value)) + F(activated));
    if (stores) {
      a.output[row * channels + channel] = static_cast<T>(x + F(added));
      if (a.state_update != nullptr && position < a.state_update_capacity) {
        a.state_update[(batch * a.state_update_capacity + position) * channels + channel] = own;
      }
    }
  }
}

template <auto kKernel, typename T>
cudaError_t LaunchBlocks(cudaStream_t stream, dim3 grid, int threads, bool programmatic, const Args<T>& args) {
  onnxruntime::cuda::PreferSharedMemory<kKernel>();
  // The blocks of a prompt do not wait long, and there are many.
  const int first_pass = programmatic && args.max_length <= kMaxTreeRows ? 0 : 1;
  if (programmatic) {
    return onnxruntime::cuda::LaunchOverlapped<kKernel>(grid, dim3(threads), stream, args, first_pass);
  }
  return onnxruntime::cuda::LaunchKernel(kKernel, grid, dim3(threads), stream, false, args, first_pass);
}

}  // namespace

template <typename T>
Status Launch(cudaStream_t stream, const Args<T>& args, bool constant_weights) {
  const int channels = args.branches * args.hidden;
  if (args.state_update != nullptr && args.row_offsets != nullptr) {
    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(args.state_update, 0,
                                         static_cast<size_t>(args.batch) * args.state_update_capacity * channels * sizeof(T), stream));
  } else if (args.state_update != nullptr && args.length < args.state_update_capacity) {
    // The rows behind the step must not show old contents of the memory.
    const size_t row_bytes = static_cast<size_t>(channels) * sizeof(T);
    CUDA_RETURN_IF_ERROR(cudaMemset2DAsync(args.state_update + static_cast<size_t>(args.length) * channels,
                                           args.state_update_capacity * row_bytes, 0,
                                           (args.state_update_capacity - args.length) * row_bytes,
                                           static_cast<size_t>(args.batch), stream));
  }
  const auto address = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  const bool aligned = ((address(args.streams) | address(args.block_output) | address(args.memory) |
                         address(args.output) | address(args.normed)) &
                        7u) == 0;
  const dim3 gate_grid(args.batch * args.length * args.branches);
  constexpr auto kAlignedGate = EngramGateKernel<T, true>;
  constexpr auto kGate = EngramGateKernel<T, false>;
  CUDA_RETURN_IF_ERROR(aligned
                           ? LaunchBlocks<kAlignedGate>(stream, gate_grid, kGateThreads, constant_weights, args)
                           : LaunchBlocks<kGate>(stream, gate_grid, kGateThreads, constant_weights, args));
  onnxruntime::cuda::StreamLaunchOrder::NoteBarrier(stream);
  const dim3 conv_grid((channels + kConvThreads - 1) / kConvThreads, args.max_length + args.state_length, args.batch);
  constexpr auto kConv = EngramConvKernel<T>;
  CUDA_RETURN_IF_ERROR(LaunchBlocks<kConv>(stream, conv_grid, kConvThreads, true, args));
  return Status::OK();
}

template Status Launch<half>(cudaStream_t, const Args<half>&, bool);
template Status Launch<__nv_bfloat16>(cudaStream_t, const Args<__nv_bfloat16>&, bool);

}  // namespace engram
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
