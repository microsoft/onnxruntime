// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/sparse/packed_dsa_indexer_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cub/cub.cuh>

#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

template <typename T>
__device__ __forceinline__ float ToFloat(T x);
template <>
__device__ __forceinline__ float ToFloat(float x) { return x; }
template <>
__device__ __forceinline__ float ToFloat(half x) { return __half2float(x); }
template <>
__device__ __forceinline__ float ToFloat(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T FromFloat(float x);
template <>
__device__ __forceinline__ float FromFloat(float x) { return x; }
template <>
__device__ __forceinline__ half FromFloat(float x) { return __float2half_rn(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 FromFloat(float x) { return __float2bfloat16_rn(x); }

// Smallest power of two s with amax / s <= 448 (0 for an all-zero block).
__device__ __forceinline__ float Pow2BlockScale(float amax) {
  const unsigned bits = __float_as_uint(amax / 448.0f);
  return __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
}

__device__ __forceinline__ float RoundE4M3(float x, float scale) {
  if (scale == 0.0f) return 0.0f;
  const __nv_fp8_e4m3 q(x / scale);
  return static_cast<float>(q) * scale;
}

// Max over a block whose size is a multiple of 32; every thread receives the result.
__device__ __forceinline__ float BlockMax(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float r = lane < static_cast<int>(blockDim.x >> 5) ? red[lane] : 0.0f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) r = fmaxf(r, __shfl_xor_sync(0xffffffffu, r, o));
  return r;
}

__device__ __forceinline__ uint32_t Sortable(float f) {
  const uint32_t u = __float_as_uint(f);
  return u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

// One block of head_size threads per packed token: locate its request and position, append its (rounded) key to the
// key state and write its (rounded) query heads to the scratch.
template <typename T>
__global__ void DsaPrepareKernel(const T* query, const T* key, const int32_t* cu, const int32_t* past, int batch,
                                 T* key_state, T* query_out, int32_t* positions, int32_t* requests, int num_heads,
                                 int head_size, int64_t capacity, bool fp8_round) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  int lo = 0, hi = batch - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (cu[mid] <= t) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int b = lo;
  const int64_t pos = static_cast<int64_t>(past[b]) + (t - cu[b]);
  if (tid == 0) {
    positions[t] = static_cast<int32_t>(pos);
    requests[t] = b;
  }
  float k = ToFloat(key[static_cast<int64_t>(t) * head_size + tid]);
  if (fp8_round) k = RoundE4M3(k, Pow2BlockScale(BlockMax(fabsf(k), red)));
  if (pos >= 0 && pos < capacity) key_state[(static_cast<int64_t>(b) * capacity + pos) * head_size + tid] = FromFloat<T>(k);
  for (int h = 0; h < num_heads; ++h) {
    const int64_t offset = (static_cast<int64_t>(t) * num_heads + h) * head_size + tid;
    float q = ToFloat(query[offset]);
    if (fp8_round) q = RoundE4M3(q, Pow2BlockScale(BlockMax(fabsf(q), red)));
    query_out[offset] = FromFloat<T>(q);
  }
}

constexpr int kScoreThreads = 256;

// Block (key tile, query): one thread per visible key computes sum_h w_h * relu(q_h . k) in float32.
template <typename T, int kHeads, int kHeadSize>
__global__ void __launch_bounds__(kScoreThreads)
    DsaScoreKernel(const T* query, const T* head_weights, const T* key_state, const int32_t* positions,
                   const int32_t* requests, int q0, int topk, int64_t capacity, int stride, float scale,
                   float* scores) {
  __shared__ float qs[kHeads * kHeadSize];
  __shared__ float ws[kHeads];
  const int qi = blockIdx.y;
  const int t = q0 + qi;
  // Must match DsaSelectKernel: only queries with more than topk visible keys need scores.
  const int visible = static_cast<int>(max(min(static_cast<int64_t>(positions[t]) + 1, capacity), int64_t{0}));
  if (visible <= topk) return;
  const int j0 = blockIdx.x * kScoreThreads;
  if (j0 >= visible) return;
  for (int i = threadIdx.x; i < kHeads * kHeadSize; i += kScoreThreads) {
    qs[i] = ToFloat(query[static_cast<int64_t>(t) * kHeads * kHeadSize + i]);
  }
  if (threadIdx.x < kHeads) ws[threadIdx.x] = ToFloat(head_weights[static_cast<int64_t>(t) * kHeads + threadIdx.x]);
  __syncthreads();
  const int j = j0 + threadIdx.x;
  if (j >= visible) return;
  const T* k = key_state + (static_cast<int64_t>(requests[t]) * capacity + j) * kHeadSize;
  float acc[kHeads];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) acc[h] = 0.0f;
  constexpr int kVec = 16 / sizeof(T);
#pragma unroll 4
  for (int d = 0; d < kHeadSize; d += kVec) {
    const uint4 raw = *reinterpret_cast<const uint4*>(k + d);
    const T* vals = reinterpret_cast<const T*>(&raw);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float x = ToFloat(vals[i]);
#pragma unroll
      for (int h = 0; h < kHeads; ++h) acc[h] = fmaf(qs[h * kHeadSize + d + i], x, acc[h]);
    }
  }
  float s = 0.0f;
#pragma unroll
  for (int h = 0; h < kHeads; ++h) s = fmaf(fmaxf(acc[h], 0.0f), ws[h], s);
  scores[static_cast<int64_t>(qi) * stride + j] = s * scale;
}

constexpr int kSelectThreads = 1024;

// One block per query: every visible position up to topk, otherwise the exact top-k by radix selection with the
// earliest position winning ties; positions are emitted in ascending order.
__global__ void __launch_bounds__(kSelectThreads)
    DsaSelectKernel(const float* scores, const int32_t* positions, int q0, int topk, int64_t capacity, int stride,
                    int32_t* selected, int32_t* counts) {
  using BlockScan = cub::BlockScan<int, kSelectThreads>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_remaining;
  const int qi = blockIdx.x;
  const int t = q0 + qi;
  const int visible = static_cast<int>(max(min(static_cast<int64_t>(positions[t]) + 1, capacity), int64_t{0}));
  int32_t* out = selected + static_cast<int64_t>(t) * topk;
  if (visible <= topk) {
    for (int i = threadIdx.x; i < topk; i += kSelectThreads) out[i] = i < visible ? i : -1;
    if (threadIdx.x == 0) counts[t] = visible;
    return;
  }
  const float* row = scores + static_cast<int64_t>(qi) * stride;
  uint32_t prefix = 0, mask = 0;
  int remaining = topk;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += kSelectThreads) hist[i] = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < visible; j += kSelectThreads) {
      const uint32_t u = Sortable(row[j]);
      if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int cum = 0, digit = 0;
      for (int d = 255; d >= 0; --d) {
        if (cum + hist[d] >= remaining) {
          digit = d;
          break;
        }
        cum += hist[d];
      }
      s_prefix = prefix | (static_cast<uint32_t>(digit) << shift);
      s_remaining = remaining - cum;
    }
    __syncthreads();
    prefix = s_prefix;
    remaining = s_remaining;
    mask |= 255u << shift;
    __syncthreads();
  }
  int eq_before = 0, out_before = 0;
  for (int base = 0; base < visible; base += kSelectThreads) {
    const int j = base + threadIdx.x;
    const uint32_t u = j < visible ? Sortable(row[j]) : 0u;
    const int gt = (j < visible && u > prefix) ? 1 : 0;
    const int eq = (j < visible && u == prefix) ? 1 : 0;
    int eq_rank = 0, eq_total = 0;
    BlockScan(scan_storage).ExclusiveSum(eq, eq_rank, eq_total);
    __syncthreads();
    const int take = gt | ((eq != 0 && eq_before + eq_rank < remaining) ? 1 : 0);
    int out_rank = 0, take_total = 0;
    BlockScan(scan_storage).ExclusiveSum(take, out_rank, take_total);
    __syncthreads();
    if (take) out[out_before + out_rank] = j;
    eq_before += eq_total;
    out_before += take_total;
  }
  if (threadIdx.x == 0) counts[t] = topk;
}

__global__ void DsaStateLengthsKernel(const int32_t* cu, const int32_t* past, int batch, int32_t* lengths) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < batch) {
    lengths[2 * b] = past[b] + (cu[b + 1] - cu[b]);
    lengths[2 * b + 1] = 0;
  }
}

template <typename T>
__global__ void Fp8BlockRoundTripKernel(const T* input, T* output, int64_t num_blocks, int block_size) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (blk >= num_blocks) return;
  const int lane = threadIdx.x & 31;
  const T* x = input + blk * block_size;
  T* y = output + blk * block_size;
  float amax = 0.0f;
  for (int i = lane; i < block_size; i += 32) amax = fmaxf(amax, fabsf(ToFloat(x[i])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float scale = Pow2BlockScale(amax);
  for (int i = lane; i < block_size; i += 32) y[i] = FromFloat<T>(RoundE4M3(ToFloat(x[i]), scale));
}

template <typename T, int kHeads>
void LaunchScore(cudaStream_t stream, const PackedDsaIndexerParams& p, const T* query, const T* head_weights,
                 const T* key_state, const int32_t* positions, const int32_t* requests, int q0, int nq,
                 float* scores) {
  const dim3 grid((p.score_stride + kScoreThreads - 1) / kScoreThreads, nq);
  DsaScoreKernel<T, kHeads, 128><<<grid, kScoreThreads, 0, stream>>>(
      query, head_weights, key_state, positions, requests, q0, p.index_topk, p.state_capacity, p.score_stride,
      p.scale, scores);
}

}  // namespace

size_t PackedDsaIndexerScoreFloats(const PackedDsaIndexerParams& params) {
  return static_cast<size_t>(params.query_chunk) * static_cast<size_t>(params.score_stride);
}

template <typename T>
Status LaunchPackedDsaIndexer(cudaStream_t stream, const PackedDsaIndexerParams& p, const T* query, const T* key,
                              const T* head_weights, const int32_t* cumulative_sequence_lengths,
                              const int32_t* past_sequence_lengths, T* key_state, int32_t* state_lengths,
                              int32_t* selected_indices, int32_t* selected_counts, T* query_scratch,
                              int32_t* position_scratch, float* score_scratch) {
  if (state_lengths != nullptr && p.batch_size > 0) {
    DsaStateLengthsKernel<<<(p.batch_size + 255) / 256, 256, 0, stream>>>(
        cumulative_sequence_lengths, past_sequence_lengths, p.batch_size, state_lengths);
  }
  if (p.total_tokens == 0) return CUDA_CALL(cudaGetLastError());
  int32_t* positions = position_scratch;
  int32_t* requests = position_scratch + p.total_tokens;
  DsaPrepareKernel<T><<<p.total_tokens, p.head_size, 0, stream>>>(
      query, key, cumulative_sequence_lengths, past_sequence_lengths, p.batch_size, key_state, query_scratch,
      positions, requests, p.num_heads, p.head_size, p.state_capacity, p.fp8_round);
  for (int q0 = 0; q0 < p.total_tokens; q0 += p.query_chunk) {
    const int nq = std::min(p.query_chunk, p.total_tokens - q0);
    switch (p.num_heads) {
      case 1:
        LaunchScore<T, 1>(stream, p, query_scratch, head_weights, key_state, positions, requests, q0, nq,
                          score_scratch);
        break;
      case 2:
        LaunchScore<T, 2>(stream, p, query_scratch, head_weights, key_state, positions, requests, q0, nq,
                          score_scratch);
        break;
      case 4:
        LaunchScore<T, 4>(stream, p, query_scratch, head_weights, key_state, positions, requests, q0, nq,
                          score_scratch);
        break;
      case 8:
        LaunchScore<T, 8>(stream, p, query_scratch, head_weights, key_state, positions, requests, q0, nq,
                          score_scratch);
        break;
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "PackedDsaIndexer supports 1, 2, 4 or 8 heads.");
    }
    DsaSelectKernel<<<nq, kSelectThreads, 0, stream>>>(score_scratch, positions, q0, p.index_topk,
                                                       p.state_capacity, p.score_stride, selected_indices,
                                                       selected_counts);
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status LaunchFp8BlockRoundTrip(cudaStream_t stream, const T* input, T* output, int64_t num_blocks, int block_size) {
  if (num_blocks == 0) return Status::OK();
  constexpr int kThreads = 256;
  constexpr int kBlocksPerCta = kThreads / 32;
  const int64_t grid = (num_blocks + kBlocksPerCta - 1) / kBlocksPerCta;
  Fp8BlockRoundTripKernel<T><<<static_cast<unsigned>(grid), kThreads, 0, stream>>>(input, output, num_blocks,
                                                                                   block_size);
  return CUDA_CALL(cudaGetLastError());
}

// One block per (request, capture slot): the slot's key exactly as appended to key_state, or zeros.
template <typename T>
__global__ void DsaCaptureKeysKernel(const int32_t* cu, const int32_t* past, const int32_t* capture_count,
                                     const T* key_state, int64_t state_capacity, int head_size, int capacity,
                                     T* state_update) {
  const int b = blockIdx.x;
  const int slot = blockIdx.y;
  const int length = cu[b + 1] - cu[b];
  const int count = min(min(max(capture_count[b], 0), capacity), length);
  const int64_t pos = static_cast<int64_t>(past[b]) + slot;
  T* dst = state_update + (static_cast<int64_t>(b) * capacity + slot) * head_size;
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    dst[i] = (slot < count && pos >= 0 && pos < state_capacity)
                 ? key_state[(static_cast<int64_t>(b) * state_capacity + pos) * head_size + i]
                 : FromFloat<T>(0.0f);
  }
}

template <typename T>
Status LaunchDsaCaptureKeys(cudaStream_t stream, const PackedDsaIndexerParams& p,
                            const int32_t* cumulative_sequence_lengths, const int32_t* past_sequence_lengths,
                            const int32_t* capture_count, const T* key_state, int capacity, T* state_update) {
  if (p.batch_size == 0 || capacity == 0) return Status::OK();
  DsaCaptureKeysKernel<T><<<dim3(p.batch_size, capacity), 128, 0, stream>>>(
      cumulative_sequence_lengths, past_sequence_lengths, capture_count, key_state, p.state_capacity, p.head_size,
      capacity, state_update);
  return CUDA_CALL(cudaGetLastError());
}

#define INSTANTIATE_DSA(T)                                                                                    \
  template Status LaunchPackedDsaIndexer<T>(cudaStream_t, const PackedDsaIndexerParams&, const T*, const T*,  \
                                            const T*, const int32_t*, const int32_t*, T*, int32_t*, int32_t*, \
                                            int32_t*, T*, int32_t*, float*);                                  \
  template Status LaunchDsaCaptureKeys<T>(cudaStream_t, const PackedDsaIndexerParams&, const int32_t*,        \
                                          const int32_t*, const int32_t*, const T*, int, T*);
INSTANTIATE_DSA(half)
INSTANTIATE_DSA(__nv_bfloat16)
#undef INSTANTIATE_DSA

template Status LaunchFp8BlockRoundTrip<float>(cudaStream_t, const float*, float*, int64_t, int);
template Status LaunchFp8BlockRoundTrip<half>(cudaStream_t, const half*, half*, int64_t, int);
template Status LaunchFp8BlockRoundTrip<__nv_bfloat16>(cudaStream_t, const __nv_bfloat16*, __nv_bfloat16*, int64_t,
                                                       int);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
