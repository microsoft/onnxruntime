// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/sparse/packed_dsa_indexer_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cub/cub.cuh>
#include <type_traits>

#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"
#include "core/platform/env_var_utils.h"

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

// Tensor-core scoring for multi-query (prefill) calls, the same scores as DsaScoreKernel up to float32 summation order.
// The query heads form the M dimension (row r of a warp's m16 tile is head r % H of its query r / H), the keys N and
// head_size = 128 the reduction. A CTA of kTcWarps warps owns kTcWarps * 16 / H queries and kTcKeysPerCta keys, which
// it walks in tiles of kTcKeyTile keys staged in shared memory (cp.async, double buffered). Each n8 tile of keys runs 8
// m16n8k16 MMAs per warp; the epilogue applies relu * head weight and sums the H heads of a query with lane shuffles.
constexpr int kTcWarps = 4;
constexpr int kTcKeyTile = 64;
constexpr int kTcRowPad = 136;  // bf16/fp16 elements per staged key row: 272 B keep the B-fragment loads conflict free
constexpr int kTcKeysPerCta = 4 * kTcKeyTile;

__device__ __forceinline__ void DsaCpAsync16(void* smem, const void* gmem, bool pred) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(bytes));
}

template <typename T>
__device__ __forceinline__ void DsaMma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
#endif
}

template <typename T, int H>
__global__ void __launch_bounds__(kTcWarps * 32)
    DsaScoreTcKernel(const T* query, const T* head_weights, const T* key_state, const int32_t* positions,
                     const int32_t* requests, int q0, int nq, int topk, int64_t capacity, int stride, float scale,
                     float* scores) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kQueriesPerWarp = 16 / H;
  constexpr int kQueriesPerCta = kTcWarps * kQueriesPerWarp;
  __shared__ __align__(16) T k_smem[2][kTcKeyTile * kTcRowPad];
  __shared__ int s_req[kQueriesPerCta];
  __shared__ int s_vis[kQueriesPerCta];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tq = lane & 3;
  const int cta_q0 = blockIdx.x * kQueriesPerCta;  // first query of the CTA within this pass
  if (tid < kQueriesPerCta) {
    const int qi = cta_q0 + tid;
    int vis = 0, req = -1;
    if (qi < nq) {
      const int t = q0 + qi;
      vis = static_cast<int>(max(min(static_cast<int64_t>(positions[t]) + 1, capacity), int64_t{0}));
      req = requests[t];
      if (vis <= topk) vis = 0;  // DsaSelectKernel takes every visible position without scores
    }
    s_vis[tid] = vis;
    s_req[tid] = req;
  }
  __syncthreads();
  int max_vis = 0;
#pragma unroll 1
  for (int i = 0; i < kQueriesPerCta; ++i) max_vis = max(max_vis, s_vis[i]);
  const int key_begin = blockIdx.y * kTcKeysPerCta;
  if (key_begin >= max_vis) return;
  const int key_end = min(max_vis, key_begin + kTcKeysPerCta);

  // A fragments (16 rows x 128) and head weights of this warp's query heads; rows past nq are zero.
  uint32_t a[8][4];
  float w_lo = 0.0f, w_hi = 0.0f;
  const int warp_q0 = cta_q0 + warp * kQueriesPerWarp;
  {
    const int r_lo = g, r_hi = g + 8;
    const int ql = warp_q0 + r_lo / H, qh = warp_q0 + r_hi / H;
    const bool vl = ql < nq, vh = qh < nq;
    const uint32_t* q_lo = reinterpret_cast<const uint32_t*>(
        query + (vl ? (static_cast<int64_t>(q0 + ql) * H + r_lo % H) * 128 : 0));
    const uint32_t* q_hi = reinterpret_cast<const uint32_t*>(
        query + (vh ? (static_cast<int64_t>(q0 + qh) * H + r_hi % H) * 128 : 0));
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int c = ks * 8 + tq;  // 32-bit word of dims 2c and 2c + 1
      a[ks][0] = vl ? q_lo[c] : 0u;
      a[ks][1] = vh ? q_hi[c] : 0u;
      a[ks][2] = vl ? q_lo[c + 4] : 0u;
      a[ks][3] = vh ? q_hi[c + 4] : 0u;
    }
    if (vl) w_lo = ToFloat(head_weights[static_cast<int64_t>(q0 + ql) * H + r_lo % H]);
    if (vh) w_hi = ToFloat(head_weights[static_cast<int64_t>(q0 + qh) * H + r_hi % H]);
  }
  const int lq_lo = warp * kQueriesPerWarp + g / H;
  const int lq_hi = warp * kQueriesPerWarp + (g + 8) / H;

  // A CTA's queries can belong to several requests of a packed batch; score one request's keys at a time.
  uint64_t done_mask = 0;
#pragma unroll 1
  while (true) {
    int req = -1;
#pragma unroll 1
    for (int i = 0; i < kQueriesPerCta; ++i) {
      if (!((done_mask >> i) & 1u) && s_vis[i] > 0) {
        req = s_req[i];
        break;
      }
    }
    if (req < 0) break;
    uint64_t this_mask = 0;
#pragma unroll 1
    for (int i = 0; i < kQueriesPerCta; ++i) {
      if (s_vis[i] > 0 && s_req[i] == req) this_mask |= uint64_t{1} << i;
    }
    done_mask |= this_mask;
    const bool write_lo = (this_mask >> lq_lo) & 1u;
    const bool write_hi = (this_mask >> lq_hi) & 1u;
    const int vis_lo = s_vis[lq_lo], vis_hi = s_vis[lq_hi];
    const T* kbase = key_state + static_cast<int64_t>(req) * capacity * 128;
    const int num_tiles = (key_end - key_begin + kTcKeyTile - 1) / kTcKeyTile;
    auto load_tile = [&](int tile, int buf) {
      const int k0 = key_begin + tile * kTcKeyTile;
      // 64 keys of 16 chunks of 16 B over the CTA's threads.
#pragma unroll
      for (int i = 0; i < kTcKeyTile * 16 / (kTcWarps * 32); ++i) {
        const int chunk = tid + i * kTcWarps * 32;
        const int key = chunk >> 4, part = chunk & 15;
        const int j = k0 + key;
        const bool ok = j < capacity;
        DsaCpAsync16(&k_smem[buf][key * kTcRowPad + part * 8], kbase + static_cast<int64_t>(ok ? j : 0) * 128 + part * 8,
                     ok);
      }
      asm volatile("cp.async.commit_group;\n" ::);
    };
    load_tile(0, 0);
#pragma unroll 1
    for (int tile = 0; tile < num_tiles; ++tile) {
      const int buf = tile & 1;
      if (tile + 1 < num_tiles) {
        load_tile(tile + 1, buf ^ 1);
        asm volatile("cp.async.wait_group 1;\n" ::);
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::);
      }
      __syncthreads();
      const int k0 = key_begin + tile * kTcKeyTile;
#pragma unroll
      for (int nt = 0; nt < kTcKeyTile / 8; ++nt) {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t* brow = reinterpret_cast<const uint32_t*>(&k_smem[buf][(nt * 8 + g) * kTcRowPad]);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) DsaMma16816<T>(c, a[ks], brow[ks * 8 + tq], brow[ks * 8 + tq + 4]);
        float v0 = fmaxf(c[0], 0.0f) * w_lo, v1 = fmaxf(c[1], 0.0f) * w_lo;
        float v2 = fmaxf(c[2], 0.0f) * w_hi, v3 = fmaxf(c[3], 0.0f) * w_hi;
        // The H heads of a query are the rows (lanes) that differ in the low log2(H) bits of g.
#pragma unroll
        for (int off = 4; off < 4 * H; off <<= 1) {
          v0 += __shfl_xor_sync(0xffffffffu, v0, off);
          v1 += __shfl_xor_sync(0xffffffffu, v1, off);
          v2 += __shfl_xor_sync(0xffffffffu, v2, off);
          v3 += __shfl_xor_sync(0xffffffffu, v3, off);
        }
        if (g % H == 0) {
          const int j = k0 + nt * 8 + 2 * tq;
          // float2 stores need 8-byte alignment: j is even, so the row stride must be even too.
          const bool vec_stores = (stride & 1) == 0;
          if (write_lo && j < vis_lo) {
            float* dst = scores + static_cast<int64_t>(cta_q0 + lq_lo) * stride + j;
            if (j + 1 < vis_lo && vec_stores) {
              *reinterpret_cast<float2*>(dst) = make_float2(v0 * scale, v1 * scale);
            } else {
              dst[0] = v0 * scale;
              if (j + 1 < vis_lo) dst[1] = v1 * scale;
            }
          }
          if (write_hi && j < vis_hi) {
            float* dst = scores + static_cast<int64_t>(cta_q0 + lq_hi) * stride + j;
            if (j + 1 < vis_hi && vec_stores) {
              *reinterpret_cast<float2*>(dst) = make_float2(v2 * scale, v3 * scale);
            } else {
              dst[0] = v2 * scale;
              if (j + 1 < vis_hi) dst[1] = v3 * scale;
            }
          }
        }
      }
      __syncthreads();
    }
  }
#endif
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
  // Passes of at least 16 queries (prefill, wide verify windows) score on the tensor cores; decode keeps one thread per
  // key, which is bound by reading the keys either way. ORT_DSA_INDEXER_TC=0 keeps every pass on the scalar kernel.
  static const bool use_tc = ParseEnvironmentVariableWithDefault<int>("ORT_DSA_INDEXER_TC", 1) != 0;
  if (use_tc && p.sm_major >= 8 && nq >= 16) {
    constexpr int kQueriesPerCta = kTcWarps * 16 / kHeads;
    const dim3 grid((nq + kQueriesPerCta - 1) / kQueriesPerCta, (p.score_stride + kTcKeysPerCta - 1) / kTcKeysPerCta);
    DsaScoreTcKernel<T, kHeads><<<grid, kTcWarps * 32, 0, stream>>>(
        query, head_weights, key_state, positions, requests, q0, nq, p.index_topk, p.state_capacity, p.score_stride,
        p.scale, scores);
    return;
  }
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
