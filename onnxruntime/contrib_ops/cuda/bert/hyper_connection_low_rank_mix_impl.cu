// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Fused low-rank hyper-connection block (see the HyperConnectionLowRankMix schema in bert_defs.cc).
//
// Fused path (rows <= kHyperConnectionLowRankMixMaxFusedRows, 16-bit T, 16-byte aligned shapes): two kernels.
//   HcDownKernel  grid (column tiles + 1, splits, row groups)
//                 [post-mix of the previous block] + branchwise RMS norm + down GEMV + inject GEMV.
//                 The K = C * H reduction is split in slices that each stay inside one branch; every CTA
//                 writes fp32 partial sums for its slice. No atomics, no clusters, no grid barrier.
//   HcUpPreKernel grid (ceil(H / 16), 1, row groups)
//                 reduces the partials in a fixed order, then ScaledSiLU, up GEMV, sigmoid, pre-mix and the
//                 inject gate.
// When the weight inputs (norm_scale, down_weight, up_weight, inject_weight) are constant initializers, both
// kernels are launched with programmatic dependent launch on sm_90+ (plain launches otherwise). Each one
// triggers its dependents immediately and prefetches its constant weights into shared memory before
// griddepcontrol.wait; everything that consumes another kernel's output comes after the wait, so correctness
// never depends on the trigger position.
// Every intermediate is rounded to T at the points where the unfused ONNX subgraph rounds; the GEMVs
// accumulate in fp32 in a fixed (deterministic) order. The opt-in hc8 weights (ep.cuda.hyper_connection_hc8: INT8 with
// an FP16 scale per 32 rows, see HyperConnectionLowRankMix::PrePack) replace the 16-bit down/up weights on every path.
//
// Unfused path (any shape, any T): norm kernel + cuBLAS GEMMs (fp32 accumulation) + elementwise kernels.

#include "contrib_ops/cuda/bert/hyper_connection_low_rank_mix_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <type_traits>

#include "core/providers/cuda/cu_inc/cub.cuh"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

// Include env_var_utils.h after cuda_common.h: the latter transitively pulls in provider_api.h,
// which defines SHARED_PROVIDER and suppresses env_var_utils.h's own logging.h include.
#include "core/platform/env_var_utils.h"

namespace onnxruntime::contrib::cuda {
namespace {

constexpr int kThreads = 256;
constexpr int kColTile = 16;          // down columns per CTA of the down kernel (two 16-byte weight vectors)
constexpr int kUpTile = 16;           // features per CTA of the up kernel
constexpr int kMaxSliceRows = 1280;   // K rows handled by one CTA of the down kernel
constexpr int kWeightSlots = 10;      // 16-byte weight vectors per thread in the down pass
constexpr int kAsyncWeightSlots = 9;  // slots staged in shared memory so 5 CTAs/SM fit in 228 KB on sm_90+
constexpr int kMaxVecIters = 2;       // 16-byte vectors per thread in the norm pass
constexpr int kMaxFusedHidden = kMaxVecIters * kThreads * 8;
constexpr int kMaxFusedRank = 512;
constexpr int kMaxFusedBranches = 8;

// expf(-|v|) is the argument both branches of the textbook form pass to expf (-v for v >= 0, v for v < 0), so one expf and
// one division give the bit-identical result (verified over all 2^32 fp32 bit patterns) without the divergent two-way
// branch, which executed both paths in nearly every warp of the prefill pre-mix.
__device__ __forceinline__ float SigmoidF32(float v) {
  const float e = expf(-fabsf(v));
  return (v >= 0.0f ? 1.0f : e) / (1.0f + e);
}

template <typename T>
__device__ __forceinline__ float Rnd(float v) {
  return to_float<T>(from_float<T>(v));
}

template <typename T>
__device__ __forceinline__ float BitsToFloat(uint16_t bits) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
  } else {
    return __half2float(__ushort_as_half(bits));
  }
}

template <typename T>
__device__ __forceinline__ uint16_t FloatToBits(float v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
  } else {
    return __half_as_ushort(__float2half(v));
  }
}

template <typename T>
__device__ __forceinline__ void Unpack2(uint32_t u, float& a, float& b) {
  a = BitsToFloat<T>(static_cast<uint16_t>(u & 0xffffu));
  b = BitsToFloat<T>(static_cast<uint16_t>(u >> 16));
}

template <typename T>
__device__ __forceinline__ uint32_t Pack2(float a, float b) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    // One paired conversion instead of two scalar ones; conversions have a low issue rate.
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
  } else {
    return static_cast<uint32_t>(FloatToBits<T>(a)) | (static_cast<uint32_t>(FloatToBits<T>(b)) << 16);
  }
}

// Rounds a and b to bf16 with one paired conversion and returns their packed bits.
__device__ __forceinline__ uint32_t RndPairBf16(float& a, float& b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  const uint32_t bits = *reinterpret_cast<const uint32_t*>(&h);
  a = __uint_as_float(bits << 16);
  b = __uint_as_float(bits & 0xffff0000u);
  return bits;
}

template <typename T>
__device__ __forceinline__ void Unpack8(const uint4& u, float (&f)[8]) {
  Unpack2<T>(u.x, f[0], f[1]);
  Unpack2<T>(u.y, f[2], f[3]);
  Unpack2<T>(u.z, f[4], f[5]);
  Unpack2<T>(u.w, f[6], f[7]);
}

template <typename T>
__device__ __forceinline__ uint4 Pack8(const float (&f)[8]) {
  uint4 u;
  u.x = Pack2<T>(f[0], f[1]);
  u.y = Pack2<T>(f[2], f[3]);
  u.z = Pack2<T>(f[4], f[5]);
  u.w = Pack2<T>(f[6], f[7]);
  return u;
}

__device__ __forceinline__ void GridWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Requests the 128-byte line at `address` for the L2 cache, without waiting for it.
__device__ __forceinline__ void PrefetchL2(const void* address) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
}

__device__ __forceinline__ void GridTrigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void CpAsync16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))),
               "l"(gmem)
               : "memory");
#else
  *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void CpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void CpWaitAll() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

// Asynchronous L2 prefetch of a contiguous range (bytes a multiple of 16, src 16-byte aligned); a no-op before sm_90.
__device__ __forceinline__ void BulkPrefetchL2(const void* src, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
#else
  (void)src;
  (void)bytes;
#endif
}

// Cluster helpers (sm_90+): a CTA receives distributed shared memory stores from its peers on a local mbarrier
// that expects their byte count, so it waits for exactly that data instead of on a cluster-wide barrier.
__device__ __forceinline__ uint32_t SmemAddrU32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void MbarInitExpectTx(uint64_t* bar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(SmemAddrU32(bar)) : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(SmemAddrU32(bar)), "r"(bytes)
               : "memory");
#else
  (void)bar;
  (void)bytes;
#endif
}

__device__ __forceinline__ void MbarWaitPhase0(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n\t"
      ".reg .pred P1;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n\t"
      "@P1 bra DONE;\n\t"
      "bra LAB_WAIT;\n\t"
      "DONE:\n\t"
      "}" ::"r"(SmemAddrU32(bar))
      : "memory");
#else
  (void)bar;
#endif
}

// Stores v into `local`'s counterpart in CTA `rank` of the cluster and counts 4 bytes on that CTA's `bar`.
__device__ __forceinline__ void StAsyncF32(float* local, float v, uint64_t* bar, uint32_t rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t dst;
  uint32_t dst_bar;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(SmemAddrU32(local)), "r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst_bar) : "r"(SmemAddrU32(bar)), "r"(rank));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(dst),
               "r"(__float_as_uint(v)), "r"(dst_bar)
               : "memory");
#else
  (void)local;
  (void)v;
  (void)bar;
  (void)rank;
#endif
}

__device__ __forceinline__ void ClusterBarrierRelaxed() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void HcMma16816Bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
#endif
}

__device__ __forceinline__ void UnpackHc8Scales8(const uint4& u, float (&sc)[8]) {
  const half2* h2 = reinterpret_cast<const half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f2 = __half22float2(h2[i]);
    sc[2 * i] = f2.x;
    sc[2 * i + 1] = f2.y;
  }
}

// Exact float of byte c (0..7) of eight packed signed bytes without I2F, a low-throughput conversion: the biased
// byte (q + 128) is placed in the mantissa of 2^23, and 2^23 + 128 is subtracted; both steps are exact.
__device__ __forceinline__ float S8ByteToF32(const uint2& q, int c) {
  const uint32_t w = (c < 4 ? q.x : q.y) ^ 0x80808080u;
  return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | static_cast<uint32_t>(c & 3))) - 8388736.0f;
}

__device__ __forceinline__ void BuildHc8MmaTileA(
    const uint2& q0, const uint2& q1, const uint2& q2, const uint2& q3,
    const float (&sc)[8], int mma_j, uint32_t (&a)[4]) {
  const int c0 = 2 * mma_j;
  const int c1 = c0 + 1;
  *reinterpret_cast<__nv_bfloat162*>(&a[0]) =
      __floats2bfloat162_rn(S8ByteToF32(q0, c0) * sc[c0], S8ByteToF32(q1, c0) * sc[c0]);
  *reinterpret_cast<__nv_bfloat162*>(&a[1]) =
      __floats2bfloat162_rn(S8ByteToF32(q0, c1) * sc[c1], S8ByteToF32(q1, c1) * sc[c1]);
  *reinterpret_cast<__nv_bfloat162*>(&a[2]) =
      __floats2bfloat162_rn(S8ByteToF32(q2, c0) * sc[c0], S8ByteToF32(q3, c0) * sc[c0]);
  *reinterpret_cast<__nv_bfloat162*>(&a[3]) =
      __floats2bfloat162_rn(S8ByteToF32(q2, c1) * sc[c1], S8ByteToF32(q3, c1) * sc[c1]);
}

struct DownParams {
  int64_t rows;
  int branches;
  int hidden;
  int rank;
  int pieces;          // slices per branch
  int slice;           // K rows per slice (multiple of 8)
  int splits;          // branches * pieces
  int partial_stride;  // rank + branches, rounded up to a multiple of 4
  float epsilon;
  // Up-kernel constants that the hc8 Tensor-Core down kernel applies when it finishes the reduction.
  float silu_alpha = 1.0f;
  float gate_div = 1.0f;
  float gate_mul = 1.0f;
  // The hc8 Tensor-Core down kernel may load the streams and the gate of the prologue before its wait.
  bool prologue_is_written = false;
};

struct UpParams {
  int64_t rows;
  int branches;
  int hidden;
  int rank;
  int splits;
  int partial_stride;
  float silu_alpha;
  float reduction_scale;
  float gate_div;
  float gate_mul;
};

__device__ __forceinline__ bool RowOk(int64_t row0, int r, int64_t total_rows) {
  return row0 + r < total_rows;
}

__device__ __forceinline__ int64_t RowIdx(int64_t row0, int r, int64_t total_rows) {
  return (row0 + r < total_rows) ? (row0 + r) : (total_rows - 1);
}

// CTA (j, s, z): K slice s (rows [k0, k0 + len) of the flattened stream, inside branch c) of the ROWS rows
// z * ROWS ... z * ROWS + ROWS - 1, which share every weight read.
// j < ceil(R / 16) owns down columns [16 j, 16 j + 16); the last j owns the C inject columns.
template <typename T, bool kPost, int ROWS>
__global__ void __launch_bounds__(kThreads, ROWS >= 8 ? 2 : (ROWS >= 4 ? 4 : 5))
    HcDownKernel(const T* __restrict__ streams, const T* __restrict__ prev_out, const T* __restrict__ prev_gate,
                 const T* __restrict__ norm_w, const T* __restrict__ w_down, const T* __restrict__ w_inject,
                 T* __restrict__ streams_out, float* __restrict__ partial, float* __restrict__ inv_rms_out,
                 DownParams p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 || __CUDA_ARCH__ < 900)
  // On 100-164 KB smem/SM GPUs (e.g. SM 12.0/12.1 with 100 KB/SM), 5 async weight slots keep
  // HcDownKernel shared memory at 30.8 KB (ROWS=4) / 23.1 KB (ROWS=1), fitting 3-4 CTAs/SM instead of 2.
  constexpr int kLocalAsyncWeightSlots = 5;
#else
  constexpr int kLocalAsyncWeightSlots = ROWS >= 4 ? 8 : kAsyncWeightSlots;
#endif
  const int j = blockIdx.x;
  const int s = blockIdx.y;
  const int64_t row0 = static_cast<int64_t>(blockIdx.z) * ROWS;
  const int tid = threadIdx.x;
  const int branches = p.branches;
  const int hidden = p.hidden;
  const int64_t K = static_cast<int64_t>(branches) * hidden;
  const int c = s / p.pieces;
  const int piece = s - c * p.pieces;
  const int h0 = piece * p.slice;
  const int len = min(p.slice, hidden - h0);
  const int col_tiles = (p.rank + kColTile - 1) / kColTile;
  const bool is_inject = (j == col_tiles);
  const int64_t k0 = static_cast<int64_t>(c) * hidden + h0;

  __shared__ __align__(16) uint4 wsm[kLocalAsyncWeightSlots * kThreads];
  __shared__ __align__(16) uint16_t xs[ROWS][kMaxSliceRows];
  __shared__ float sq_red[8][ROWS];

  const int cg = tid & 1;
  const int rp = tid >> 1;
  const int col = j * kColTile + cg * 8;
  // Let the up kernel start right away and prefetch its weights; its results are only read after GridWait().
  GridTrigger();

  // Weights do not depend on any previous kernel: start streaming them into shared memory first.
  if (!is_inject) {
    if (col < p.rank) {
      const T* base = w_down + k0 * p.rank + col;
#pragma unroll
      for (int i = 0; i < kLocalAsyncWeightSlots; ++i) {
        const int row = rp + 128 * i;
        if (row < len) CpAsync16(&wsm[i * kThreads + tid], base + static_cast<int64_t>(row) * p.rank);
      }
    }
  } else {
    const int chunks = len * branches / 8;
    for (int q = tid; q < chunks; q += kThreads) CpAsync16(&wsm[q], w_inject + k0 * branches + q * 8);
  }
  CpCommit();

  uint4 w_reg5 = make_uint4(0u, 0u, 0u, 0u);
  uint4 w_reg6 = make_uint4(0u, 0u, 0u, 0u);
  uint4 w_reg7 = make_uint4(0u, 0u, 0u, 0u);
  uint4 w_reg8 = make_uint4(0u, 0u, 0u, 0u);
  uint4 w_reg9 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (ROWS < 8) {
    if (!is_inject && col < p.rank) {
      const T* base = w_down + k0 * p.rank + col;
      if constexpr (kLocalAsyncWeightSlots <= 5) {
        const int row5 = rp + 128 * 5;
        if (row5 < len) w_reg5 = __ldcg(reinterpret_cast<const uint4*>(base + static_cast<int64_t>(row5) * p.rank));
        const int row6 = rp + 128 * 6;
        if (row6 < len) w_reg6 = __ldcg(reinterpret_cast<const uint4*>(base + static_cast<int64_t>(row6) * p.rank));
        const int row7 = rp + 128 * 7;
        if (row7 < len) w_reg7 = __ldcg(reinterpret_cast<const uint4*>(base + static_cast<int64_t>(row7) * p.rank));
      }
      const int row8 = rp + 128 * 8;
      if (row8 < len) w_reg8 = __ldcg(reinterpret_cast<const uint4*>(base + static_cast<int64_t>(row8) * p.rank));
      const int row9 = rp + 128 * 9;
      if (row9 < len) w_reg9 = __ldcg(reinterpret_cast<const uint4*>(base + static_cast<int64_t>(row9) * p.rank));
    }
  }

  // Norm weights for the 8 consecutive features of the slice this thread normalizes below.
  const bool norm_active = tid * 8 < len;
  uint4 wv = make_uint4(0u, 0u, 0u, 0u);
  if (norm_active) wv = *reinterpret_cast<const uint4*>(norm_w + k0 + tid * 8);

  // Everything below consumes results of the previous kernel.
  GridWait();

  const int nvec = hidden / 8;
  float sum_sq[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int64_t r_idx = RowIdx(row0, r, p.rows);
    const bool r_ok = RowOk(row0, r, p.rows);
    uint4 sv[kMaxVecIters];
    uint4 bv[kMaxVecIters];
    float gate_c = 0.0f;
    const uint4* sp = reinterpret_cast<const uint4*>(streams + r_idx * K + static_cast<int64_t>(c) * hidden);
#pragma unroll
    for (int i = 0; i < kMaxVecIters; ++i) {
      const int qi = tid + kThreads * i;
      sv[i] = qi < nvec ? __ldcg(sp + qi) : make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (kPost) {
      gate_c = BitsToFloat<T>(__ldcg(reinterpret_cast<const uint16_t*>(prev_gate + r_idx * branches + c)));
      const uint4* bp = reinterpret_cast<const uint4*>(prev_out + r_idx * hidden);
#pragma unroll
      for (int i = 0; i < kMaxVecIters; ++i) {
        const int qi = tid + kThreads * i;
        bv[i] = qi < nvec ? __ldcg(bp + qi) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    sum_sq[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxVecIters; ++i) {
      const int qi = tid + kThreads * i;
      if (qi < nvec) {
        const int h = qi * 8;
        float v[8];
        Unpack8<T>(sv[i], v);
        if constexpr (kPost) {
          float b[8];
          Unpack8<T>(bv[i], b);
#pragma unroll
          for (int m = 0; m < 8; ++m) v[m] = Rnd<T>(fmaf(gate_c, b[m], v[m]));
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) sum_sq[r] += v[m] * v[m];
        if (h >= h0 && h < h0 + len) {
          const uint4 packed = Pack8<T>(v);
          *reinterpret_cast<uint4*>(&xs[r][h - h0]) = packed;
          if constexpr (kPost) {
            if (j == 0 && r_ok) {
              *reinterpret_cast<uint4*>(streams_out + r_idx * K + static_cast<int64_t>(c) * hidden + h) =
                  packed;
            }
          }
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq[r] += __shfl_xor_sync(0xffffffffu, sum_sq[r], off);
    if ((tid & 31) == 0) sq_red[tid >> 5][r] = sum_sq[r];
  }
  __syncthreads();
  float inv_rms[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += sq_red[w][r];
    inv_rms[r] = rsqrtf(total / static_cast<float>(hidden) + p.epsilon);
    if (j == 0 && piece == 0 && tid == 0 && RowOk(row0, r, p.rows)) {
      inv_rms_out[RowIdx(row0, r, p.rows) * branches + c] = inv_rms[r];
    }
    if (norm_active) {
      float x[8], w[8];
      Unpack8<T>(*reinterpret_cast<const uint4*>(&xs[r][tid * 8]), x);
      Unpack8<T>(wv, w);
#pragma unroll
      for (int m = 0; m < 8; ++m) x[m] = x[m] * inv_rms[r] * w[m];
      *reinterpret_cast<uint4*>(&xs[r][tid * 8]) = Pack8<T>(x);
    }
  }
  CpWaitAll();
  __syncthreads();

  if (!is_inject) {
    float acc[ROWS][8];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < 8; ++m) acc[r][m] = 0.0f;
    }
    if (col < p.rank) {
      const T* base = w_down + k0 * p.rank + col;
#pragma unroll
      for (int i = 0; i < kWeightSlots; ++i) {
        const int row = rp + 128 * i;
        if (row < len) {
          float wf[8];
          uint4 w_vec;
          if (i < kLocalAsyncWeightSlots) {
            w_vec = wsm[i * kThreads + tid];
          } else if constexpr (ROWS >= 8) {
            w_vec = __ldcg(reinterpret_cast<const uint4*>(base + static_cast<int64_t>(row) * p.rank));
          } else {
            w_vec = (i == 5 ? w_reg5 : (i == 6 ? w_reg6 : (i == 7 ? w_reg7 : (i == 8 ? w_reg8 : w_reg9))));
          }
          Unpack8<T>(w_vec, wf);
#pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            const float xv = BitsToFloat<T>(xs[r][row]);
#pragma unroll
            for (int m = 0; m < 8; ++m) acc[r][m] = fmaf(xv, wf[m], acc[r][m]);
          }
        }
      }
    }
    // Lanes of a warp share cg = lane & 1 and differ in rp: reduce over lane bits 1..4.
    __syncthreads();
    float (*red)[ROWS][kColTile] = reinterpret_cast<float (*)[ROWS][kColTile]>(wsm);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < 8; ++m) {
#pragma unroll
        for (int off = 2; off < 32; off <<= 1) acc[r][m] += __shfl_xor_sync(0xffffffffu, acc[r][m], off);
      }
      if ((tid & 31) < 2) {
#pragma unroll
        for (int m = 0; m < 8; ++m) red[tid >> 5][r][cg * 8 + m] = acc[r][m];
      }
    }
    __syncthreads();
    if (tid < kColTile * ROWS) {
      const int r = tid / kColTile;
      const int t = tid % kColTile;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[q][r][t];
      const int out_col = j * kColTile + t;
      if (out_col < p.rank && RowOk(row0, r, p.rows)) {
        partial[(RowIdx(row0, r, p.rows) * p.splits + s) * p.partial_stride + out_col] = v;
      }
    }
  } else {
    const T* wi = reinterpret_cast<const T*>(wsm);
    float a[ROWS][kMaxFusedBranches];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < kMaxFusedBranches; ++m) a[r][m] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int k = tid + kThreads * i;
      if (k < len) {
        float wf[kMaxFusedBranches];
#pragma unroll
        for (int m = 0; m < kMaxFusedBranches; ++m) wf[m] = m < branches ? to_float<T>(wi[k * branches + m]) : 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          const float xv = BitsToFloat<T>(xs[r][k]);
#pragma unroll
          for (int m = 0; m < kMaxFusedBranches; ++m) a[r][m] = fmaf(xv, wf[m], a[r][m]);
        }
      }
    }
    __syncthreads();
    float (*red)[ROWS][kColTile] = reinterpret_cast<float (*)[ROWS][kColTile]>(wsm);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < kMaxFusedBranches; ++m) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a[r][m] += __shfl_xor_sync(0xffffffffu, a[r][m], off);
        if ((tid & 31) == 0) red[tid >> 5][r][m] = a[r][m];
      }
    }
    __syncthreads();
    if (tid < branches * ROWS) {
      const int r = tid / branches;
      const int t = tid % branches;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[q][r][t];
      if (RowOk(row0, r, p.rows)) {
        partial[(RowIdx(row0, r, p.rows) * p.splits + s) * p.partial_stride + p.rank + t] = v;
      }
    }
  }
}

// CTA (hb, 0, z) owns features [16 hb, 16 hb + 16) of every branch for ROWS rows.
template <typename T, int ROWS, int BRANCHES = 0, int RANK = 0>
__global__ void __launch_bounds__(kThreads, ROWS >= 8 ? 2 : ((BRANCHES == 4 && RANK == 320 && ROWS >= 4) ? 3 : 5))
    HcUpPreKernel(const T* __restrict__ streams, const T* __restrict__ norm_w, const T* __restrict__ w_up,
                  const float* __restrict__ partial, const float* __restrict__ inv_rms_in,
                  T* __restrict__ pre_out, T* __restrict__ gate_out, UpParams p) {
  static_assert(ROWS <= 8 && (ROWS <= 4 || (BRANCHES == 4 && RANK == 320)),
                "ROWS > 4 requires the specialized BRANCHES=4, RANK=320 epilogue");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 || __CUDA_ARCH__ < 900)
  // On 100 KB smem/SM GPUs (SM 12.0/12.1), 5 weight slots keep HcUpPreKernel shared memory at
  // 23.6 KB, fitting 4 CTAs/SM instead of 2.
  constexpr int kLocalWeightSlots = 5;
#else
  constexpr int kLocalWeightSlots = kWeightSlots;
#endif
  const int hb = blockIdx.x;
  const int64_t row0 = static_cast<int64_t>(blockIdx.z) * ROWS;
  const int tid = threadIdx.x;
  const int branches = BRANCHES == 0 ? p.branches : BRANCHES;
  const int rank = RANK == 0 ? p.rank : RANK;
  constexpr int kBranchStorage = BRANCHES == 0 ? kMaxFusedBranches : BRANCHES;
  const int hidden = p.hidden;
  const int64_t K = static_cast<int64_t>(branches) * hidden;
  const int h0 = hb * kUpTile;
  const int groups = 2 * branches;       // (branch, 8-feature half) pairs; divides 32
  const int phases = kThreads / groups;  // row phases
  const int g = tid % groups;
  const int c = g >> 1;
  const int half_id = g & 1;
  const int rp = tid / groups;
  const int col = h0 + half_id * 8;
  const bool valid = col < hidden;
  const int chunk_rows = phases * kLocalWeightSlots;

  __shared__ __align__(16) uint4 wsm[kLocalWeightSlots * kThreads];
  __shared__ __align__(16) float sf[ROWS][RANK == 0 ? kMaxFusedRank : RANK];
  __shared__ float sg[(BRANCHES == 4 && RANK == 320) ? 1 : ROWS]
                     [(BRANCHES == 4 && RANK == 320) ? 1 : kBranchStorage * kUpTile];

  // Prefetch the first chunk of up weights before waiting for the down kernel.
  const T* wbase = w_up + static_cast<int64_t>(c) * hidden + col;
  if (valid) {
#pragma unroll
    for (int i = 0; i < kLocalWeightSlots; ++i) {
      const int row = rp + phases * i;
      if (row < rank) CpAsync16(&wsm[i * kThreads + tid], wbase + static_cast<int64_t>(row) * K);
    }
  }
  CpCommit();

  constexpr bool kFastEp4x320 = (BRANCHES == 4 && RANK == 320);
  constexpr int kEpIters = (kFastEp4x320 && ROWS > 4) ? 2 : 1;
  float nw_pre[kFastEp4x320 ? 1 : kBranchStorage];
#pragma unroll
  for (int b = 0; b < (kFastEp4x320 ? 1 : kBranchStorage); ++b) nw_pre[b] = 0.0f;
  const int r_ep = kFastEp4x320 ? (tid >> 6) : (tid / kUpTile);
  const int hl_ep = kFastEp4x320 ? ((tid >> 2) & 15) : (tid % kUpTile);
  const int b_ep = tid & 3;
  const bool ep_col_valid = (h0 + hl_ep) < hidden;
  const bool ep_valid = (tid < (kFastEp4x320 ? (min(ROWS, 4) * 64) : (ROWS * kUpTile))) &&
                        ep_col_valid && RowOk(row0, r_ep, p.rows);
  if constexpr (kFastEp4x320) {
    if (ep_col_valid) {
      nw_pre[0] = to_float<T>(__ldg(norm_w + static_cast<int64_t>(b_ep) * hidden + h0 + hl_ep));
    }
  } else if (ep_valid) {
#pragma unroll
    for (int b = 0; b < kBranchStorage; ++b) {
      if (b < branches) nw_pre[b] = to_float<T>(__ldg(norm_w + static_cast<int64_t>(b) * hidden + h0 + hl_ep));
    }
  }

  // The next block's down kernel may start (and prefetch its weights) while this kernel waits.
  GridTrigger();
  GridWait();

  float xv_pre[kFastEp4x320 ? kEpIters : kBranchStorage];
  float inv_pre[kFastEp4x320 ? kEpIters : kBranchStorage];
#pragma unroll
  for (int b = 0; b < (kFastEp4x320 ? kEpIters : kBranchStorage); ++b) {
    xv_pre[b] = 0.0f;
    inv_pre[b] = 0.0f;
  }
  if constexpr (kFastEp4x320) {
#pragma unroll
    for (int ep_it = 0; ep_it < kEpIters; ++ep_it) {
      const int r_cur = r_ep + ep_it * 4;
      if (r_cur < ROWS && ep_col_valid && RowOk(row0, r_cur, p.rows)) {
        const int64_t r_idx_ep = RowIdx(row0, r_cur, p.rows);
        xv_pre[ep_it] = BitsToFloat<T>(__ldcg(reinterpret_cast<const uint16_t*>(
            streams + r_idx_ep * K + static_cast<int64_t>(b_ep) * hidden + h0 + hl_ep)));
        inv_pre[ep_it] = __ldcg(inv_rms_in + r_idx_ep * 4 + b_ep);
      }
    }
  } else if (ep_valid) {
    const int64_t r_idx_ep = RowIdx(row0, r_ep, p.rows);
#pragma unroll
    for (int b = 0; b < kBranchStorage; ++b) {
      if (b < branches) {
        xv_pre[b] = BitsToFloat<T>(__ldcg(reinterpret_cast<const uint16_t*>(
            streams + r_idx_ep * K + static_cast<int64_t>(b) * hidden + h0 + hl_ep)));
        inv_pre[b] = __ldcg(inv_rms_in + r_idx_ep * branches + b);
      }
    }
  }

  // Fixed-order reduction of the K-split partial sums, then ScaledSiLU; four columns per thread.
  const int nq = rank / 4;
  for (int idx = tid; idx < ROWS * nq; idx += kThreads) {
    const int r = idx / nq;
    const int cq = (idx % nq) * 4;
    const int64_t r_idx = RowIdx(row0, r, p.rows);
    float4 va = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* p_base = partial + r_idx * p.splits * p.partial_stride + cq;
    if (p.splits == 8) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float4 q = __ldcg(reinterpret_cast<const float4*>(p_base + u * p.partial_stride));
        va.x += q.x;
        va.y += q.y;
        va.z += q.z;
        va.w += q.w;
      }
    } else {
      for (int sp0 = 0; sp0 < p.splits; sp0 += 8) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (sp0 + u < p.splits) {
            const float4 q = __ldcg(reinterpret_cast<const float4*>(p_base + (sp0 + u) * p.partial_stride));
            va.x += q.x;
            va.y += q.y;
            va.z += q.z;
            va.w += q.w;
          }
        }
      }
    }
    const float v[4] = {va.x, va.y, va.z, va.w};
    float out[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float z = Rnd<T>(Rnd<T>(v[m]) * p.silu_alpha);
      out[m] = Rnd<T>(z * Rnd<T>(SigmoidF32(z)));
    }
    *reinterpret_cast<float4*>(&sf[r][cq]) = make_float4(out[0], out[1], out[2], out[3]);
  }
  const int rem_sf = (ROWS * nq) % kThreads;
  const int gt_base = (rem_sf > 0 && (kThreads - rem_sf) >= branches * ROWS) ? rem_sf : 0;
  const int gt = tid - gt_base;
  if (hb == 0 && gt >= 0 && gt < branches * ROWS) {
    const int r = gt / branches;
    const int t = gt % branches;
    const int64_t r_idx = RowIdx(row0, r, p.rows);
    float v = 0.0f;
    const float* p_base = partial + r_idx * p.splits * p.partial_stride + rank + t;
    if (p.splits == 8) {
#pragma unroll
      for (int sp = 0; sp < 8; ++sp) {
        v += __ldcg(p_base + sp * p.partial_stride);
      }
    } else {
      for (int sp = 0; sp < p.splits; ++sp) {
        v += __ldcg(p_base + sp * p.partial_stride);
      }
    }
    const float inject = Rnd<T>(v);
    const float u = Rnd<T>(SigmoidF32(Rnd<T>(inject / p.gate_div)));
    if (RowOk(row0, r, p.rows)) gate_out[r_idx * branches + t] = from_float<T>(u * p.gate_mul);
  }
  __syncthreads();

  float acc[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[r][m] = 0.0f;
  }
  for (int chunk0 = 0; chunk0 < rank; chunk0 += chunk_rows) {
    if (chunk0 > 0 && valid) {
#pragma unroll
      for (int i = 0; i < kLocalWeightSlots; ++i) {
        const int row = chunk0 + rp + phases * i;
        if (row < rank) CpAsync16(&wsm[i * kThreads + tid], wbase + static_cast<int64_t>(row) * K);
      }
      CpCommit();
    }
    CpWaitAll();
    if (valid) {
#pragma unroll
      for (int i = 0; i < kLocalWeightSlots; ++i) {
        const int row = chunk0 + rp + phases * i;
        if (row < rank) {
          float wf[8];
          Unpack8<T>(wsm[i * kThreads + tid], wf);
#pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            const float sv = sf[r][row];
#pragma unroll
            for (int m = 0; m < 8; ++m) acc[r][m] = fmaf(sv, wf[m], acc[r][m]);
          }
        }
      }
    }
  }
  // Lanes of a warp share g = lane % groups and differ in rp.
  for (int off = groups; off < 32; off <<= 1) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < 8; ++m) acc[r][m] += __shfl_xor_sync(0xffffffffu, acc[r][m], off);
    }
  }
  __syncthreads();                             // every thread is done with its weights: reuse that shared memory for the cross-warp sums
  float* red = reinterpret_cast<float*>(wsm);  // [8 warps][ROWS][groups * 8]
  if ((tid & 31) < groups) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < 8; ++m) red[((tid >> 5) * ROWS + r) * (groups * 8) + g * 8 + m] = acc[r][m];
    }
  }
  __syncthreads();
  // With ROWS <= 4, ROWS * groups * 8 = 16 * ROWS * branches <= kThreads (branches <= 4 for ROWS=4, <= 8 for ROWS<=2).
  const int g8 = groups * 8;
  if constexpr (kFastEp4x320) {
#pragma unroll
    for (int ep_it = 0; ep_it < kEpIters; ++ep_it) {
      const int r_cur = r_ep + ep_it * 4;
      if (r_cur < ROWS) {
        const int idx = (b_ep * 2 + (hl_ep >> 3)) * 8 + (hl_ep & 7);
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) v += red[(q * ROWS + r_cur) * g8 + idx];
        const float my_s = Rnd<T>(SigmoidF32(Rnd<T>(v)));
        const float my_n = Rnd<T>(xv_pre[ep_it] * inv_pre[ep_it] * nw_pre[0]);
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float nb = __shfl_sync(0xffffffffu, my_n, b, 4);
          const float sb = __shfl_sync(0xffffffffu, my_s, b, 4);
          sum = fmaf(nb, sb, sum);
        }
        if (b_ep == 0 && ep_col_valid && RowOk(row0, r_cur, p.rows)) {
          const int64_t r_idx = RowIdx(row0, r_cur, p.rows);
          pre_out[r_idx * hidden + h0 + hl_ep] = from_float<T>(sum * p.reduction_scale);
        }
      }
    }
  } else {
    if (tid < ROWS * g8) {
      const int r = tid / g8;
      const int idx = tid % g8;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[(q * ROWS + r) * g8 + idx];
      const int gg = idx >> 3;
      const int local = (gg & 1) * 8 + (idx & 7);
      sg[r][(gg >> 1) * kUpTile + local] = Rnd<T>(SigmoidF32(Rnd<T>(v)));
    }
    __syncthreads();
    if (ep_valid) {
      const int64_t r_idx = RowIdx(row0, r_ep, p.rows);
      float sum = 0.0f;
#pragma unroll
      for (int b = 0; b < kBranchStorage; ++b) {
        if (b < branches) {
          const float n = Rnd<T>(xv_pre[b] * inv_pre[b] * nw_pre[b]);
          sum = fmaf(n, sg[r_ep][b * kUpTile + hl_ep], sum);
        }
      }
      pre_out[r_idx * hidden + h0 + hl_ep] = from_float<T>(sum * p.reduction_scale);
    }
  }
}

// ----------------------------------------------------------------------------- hc8 (8-bit) kernels

template <typename T>
__global__ void QuantizeHc8AlongRowsKernel(const T* __restrict__ src, int64_t rows, int64_t cols,
                                           int8_t* __restrict__ dst_q8, half* __restrict__ dst_scale) {
  const int64_t num_groups = (rows >> 5) * cols;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_groups) return;
  const int64_t g_r = idx / cols;
  const int64_t col = idx - g_r * cols;
  const int64_t r0 = g_r << 5;

  float vals[32];
  float amax = 0.0f;
#pragma unroll
  for (int m = 0; m < 32; ++m) {
    const float v = to_float<T>(src[(r0 + m) * cols + col]);
    vals[m] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const half h_s = __float2half(amax / 127.0f);
  dst_scale[idx] = h_s;
  const float s = __half2float(h_s);
  const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
#pragma unroll
  for (int m = 0; m < 32; ++m) {
    const int q = (s > 0.0f) ? __float2int_rn(fminf(fmaxf(vals[m] * inv_s, -127.0f), 127.0f)) : 0;
    dst_q8[(r0 + m) * cols + col] = static_cast<int8_t>(q);
  }
}

template <typename T>
__global__ void DequantizeHc8AlongRowsKernel(const int8_t* __restrict__ src_q8,
                                             const half* __restrict__ src_scale,
                                             int64_t rows, int64_t cols, T* __restrict__ dst) {
  const int64_t total = rows * cols;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / cols;
  const int64_t col = idx - r * cols;
  const float s = __half2float(__ldg(&src_scale[(r >> 5) * cols + col]));
  dst[idx] = from_float<T>(static_cast<float>(src_q8[idx]) * s);
}

template <typename T, bool kPost, int ROWS>
__global__ void __launch_bounds__(kThreads, ROWS >= 4 ? 3 : 4)
    HcDownHc8Kernel(const T* __restrict__ streams, const T* __restrict__ prev_out, const T* __restrict__ prev_gate,
                    const T* __restrict__ norm_w, const int8_t* __restrict__ w_down_q8,
                    const half* __restrict__ w_down_scale, const T* __restrict__ w_inject,
                    T* __restrict__ streams_out, float* __restrict__ partial, float* __restrict__ inv_rms_out,
                    DownParams p) {
  const int j = blockIdx.x;
  const int s = blockIdx.y;
  const int64_t row0 = static_cast<int64_t>(blockIdx.z) * ROWS;
  const int tid = threadIdx.x;
  const int branches = p.branches;
  const int hidden = p.hidden;
  const int64_t K = static_cast<int64_t>(branches) * hidden;
  const int c = s / p.pieces;
  const int piece = s - c * p.pieces;
  const int h0 = piece * p.slice;
  const int len = min(p.slice, hidden - h0);
  const int col_tiles = (p.rank + kColTile - 1) / kColTile;
  const bool is_inject = (j == col_tiles);
  const int64_t k0 = static_cast<int64_t>(c) * hidden + h0;

  __shared__ __align__(16) uint4 wsm[5 * kThreads];
  __shared__ __align__(16) uint4 s_sm[80];
  __shared__ __align__(16) uint16_t xs[ROWS][kMaxSliceRows];
  __shared__ float sq_red[8][ROWS];

  const int cg = tid & 1;
  const int rp = tid >> 1;
  const int col = j * kColTile + cg * 8;
  const int col16 = j * kColTile;

  GridTrigger();

  if (!is_inject) {
    if (col16 < p.rank) {
      const int8_t* base_q8 = w_down_q8 + k0 * p.rank + col16;
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const int row = tid + kThreads * i;
        if (row < len) CpAsync16(&wsm[i * kThreads + tid], base_q8 + static_cast<int64_t>(row) * p.rank);
      }
      const int len_groups = (len + 31) >> 5;
      if (tid < len_groups * 2) {
        const int sg_l = tid >> 1;
        const int half8 = tid & 1;
        CpAsync16(&s_sm[tid], w_down_scale + ((k0 >> 5) + sg_l) * p.rank + col16 + half8 * 8);
      }
    }
  } else {
    const int chunks = len * branches / 8;
    for (int q = tid; q < chunks; q += kThreads) CpAsync16(&wsm[q], w_inject + k0 * branches + q * 8);
  }
  CpCommit();

  const bool norm_active = tid * 8 < len;
  uint4 wv = make_uint4(0u, 0u, 0u, 0u);
  if (norm_active) wv = *reinterpret_cast<const uint4*>(norm_w + k0 + tid * 8);

  GridWait();

  const int nvec = hidden / 8;
  float sum_sq[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int64_t r_idx = RowIdx(row0, r, p.rows);
    const bool r_ok = RowOk(row0, r, p.rows);
    uint4 sv[kMaxVecIters];
    uint4 bv[kMaxVecIters];
    float gate_c = 0.0f;
    const uint4* sp = reinterpret_cast<const uint4*>(streams + r_idx * K + static_cast<int64_t>(c) * hidden);
#pragma unroll
    for (int i = 0; i < kMaxVecIters; ++i) {
      const int qi = tid + kThreads * i;
      sv[i] = qi < nvec ? __ldcg(sp + qi) : make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (kPost) {
      gate_c = BitsToFloat<T>(__ldcg(reinterpret_cast<const uint16_t*>(prev_gate + r_idx * branches + c)));
      const uint4* bp = reinterpret_cast<const uint4*>(prev_out + r_idx * hidden);
#pragma unroll
      for (int i = 0; i < kMaxVecIters; ++i) {
        const int qi = tid + kThreads * i;
        bv[i] = qi < nvec ? __ldcg(bp + qi) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    sum_sq[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxVecIters; ++i) {
      const int qi = tid + kThreads * i;
      if (qi < nvec) {
        const int h = qi * 8;
        float v[8];
        Unpack8<T>(sv[i], v);
        if constexpr (kPost) {
          float b[8];
          Unpack8<T>(bv[i], b);
#pragma unroll
          for (int m = 0; m < 8; ++m) v[m] = Rnd<T>(fmaf(gate_c, b[m], v[m]));
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) sum_sq[r] += v[m] * v[m];
        if (h >= h0 && h < h0 + len) {
          const uint4 packed = Pack8<T>(v);
          *reinterpret_cast<uint4*>(&xs[r][h - h0]) = packed;
          if constexpr (kPost) {
            if (j == 0 && r_ok) {
              *reinterpret_cast<uint4*>(streams_out + r_idx * K + static_cast<int64_t>(c) * hidden + h) = packed;
            }
          }
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq[r] += __shfl_xor_sync(0xffffffffu, sum_sq[r], off);
    if ((tid & 31) == 0) sq_red[tid >> 5][r] = sum_sq[r];
  }
  __syncthreads();
  float inv_rms[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += sq_red[w][r];
    inv_rms[r] = rsqrtf(total / static_cast<float>(hidden) + p.epsilon);
    if (j == 0 && piece == 0 && tid == 0 && RowOk(row0, r, p.rows)) {
      inv_rms_out[RowIdx(row0, r, p.rows) * branches + c] = inv_rms[r];
    }
    if (norm_active) {
      float x[8], w[8];
      Unpack8<T>(*reinterpret_cast<const uint4*>(&xs[r][tid * 8]), x);
      Unpack8<T>(wv, w);
#pragma unroll
      for (int m = 0; m < 8; ++m) x[m] = x[m] * inv_rms[r] * w[m];
      *reinterpret_cast<uint4*>(&xs[r][tid * 8]) = Pack8<T>(x);
    }
  }
  CpWaitAll();
  __syncthreads();

  if (!is_inject) {
    float acc[ROWS][8];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < 8; ++m) acc[r][m] = 0.0f;
    }
    if (col < p.rank) {
      const uint2* w_q8_sm = reinterpret_cast<const uint2*>(wsm);
#pragma unroll
      for (int i = 0; i < kWeightSlots; ++i) {
        const int row = rp + 128 * i;
        if (row < len) {
          const uint2 q_u2 = w_q8_sm[row * 2 + cg];
          const int8_t* qb = reinterpret_cast<const int8_t*>(&q_u2);
          const uint4 sc_u4 = s_sm[(row >> 5) * 2 + cg];
          const half* sh = reinterpret_cast<const half*>(&sc_u4);
          float wf[8];
#pragma unroll
          for (int m = 0; m < 8; ++m) wf[m] = static_cast<float>(qb[m]) * __half2float(sh[m]);
#pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            const float xv = BitsToFloat<T>(xs[r][row]);
#pragma unroll
            for (int m = 0; m < 8; ++m) acc[r][m] = fmaf(xv, wf[m], acc[r][m]);
          }
        }
      }
    }
    __syncthreads();
    float (*red)[ROWS][kColTile] = reinterpret_cast<float (*)[ROWS][kColTile]>(wsm);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < 8; ++m) {
#pragma unroll
        for (int off = 2; off < 32; off <<= 1) acc[r][m] += __shfl_xor_sync(0xffffffffu, acc[r][m], off);
      }
      if ((tid & 31) < 2) {
#pragma unroll
        for (int m = 0; m < 8; ++m) red[tid >> 5][r][cg * 8 + m] = acc[r][m];
      }
    }
    __syncthreads();
    if (tid < kColTile * ROWS) {
      const int r = tid / kColTile;
      const int t = tid % kColTile;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[q][r][t];
      const int out_col = j * kColTile + t;
      if (out_col < p.rank && RowOk(row0, r, p.rows)) {
        partial[(RowIdx(row0, r, p.rows) * p.splits + s) * p.partial_stride + out_col] = v;
      }
    }
  } else {
    const T* wi = reinterpret_cast<const T*>(wsm);
    float a[ROWS][kMaxFusedBranches];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < kMaxFusedBranches; ++m) a[r][m] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int k = tid + kThreads * i;
      if (k < len) {
        float wf[kMaxFusedBranches];
#pragma unroll
        for (int m = 0; m < kMaxFusedBranches; ++m) wf[m] = m < branches ? to_float<T>(wi[k * branches + m]) : 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          const float xv = BitsToFloat<T>(xs[r][k]);
#pragma unroll
          for (int m = 0; m < kMaxFusedBranches; ++m) a[r][m] = fmaf(xv, wf[m], a[r][m]);
        }
      }
    }
    __syncthreads();
    float (*red)[ROWS][kColTile] = reinterpret_cast<float (*)[ROWS][kColTile]>(wsm);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < kMaxFusedBranches; ++m) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a[r][m] += __shfl_xor_sync(0xffffffffu, a[r][m], off);
        if ((tid & 31) == 0) red[tid >> 5][r][m] = a[r][m];
      }
    }
    __syncthreads();
    if (tid < branches * ROWS) {
      const int r = tid / branches;
      const int t = tid % branches;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[q][r][t];
      if (RowOk(row0, r, p.rows)) {
        partial[(RowIdx(row0, r, p.rows) * p.splits + s) * p.partial_stride + p.rank + t] = v;
      }
    }
  }
}

template <typename T, int ROWS, int kRank = 320>
__global__ void __launch_bounds__(kThreads, ROWS >= 4 ? 3 : 4)
    HcUpPreHc8Kernel(const T* __restrict__ streams, const T* __restrict__ norm_w,
                     const int8_t* __restrict__ w_up_q8, const half* __restrict__ w_up_scale,
                     const float* __restrict__ partial, const float* __restrict__ inv_rms_in,
                     T* __restrict__ pre_out, T* __restrict__ gate_out, UpParams p) {
  static_assert(ROWS <= 4, "the cross-warp gate reduction below assumes ROWS * 16 * 4 <= kThreads");
  static_assert(kRank == 320 || kRank == 256, "HcUpPreHc8Kernel supports rank 320 or 256");
  constexpr int branches = 4;
  constexpr int rank = kRank;
  constexpr int kLoadIters = rank / 64;                      // 5 for 320, 4 for 256
  constexpr int kScaleGroups = rank / 32;                    // 10 for 320, 8 for 256
  constexpr int kScaleChunks = kScaleGroups * branches * 2;  // 80 for 320, 64 for 256
  const int hb = blockIdx.x;
  const int64_t row0 = static_cast<int64_t>(blockIdx.z) * ROWS;
  const int tid = threadIdx.x;
  const int hidden = p.hidden;
  const int64_t K = static_cast<int64_t>(branches) * hidden;
  const int h0 = hb * kUpTile;
  constexpr int groups = 2 * branches;  // 8
  const int g = tid & 7;
  const int c = g >> 1;
  const int half_id = g & 1;
  const int rp = tid >> 3;  // 0..31
  const int col = h0 + half_id * 8;
  const bool valid = col < hidden;

  __shared__ __align__(16) uint4 wsm[kLoadIters * kThreads];
  __shared__ __align__(16) uint4 s_sm[kScaleChunks];
  __shared__ __align__(16) float sf[ROWS][rank];

  if (h0 < hidden) {
#pragma unroll
    for (int s_it = 0; s_it < kLoadIters; ++s_it) {
      const int idx = tid + kThreads * s_it;
      const int row = idx >> 2;
      const int b_pf = idx & 3;
      CpAsync16(&wsm[idx], w_up_q8 + static_cast<int64_t>(row) * K + static_cast<int64_t>(b_pf) * hidden + h0);
    }
    if (tid < kScaleChunks) {
      const int sg_i = tid >> 3;
      const int b_sc = (tid >> 1) & 3;
      const int half8 = tid & 1;
      CpAsync16(&s_sm[tid], w_up_scale + static_cast<int64_t>(sg_i) * K +
                                static_cast<int64_t>(b_sc) * hidden + h0 + half8 * 8);
    }
  }
  CpCommit();

  const int r_ep = tid >> 6;
  const int hl_ep = (tid >> 2) & 15;
  const int b_ep = tid & 3;
  const bool ep_valid = (tid < ROWS * 64) && ((h0 + hl_ep) < hidden) && RowOk(row0, r_ep, p.rows);
  float nw_pre = 0.0f;
  if (ep_valid) {
    nw_pre = to_float<T>(__ldg(norm_w + static_cast<int64_t>(b_ep) * hidden + h0 + hl_ep));
  }

  GridTrigger();
  GridWait();

  float xv_pre = 0.0f;
  float inv_pre = 0.0f;
  if (ep_valid) {
    const int64_t r_idx_ep = RowIdx(row0, r_ep, p.rows);
    xv_pre = BitsToFloat<T>(__ldcg(reinterpret_cast<const uint16_t*>(
        streams + r_idx_ep * K + static_cast<int64_t>(b_ep) * hidden + h0 + hl_ep)));
    inv_pre = __ldcg(inv_rms_in + r_idx_ep * 4 + b_ep);
  }

  constexpr int nq = rank / 4;
  for (int idx = tid; idx < ROWS * nq; idx += kThreads) {
    const int r = idx / nq;
    const int cq = (idx % nq) * 4;
    const int64_t r_idx = RowIdx(row0, r, p.rows);
    float4 va = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* p_base = partial + r_idx * p.splits * p.partial_stride + cq;
    if (p.splits == 8) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float4 q = __ldcg(reinterpret_cast<const float4*>(p_base + u * p.partial_stride));
        va.x += q.x;
        va.y += q.y;
        va.z += q.z;
        va.w += q.w;
      }
    } else {
      for (int sp0 = 0; sp0 < p.splits; sp0 += 8) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (sp0 + u < p.splits) {
            const float4 q = __ldcg(reinterpret_cast<const float4*>(p_base + (sp0 + u) * p.partial_stride));
            va.x += q.x;
            va.y += q.y;
            va.z += q.z;
            va.w += q.w;
          }
        }
      }
    }
    const float v[4] = {va.x, va.y, va.z, va.w};
    float out[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float z = Rnd<T>(Rnd<T>(v[m]) * p.silu_alpha);
      out[m] = Rnd<T>(z * Rnd<T>(SigmoidF32(z)));
    }
    *reinterpret_cast<float4*>(&sf[r][cq]) = make_float4(out[0], out[1], out[2], out[3]);
  }
  const int gt_base = (ROWS * nq > kThreads) ? (ROWS * nq - kThreads) : 0;
  const int gt = tid - gt_base;
  if (hb == 0 && gt >= 0 && gt < branches * ROWS) {
    const int r = gt / branches;
    const int t = gt % branches;
    const int64_t r_idx = RowIdx(row0, r, p.rows);
    float v = 0.0f;
    const float* p_base = partial + r_idx * p.splits * p.partial_stride + rank + t;
    if (p.splits == 8) {
#pragma unroll
      for (int sp = 0; sp < 8; ++sp) v += __ldcg(p_base + sp * p.partial_stride);
    } else {
      for (int sp = 0; sp < p.splits; ++sp) v += __ldcg(p_base + sp * p.partial_stride);
    }
    const float inject = Rnd<T>(v);
    const float u = Rnd<T>(SigmoidF32(Rnd<T>(inject / p.gate_div)));
    if (RowOk(row0, r, p.rows)) gate_out[r_idx * branches + t] = from_float<T>(u * p.gate_mul);
  }
  CpWaitAll();
  __syncthreads();

  float acc[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[r][m] = 0.0f;
  }
  if (valid) {
    const uint2* w_q8_sm = reinterpret_cast<const uint2*>(wsm);
#pragma unroll
    for (int i = 0; i < kScaleGroups; ++i) {
      const int row = rp + 32 * i;
      const uint4 sc_u4 = s_sm[(i * 4 + c) * 2 + half_id];
      const half* sh = reinterpret_cast<const half*>(&sc_u4);
      const uint2 q_u2 = w_q8_sm[(row * 4 + c) * 2 + half_id];
      const int8_t* qb = reinterpret_cast<const int8_t*>(&q_u2);
      float wf[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) wf[m] = static_cast<float>(qb[m]) * __half2float(sh[m]);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float sv = sf[r][row];
#pragma unroll
        for (int m = 0; m < 8; ++m) acc[r][m] = fmaf(sv, wf[m], acc[r][m]);
      }
    }
  }
  for (int off = groups; off < 32; off <<= 1) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < 8; ++m) acc[r][m] += __shfl_xor_sync(0xffffffffu, acc[r][m], off);
    }
  }
  __syncthreads();
  float* red = reinterpret_cast<float*>(wsm);
  if ((tid & 31) < groups) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int m = 0; m < 8; ++m) red[((tid >> 5) * ROWS + r) * (groups * 8) + g * 8 + m] = acc[r][m];
    }
  }
  __syncthreads();
  constexpr int g8 = groups * 8;
  if (tid < ROWS * g8) {
    const int idx = (b_ep * 2 + (hl_ep >> 3)) * 8 + (hl_ep & 7);
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) v += red[(q * ROWS + r_ep) * g8 + idx];
    const float my_s = Rnd<T>(SigmoidF32(Rnd<T>(v)));
    const float my_n = Rnd<T>(xv_pre * inv_pre * nw_pre);
    float sum = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float nb = __shfl_sync(0xffffffffu, my_n, b, 4);
      const float sb = __shfl_sync(0xffffffffu, my_s, b, 4);
      sum = fmaf(nb, sb, sum);
    }
    if (b_ep == 0 && ep_valid) {
      const int64_t r_idx = RowIdx(row0, r_ep, p.rows);
      pre_out[r_idx * hidden + h0 + hl_ep] = from_float<T>(sum * p.reduction_scale);
    }
  }
}

// ----------------------------------------------------------------------------- unfused path kernels

template <typename T, bool kPost>
__global__ void NormVec8Kernel(const T* __restrict__ streams, const T* __restrict__ prev_out,
                               const T* __restrict__ prev_gate, const T* __restrict__ norm_w, T* __restrict__ hn,
                               T* __restrict__ streams_out, int branches, int hidden, float epsilon) {
  __shared__ float sq_red[8];
  const int tid = threadIdx.x;
  const int64_t group = blockIdx.x;
  const int64_t row = group / branches;
  const int c = static_cast<int>(group - row * branches);
  const int64_t base = group * hidden;
  const int nvec = hidden >> 3;
  float gate_c = 0.0f;
  if constexpr (kPost) gate_c = to_float<T>(__ldg(prev_gate + group));

  const uint4* sp = reinterpret_cast<const uint4*>(streams + base);
  const uint4* bp = kPost ? reinterpret_cast<const uint4*>(prev_out + row * hidden) : nullptr;
  uint4* sout_p = (kPost && streams_out != nullptr) ? reinterpret_cast<uint4*>(streams_out + base) : nullptr;

  float v_reg[kMaxVecIters][8];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < kMaxVecIters; ++i) {
    const int qi = tid + kThreads * i;
    if (qi < nvec) {
      Unpack8<T>(__ldg(sp + qi), v_reg[i]);
      if constexpr (kPost) {
        float b[8];
        Unpack8<T>(__ldg(bp + qi), b);
#pragma unroll
        for (int m = 0; m < 8; ++m) v_reg[i][m] = Rnd<T>(fmaf(gate_c, b[m], v_reg[i][m]));
        if (sout_p != nullptr) {
          sout_p[qi] = Pack8<T>(v_reg[i]);
        }
      }
#pragma unroll
      for (int m = 0; m < 8; ++m) sum_sq += v_reg[i][m] * v_reg[i][m];
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  if ((tid & 31) == 0) sq_red[tid >> 5] = sum_sq;
  __syncthreads();

  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) total += sq_red[w];
  const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + epsilon);

  const uint4* nwp = reinterpret_cast<const uint4*>(norm_w + static_cast<int64_t>(c) * hidden);
  uint4* hnp = reinterpret_cast<uint4*>(hn + base);
#pragma unroll
  for (int i = 0; i < kMaxVecIters; ++i) {
    const int qi = tid + kThreads * i;
    if (qi < nvec) {
      float nw[8];
      Unpack8<T>(__ldg(nwp + qi), nw);
      float out[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) out[m] = v_reg[i][m] * inv_rms * nw[m];
      hnp[qi] = Pack8<T>(out);
    }
  }
}

// Specialized prefill norm kernel for hidden=2560 (320 uint4s/branch): 320 threads (10 warps, 1 uint4/thread)
// Specialized prefill norm kernel for hidden=2560 (320 threads = 10 warps) or hidden=2048 (256 threads = 8 warps):
// 1 uint4/thread eliminates the second loop iteration of NormVec8Kernel while keeping per-thread state at 8 floats.
template <typename T, bool kPost, int kHidden>
__global__ void __launch_bounds__(kHidden / 8, 4)
    NormVec8FixedKernel(const T* __restrict__ streams, const T* __restrict__ prev_out,
                        const T* __restrict__ prev_gate, const T* __restrict__ norm_w,
                        T* __restrict__ hn, T* __restrict__ streams_out, int branches, float epsilon) {
  static_assert(kHidden == 2560 || kHidden == 2048, "unsupported fixed hidden size");
  constexpr int kWarps = (kHidden / 8) / 32;
  __shared__ float sq_red[kWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t group = blockIdx.x;
  const int64_t row = group / branches;
  const int c = static_cast<int>(group - row * branches);
  const int64_t base = group * kHidden;

  float v_reg[8];
  Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(streams + base) + tid), v_reg);
  if constexpr (kPost) {
    const float gate_c = to_float<T>(__ldg(prev_gate + group));
    float b[8];
    Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(prev_out + row * kHidden) + tid), b);
#pragma unroll
    for (int m = 0; m < 8; ++m) v_reg[m] = Rnd<T>(fmaf(gate_c, b[m], v_reg[m]));
    if (streams_out != nullptr) {
      reinterpret_cast<uint4*>(streams_out + base)[tid] = Pack8<T>(v_reg);
    }
  }

  float sum_sq = 0.0f;
#pragma unroll
  for (int m = 0; m < 8; ++m) sum_sq += v_reg[m] * v_reg[m];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  if ((tid & 31) == 0) sq_red[tid >> 5] = sum_sq;
  __syncthreads();

  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) total += sq_red[w];
  const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kHidden)) + epsilon);

  float nw[8];
  Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(norm_w + static_cast<int64_t>(c) * kHidden) + tid), nw);
  float out[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) out[m] = v_reg[m] * inv_rms * nw[m];
  reinterpret_cast<uint4*>(hn + base)[tid] = Pack8<T>(out);
}

template <typename T, bool kPost>
__global__ void NormKernel(const T* __restrict__ streams, const T* __restrict__ prev_out,
                           const T* __restrict__ prev_gate, const T* __restrict__ norm_w, T* __restrict__ hn,
                           T* __restrict__ streams_out, int branches, int hidden, float epsilon) {
  using BlockReduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename BlockReduce::TempStorage storage;
  __shared__ float inv_rms;
  const int64_t group = blockIdx.x;
  const int64_t row = group / branches;
  const int c = static_cast<int>(group - row * branches);
  const int64_t base = group * hidden;
  float gate_c = 0.0f;
  if constexpr (kPost) gate_c = to_float<T>(prev_gate[group]);

  float sum_sq = 0.0f;
  for (int64_t h = threadIdx.x; h < hidden; h += kThreads) {
    float v = to_float<T>(streams[base + h]);
    if constexpr (kPost) {
      v = Rnd<T>(fmaf(gate_c, to_float<T>(prev_out[row * hidden + h]), v));
      if (streams_out != nullptr) {
        streams_out[base + h] = from_float<T>(v);
      }
    }
    sum_sq += v * v;
  }
  const float total = BlockReduce(storage).Sum(sum_sq);
  if (threadIdx.x == 0) inv_rms = rsqrtf(total / static_cast<float>(hidden) + epsilon);
  __syncthreads();
  for (int64_t h = threadIdx.x; h < hidden; h += kThreads) {
    float v = to_float<T>(streams[base + h]);
    if constexpr (kPost) v = Rnd<T>(fmaf(gate_c, to_float<T>(prev_out[row * hidden + h]), v));
    hn[base + h] = from_float<T>(v * inv_rms * to_float<T>(norm_w[static_cast<int64_t>(c) * hidden + h]));
  }
}

template <typename T>
__global__ void ScaledSiluKernel(T* __restrict__ x, int64_t count, float alpha) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float z = Rnd<T>(to_float<T>(x[i]) * alpha);
  const float sig = Rnd<T>(SigmoidF32(z));
  x[i] = from_float<T>(z * sig);
}

template <typename T>
__global__ void PreMixVec8Kernel(const T* __restrict__ hn, const T* __restrict__ up, T* __restrict__ pre,
                                 uint32_t vec_count, uint32_t vec_cols, int branches, int hidden,
                                 float reduction_scale) {
  const uint32_t vec_i = blockIdx.x * blockDim.x + threadIdx.x;
  if (vec_i >= vec_count) return;
  const uint32_t row = vec_i / vec_cols;
  const int h = static_cast<int>((vec_i - row * vec_cols) * 8u);
  const int64_t K = static_cast<int64_t>(branches) * hidden;
  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int b = 0; b < branches; ++b) {
    const int64_t idx = static_cast<int64_t>(row) * K + static_cast<int64_t>(b) * hidden + h;
    float hn_v[8], up_v[8];
    Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(hn + idx)), hn_v);
    Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(up + idx)), up_v);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float gate = Rnd<T>(SigmoidF32(up_v[m]));
      sum[m] = fmaf(hn_v[m], gate, sum[m]);
    }
  }
  float out[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    out[m] = sum[m] * reduction_scale;
  }
  *reinterpret_cast<uint4*>(pre + static_cast<int64_t>(vec_i) * 8) = Pack8<T>(out);
}

template <typename T>
__global__ void PreMixKernel(const T* __restrict__ hn, const T* __restrict__ up, T* __restrict__ pre,
                             int64_t count, int branches, int hidden, float reduction_scale) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t row = i / hidden;
  const int h = static_cast<int>(i - row * hidden);
  const int64_t K = static_cast<int64_t>(branches) * hidden;
  float sum = 0.0f;
  for (int b = 0; b < branches; ++b) {
    const int64_t idx = row * K + static_cast<int64_t>(b) * hidden + h;
    const float gate = Rnd<T>(SigmoidF32(to_float<T>(up[idx])));
    sum = fmaf(to_float<T>(hn[idx]), gate, sum);
  }
  pre[i] = from_float<T>(sum * reduction_scale);
}

template <typename T, int kHidden>
__global__ void __launch_bounds__(kHidden / 8, 4)
    FusedPreMixInjectPostGateB4FixedKernel(const T* __restrict__ hn, const T* __restrict__ up,
                                           const T* __restrict__ w_inject, T* __restrict__ pre_out,
                                           T* __restrict__ gate_out, int64_t rows, float reduction_scale,
                                           float gate_div, float gate_mul) {
  static_assert(kHidden == 2560 || kHidden == 2048, "unsupported fixed hidden size");
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  constexpr int kWarps = (kHidden / 8) / 32;
  constexpr int64_t K = 4 * kHidden;
  const int h = tid * 8;
  const T* hn_row = hn + row * K;
  const T* up_row = up + row * K;

  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int k_base = b * kHidden + h;
    float hn_v[8], up_v[8];
    Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(hn_row + k_base)), hn_v);
    Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(up_row + k_base)), up_v);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_inject + k_base * 4);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float gate = Rnd<T>(SigmoidF32(up_v[m]));
      sum[m] = fmaf(hn_v[m], gate, sum[m]);
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      float wf[8];
      Unpack8<T>(__ldg(w_ptr + p), wf);
      const float xv0 = hn_v[2 * p];
      const float xv1 = hn_v[2 * p + 1];
      acc[0] = fmaf(xv0, wf[0], acc[0]);
      acc[1] = fmaf(xv0, wf[1], acc[1]);
      acc[2] = fmaf(xv0, wf[2], acc[2]);
      acc[3] = fmaf(xv0, wf[3], acc[3]);
      acc[0] = fmaf(xv1, wf[4], acc[0]);
      acc[1] = fmaf(xv1, wf[5], acc[1]);
      acc[2] = fmaf(xv1, wf[6], acc[2]);
      acc[3] = fmaf(xv1, wf[7], acc[3]);
    }
  }

  float out[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    out[m] = sum[m] * reduction_scale;
  }
  *reinterpret_cast<uint4*>(pre_out + row * kHidden + h) = Pack8<T>(out);

  __shared__ float smem[kWarps][4];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
    if ((tid & 31) == 0) smem[tid >> 5][b] = acc[b];
  }
  __syncthreads();
  if (tid < 4) {
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) v += smem[w][tid];
    const float t = Rnd<T>(Rnd<T>(v) / gate_div);
    const float u = Rnd<T>(SigmoidF32(t));
    gate_out[row * 4 + tid] = from_float<T>(u * gate_mul);
  }
}

template <typename T, int ROWS_PER_CTA = 4>
__global__ void FusedInjectPostGateB4Kernel(const T* __restrict__ hn, const T* __restrict__ w_inject,
                                            T* __restrict__ gate_out, int64_t rows, int64_t K,
                                            float gate_div, float gate_mul) {
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA;
  if (row0 >= rows) return;
  const int tid = threadIdx.x;
  __shared__ float smem[8][ROWS_PER_CTA][4];
  float acc[ROWS_PER_CTA][4];
#pragma unroll
  for (int r = 0; r < ROWS_PER_CTA; ++r) {
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[r][b] = 0.0f;
  }
  const int valid_rows = static_cast<int>(min(static_cast<int64_t>(ROWS_PER_CTA), rows - row0));
  for (int64_t k = tid; k < K; k += kThreads) {
    const uint2 wk_u2 = __ldg(reinterpret_cast<const uint2*>(w_inject + k * 4));
    float wf[4];
    Unpack2<T>(wk_u2.x, wf[0], wf[1]);
    Unpack2<T>(wk_u2.y, wf[2], wf[3]);
#pragma unroll
    for (int r = 0; r < ROWS_PER_CTA; ++r) {
      if (r < valid_rows) {
        const float xv = to_float<T>(hn[(row0 + r) * K + k]);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          acc[r][b] = fmaf(xv, wf[b], acc[r][b]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS_PER_CTA; ++r) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[r][b] += __shfl_down_sync(0xffffffffu, acc[r][b], off);
      if ((tid & 31) == 0) smem[tid >> 5][r][b] = acc[r][b];
    }
  }
  __syncthreads();
  if (tid < valid_rows * 4) {
    const int r = tid >> 2;
    const int b = tid & 3;
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += smem[w][r][b];
    const float t = Rnd<T>(Rnd<T>(v) / gate_div);
    const float u = Rnd<T>(SigmoidF32(t));
    gate_out[(row0 + r) * 4 + b] = from_float<T>(u * gate_mul);
  }
}

// Grid (rows, ceil(branches / 8)): blockIdx.y selects a tile of up to 8 branch columns, so any num_branches works.
template <typename T>
__global__ void FusedInjectPostGateKernel(const T* __restrict__ hn, const T* __restrict__ w_inject,
                                          T* __restrict__ gate_out, int64_t rows, int branches, int64_t K,
                                          float gate_div, float gate_mul) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int b0 = blockIdx.y * 8;
  const int tile = min(8, branches - b0);
  const T* x_row = hn + row * K;
  __shared__ float smem[8][8];
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int64_t k = tid; k < K; k += kThreads) {
    const float xv = to_float<T>(x_row[k]);
    const T* wk = w_inject + k * branches + b0;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      if (b < tile) acc[b] = fmaf(xv, to_float<T>(wk[b]), acc[b]);
    }
  }
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    if (b < tile) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
      if ((tid & 31) == 0) smem[tid >> 5][b] = acc[b];
    }
  }
  __syncthreads();
  if (tid < tile) {
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += smem[w][tid];
    const float t = Rnd<T>(Rnd<T>(v) / gate_div);
    const float u = Rnd<T>(SigmoidF32(t));
    gate_out[row * branches + b0 + tid] = from_float<T>(u * gate_mul);
  }
}

template <typename T>
constexpr cudaDataType_t CudaDataType() {
  if constexpr (std::is_same_v<T, float>) {
    return CUDA_R_32F;
  } else if constexpr (std::is_same_v<T, half>) {
    return CUDA_R_16F;
  } else {
    return CUDA_R_16BF;
  }
}

// Disallows reduced-precision split-K reductions (and TF32 tensor op math) around the unfused GEMMs,
// restoring the caller's cuBLAS math mode on scope exit including on failure.
class ScopedCublasMathMode {
 public:
  ScopedCublasMathMode() = default;
  ScopedCublasMathMode(const ScopedCublasMathMode&) = delete;
  ScopedCublasMathMode& operator=(const ScopedCublasMathMode&) = delete;

  Status Set(cublasHandle_t cublas, cublasMath_t mode) {
    CUBLAS_RETURN_IF_ERROR(cublasGetMathMode(cublas, &prev_mode_));
    if (prev_mode_ != mode) {
      CUBLAS_RETURN_IF_ERROR(cublasSetMathMode(cublas, mode));
      handle_ = cublas;
      restore_ = true;
    }
    return Status::OK();
  }

  ~ScopedCublasMathMode() {
    if (restore_) {
      (void)cublasSetMathMode(handle_, prev_mode_);
    }
  }

 private:
  cublasHandle_t handle_ = nullptr;
  cublasMath_t prev_mode_ = CUBLAS_DEFAULT_MATH;
  bool restore_ = false;
};

// Row-major C[m, n] = A[m, k] * B[k, n] with fp32 accumulation and T output.
template <typename T>
Status Gemm(cublasHandle_t cublas, int64_t m, int64_t n, int64_t k, const T* a, const T* b, T* c) {
  ORT_RETURN_IF_NOT(m <= std::numeric_limits<int>::max() && n <= std::numeric_limits<int>::max() &&
                        k <= std::numeric_limits<int>::max(),
                    "HyperConnectionLowRankMix GEMM dimension is too large");
  const float alpha = 1.0f;
  const float beta = 0.0f;
  constexpr cudaDataType_t type = CudaDataType<T>();
  CUBLAS_RETURN_IF_ERROR(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(m),
                                      static_cast<int>(k), &alpha, b, type, static_cast<int>(n), a, type,
                                      static_cast<int>(k), &beta, c, type, static_cast<int>(n),
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  return Status::OK();
}

int64_t BlocksFor(int64_t count) { return (count + kThreads - 1) / kThreads; }

struct FusedGeometry {
  int pieces;
  int slice;
  int splits;
  int col_tiles;
  int partial_stride;
};

FusedGeometry GetFusedGeometry(const HyperConnectionLowRankMixConfig& config) {
  FusedGeometry g;
  g.pieces = (config.hidden + kMaxSliceRows - 1) / kMaxSliceRows;
  g.slice = ((config.hidden + g.pieces - 1) / g.pieces + 7) / 8 * 8;
  g.pieces = (config.hidden + g.slice - 1) / g.slice;
  g.splits = config.branches * g.pieces;
  g.col_tiles = (config.rank + kColTile - 1) / kColTile;
  g.partial_stride = (config.rank + config.branches + 3) / 4 * 4;  // keeps every row of partials 16-byte aligned
  return g;
}

// Problems the fused hc8 kernels support (they assume rank 320 or 256, four branches and 32-row scale groups per slice).
bool Hc8FusedShapeOk(const HyperConnectionLowRankMixConfig& config, const FusedGeometry& g) {
  return config.branches == 4 && (config.rank == 320 || config.rank == 256) &&
         (config.hidden % 16) == 0 && (g.slice % 32) == 0;
}

template <typename Kernel, typename... Args>
Status LaunchWithProgrammaticSerialization(bool use_pdl, Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream,
                                           Args... args) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
  if (use_pdl) {
    cudaLaunchAttribute attribute;
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t launch_config = {};
    launch_config.gridDim = grid;
    launch_config.blockDim = block;
    launch_config.dynamicSmemBytes = 0;
    launch_config.stream = stream;
    launch_config.attrs = &attribute;
    launch_config.numAttrs = 1;
    const cudaError_t status = cudaLaunchKernelEx(&launch_config, kernel, args...);
    if (status == cudaSuccess) {
      return Status::OK();
    }
    // An older driver can reject the programmatic serialization attribute; plain launches are always correct.
    if (status != cudaErrorInvalidValue && status != cudaErrorNotSupported &&
        status != cudaErrorCallRequiresNewerDriver) {
      return CUDA_CALL(status);
    }
    (void)cudaGetLastError();
  }
#else
  ORT_UNUSED_PARAMETER(use_pdl);
#endif
  kernel<<<grid, block, 0, stream>>>(args...);
  return CUDA_CALL(cudaGetLastError());
}

// griddepcontrol is compiled only for sm_90+; a kernel image JIT-compiled from older PTX would not contain it,
// so programmatic dependent launch must not be requested for such an image (or for a driver older than 12.3).
template <typename T, int DOWN_ROWS, int UP_ROWS = DOWN_ROWS>
bool IsProgrammaticLaunchAvailable() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
  static thread_local int cached_device = -1;
  static thread_local bool cached_available = false;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (device != cached_device) {
    int driver_version = 0;
    int sm_major = 0;
    bool available = cudaDriverGetVersion(&driver_version) == cudaSuccess && driver_version >= 12030 &&
                     cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                     sm_major >= 9;
    auto image_has_griddepcontrol = [](auto kernel) {
      cudaFuncAttributes attributes{};
      return cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= 90 &&
             attributes.binaryVersion >= 90;
    };
    available = available && image_has_griddepcontrol(HcDownKernel<T, true, DOWN_ROWS>) &&
                image_has_griddepcontrol(HcDownKernel<T, false, DOWN_ROWS>) &&
                image_has_griddepcontrol(HcUpPreKernel<T, UP_ROWS, 4, 320>);
    if constexpr (UP_ROWS <= 2) {
      available = available && image_has_griddepcontrol(HcUpPreKernel<T, UP_ROWS>);
    }
    (void)cudaGetLastError();
    cached_device = device;
    cached_available = available;
  }
  return cached_available;
#else
  return false;
#endif
}

template <typename T, int DOWN_ROWS, int UP_ROWS = DOWN_ROWS, int kRank = 320>
bool IsProgrammaticLaunchAvailableHc8() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
  static thread_local int cached_device = -1;
  static thread_local bool cached_available = false;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (device != cached_device) {
    int driver_version = 0;
    int sm_major = 0;
    bool available = cudaDriverGetVersion(&driver_version) == cudaSuccess && driver_version >= 12030 &&
                     cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                     sm_major >= 9;
    auto image_has_griddepcontrol = [](auto kernel) {
      cudaFuncAttributes attributes{};
      return cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= 90 &&
             attributes.binaryVersion >= 90;
    };
    available = available && image_has_griddepcontrol(HcDownHc8Kernel<T, true, DOWN_ROWS>) &&
                image_has_griddepcontrol(HcDownHc8Kernel<T, false, DOWN_ROWS>) &&
                image_has_griddepcontrol(HcUpPreHc8Kernel<T, UP_ROWS, kRank>);
    (void)cudaGetLastError();
    cached_device = device;
    cached_available = available;
  }
  return cached_available;
#else
  return false;
#endif
}

template <typename T, int DOWN_ROWS, int UP_ROWS = DOWN_ROWS>
Status LaunchFusedRows(bool use_pdl, cudaStream_t stream, const HyperConnectionLowRankMixConfig& config,
                       const HyperConnectionLowRankMixTensors<T>& tensors, const FusedGeometry& g, float* partial,
                       float* inv_rms, const DownParams& down, const UpParams& up) {
  const unsigned down_row_groups = static_cast<unsigned>((config.rows + DOWN_ROWS - 1) / DOWN_ROWS);
  const unsigned up_row_groups = static_cast<unsigned>((config.rows + UP_ROWS - 1) / UP_ROWS);
  const dim3 down_grid(g.col_tiles + 1, g.splits, down_row_groups);
  const dim3 up_grid((config.hidden + kUpTile - 1) / kUpTile, 1, up_row_groups);

  if (tensors.down_q8 != nullptr && tensors.up_q8 != nullptr && Hc8FusedShapeOk(config, g)) {
    auto launch_hc8_rank = [&]<int kRank>() -> Status {
      static const bool hc8_carveout_set = []() {
        (void)cudaFuncSetAttribute(HcDownHc8Kernel<T, true, DOWN_ROWS>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(HcDownHc8Kernel<T, false, DOWN_ROWS>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(HcUpPreHc8Kernel<T, UP_ROWS, kRank>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaGetLastError();
        return true;
      }();
      (void)hc8_carveout_set;
      const bool use_pdl_hc8 = use_pdl && IsProgrammaticLaunchAvailableHc8<T, DOWN_ROWS, UP_ROWS, kRank>();
      const auto* down_sc = static_cast<const half*>(tensors.down_scale_f16);
      const auto* up_sc = static_cast<const half*>(tensors.up_scale_f16);
      if (tensors.prev_block_output != nullptr) {
        ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
            use_pdl_hc8, HcDownHc8Kernel<T, true, DOWN_ROWS>, down_grid, dim3(kThreads), stream, tensors.streams,
            tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, tensors.down_q8, down_sc,
            tensors.inject_weight, tensors.streams_out, partial, inv_rms, down));
      } else {
        ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
            use_pdl_hc8, HcDownHc8Kernel<T, false, DOWN_ROWS>, down_grid, dim3(kThreads), stream, tensors.streams,
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), tensors.norm_scale, tensors.down_q8,
            down_sc, tensors.inject_weight, static_cast<T*>(nullptr), partial, inv_rms, down));
      }
      const T* up_streams = tensors.prev_block_output != nullptr ? tensors.streams_out : tensors.streams;
      return LaunchWithProgrammaticSerialization(use_pdl_hc8, HcUpPreHc8Kernel<T, UP_ROWS, kRank>, up_grid,
                                                 dim3(kThreads), stream, up_streams, tensors.norm_scale, tensors.up_q8,
                                                 up_sc, static_cast<const float*>(partial),
                                                 static_cast<const float*>(inv_rms), tensors.pre_output,
                                                 tensors.post_gate, up);
    };
    if (config.rank == 256) {
      return launch_hc8_rank.template operator()<256>();
    }
    return launch_hc8_rank.template operator()<320>();
  }
  ORT_RETURN_IF(tensors.down_weight == nullptr || tensors.up_weight == nullptr,
                "fused HyperConnectionLowRankMix: hc8 weights are not supported for this problem");

  static const bool carveout_set = []() {
    (void)cudaFuncSetAttribute(HcDownKernel<T, true, DOWN_ROWS>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(HcDownKernel<T, false, DOWN_ROWS>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(HcUpPreKernel<T, UP_ROWS, 4, 320>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    if constexpr (UP_ROWS <= 2) {
      (void)cudaFuncSetAttribute(HcUpPreKernel<T, UP_ROWS>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
    }
    (void)cudaGetLastError();
    return true;
  }();
  (void)carveout_set;
  use_pdl = use_pdl && IsProgrammaticLaunchAvailable<T, DOWN_ROWS, UP_ROWS>();
  if (tensors.prev_block_output != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
        use_pdl, HcDownKernel<T, true, DOWN_ROWS>, down_grid, dim3(kThreads), stream, tensors.streams,
        tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, tensors.down_weight,
        tensors.inject_weight, tensors.streams_out, partial, inv_rms, down));
  } else {
    ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
        use_pdl, HcDownKernel<T, false, DOWN_ROWS>, down_grid, dim3(kThreads), stream, tensors.streams,
        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), tensors.norm_scale,
        tensors.down_weight, tensors.inject_weight, static_cast<T*>(nullptr), partial, inv_rms, down));
  }

  const T* up_streams = tensors.prev_block_output != nullptr ? tensors.streams_out : tensors.streams;
  if constexpr (UP_ROWS > 2) {
    return LaunchWithProgrammaticSerialization(use_pdl, HcUpPreKernel<T, UP_ROWS, 4, 320>, up_grid, dim3(kThreads),
                                               stream, up_streams, tensors.norm_scale, tensors.up_weight,
                                               static_cast<const float*>(partial),
                                               static_cast<const float*>(inv_rms), tensors.pre_output,
                                               tensors.post_gate, up);
  } else {
    if (config.branches == 4 && config.rank == 320) {
      return LaunchWithProgrammaticSerialization(use_pdl, HcUpPreKernel<T, UP_ROWS, 4, 320>, up_grid, dim3(kThreads),
                                                 stream, up_streams, tensors.norm_scale, tensors.up_weight,
                                                 static_cast<const float*>(partial),
                                                 static_cast<const float*>(inv_rms), tensors.pre_output,
                                                 tensors.post_gate, up);
    }
    return LaunchWithProgrammaticSerialization(use_pdl, HcUpPreKernel<T, UP_ROWS>, up_grid, dim3(kThreads), stream,
                                               up_streams, tensors.norm_scale, tensors.up_weight,
                                               static_cast<const float*>(partial),
                                               static_cast<const float*>(inv_rms), tensors.pre_output,
                                               tensors.post_gate, up);
  }
}

// Single-wave Tensor-Core (m16n8k16) fused HyperConnectionLowRankMix kernels for rows=8, branches=4 and BF16, with
// (hidden, rank) = (2560, 320) or (2048, 256) (both split K into 8 slices of hidden / 2 rows). HcDownTc8Kernel launches
// grid=(rank / 64 + 1, 8, 1) CTAs (64 rank cols/CTA + 1 inject CTA), cutting redundant norm passes and replacing 64
// scalar FMAs with one m16n8k16 MMA. HcUpPreTc8Kernel launches grid=(hidden / 32, 1, 1) CTAs (32 features x 4
// branches = 128 cols/CTA) in a single resident wave on 48 SMs.
template <int kHidden, int kRank>
constexpr bool IsTc8Shape() {
  return (kHidden == 2560 && kRank == 320) || (kHidden == 2048 && kRank == 256);
}

template <bool kPost, int kHidden, int kRank>
__global__ void __launch_bounds__(kThreads, 2)
    HcDownTc8Kernel(const __nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ prev_out,
                    const __nv_bfloat16* __restrict__ prev_gate, const __nv_bfloat16* __restrict__ norm_w,
                    const __nv_bfloat16* __restrict__ w_down, const __nv_bfloat16* __restrict__ w_inject,
                    __nv_bfloat16* __restrict__ streams_out, float* __restrict__ partial,
                    float* __restrict__ inv_rms_out, DownParams p) {
  static_assert(IsTc8Shape<kHidden, kRank>(), "unsupported Tc8 shape");
  constexpr int kRows = 8;
  constexpr int kBranches = 4;
  constexpr int kLen = kHidden / 2;
  constexpr int kKIters = kLen / 128;  // 128 K rows (8 warps x 16) per MMA step
  constexpr int kInjectIters = kLen / kThreads;
  constexpr int kColBlocks = kRank / 64;  // blockIdx.x == kColBlocks is the inject CTA
  // Weight MMA steps issued before GridWait; the smaller (2048, 256) shape has register room for more.
  constexpr int kDownPre = kRank == 256 ? 4 : 2;
  constexpr int64_t K = static_cast<int64_t>(kBranches) * kHidden;
  static_assert(kLen % 256 == 0 && kKIters >= kDownPre && kHidden <= 2 * kThreads * 8, "unsupported Tc8 shape");

  const int j = static_cast<int>(blockIdx.x);  // 0..kColBlocks - 1: 64 rank cols; kColBlocks: inject
  const int s = static_cast<int>(blockIdx.y);  // 0..7
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int c = s >> 1;
  const int piece = s & 1;
  const int h0 = piece * kLen;
  const int64_t k0 = static_cast<int64_t>(c) * kHidden + h0;
  const bool is_inject = (j == kColBlocks);
  const int col0 = j * 64 + g * 8;

  __shared__ __align__(16) uint16_t xs[kRows][kLen + 8];
  __shared__ __align__(16) uint4 wsm_inj[kLen * kBranches / 8];
  __shared__ float sq_red[8][kRows];
  static_assert(sizeof(xs) >= sizeof(float) * 8 * kRows * 64, "xs is reused for the MMA reduction");

  GridTrigger();

  uint4 wv_pre[kDownPre][4] = {};
  if (!is_inject) {
    const int r_k0 = warp * 16 + 2 * t;
    const __nv_bfloat16* base0 = w_down + static_cast<int64_t>(k0 + r_k0) * kRank + col0;
#pragma unroll
    for (int it = 0; it < kDownPre; ++it) {
      const __nv_bfloat16* base = base0 + it * 128 * kRank;
      wv_pre[it][0] = __ldcg(reinterpret_cast<const uint4*>(base));
      wv_pre[it][1] = __ldcg(reinterpret_cast<const uint4*>(base + kRank));
      wv_pre[it][2] = __ldcg(reinterpret_cast<const uint4*>(base + 8 * kRank));
      wv_pre[it][3] = __ldcg(reinterpret_cast<const uint4*>(base + 9 * kRank));
    }
  } else {
    for (int q = tid; q < kLen * kBranches / 8; q += kThreads) {
      CpAsync16(&wsm_inj[q], w_inject + k0 * kBranches + q * 8);
    }
  }
  CpCommit();

  const bool norm_active = tid * 8 < kLen;
  uint4 wv = make_uint4(0u, 0u, 0u, 0u);
  if (norm_active) wv = *reinterpret_cast<const uint4*>(norm_w + k0 + tid * 8);

  GridWait();

  constexpr int nvec = kHidden / 8;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    uint4 sv[2];
    uint4 bv[2];
    float gate_c = 0.0f;
    const uint4* sp = reinterpret_cast<const uint4*>(streams + static_cast<int64_t>(r) * K + static_cast<int64_t>(c) * kHidden);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int qi = tid + kThreads * i;
      sv[i] = qi < nvec ? __ldcg(sp + qi) : make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (kPost) {
      gate_c = BitsToFloat<__nv_bfloat16>(__ldcg(reinterpret_cast<const uint16_t*>(prev_gate + r * kBranches + c)));
      const uint4* bp = reinterpret_cast<const uint4*>(prev_out + static_cast<int64_t>(r) * kHidden);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int qi = tid + kThreads * i;
        bv[i] = qi < nvec ? __ldcg(bp + qi) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int qi = tid + kThreads * i;
      if (qi < nvec) {
        const int h = qi * 8;
        float v[8];
        Unpack8<__nv_bfloat16>(sv[i], v);
        if constexpr (kPost) {
          float b[8];
          Unpack8<__nv_bfloat16>(bv[i], b);
#pragma unroll
          for (int m = 0; m < 8; ++m) v[m] = Rnd<__nv_bfloat16>(fmaf(gate_c, b[m], v[m]));
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) sum_sq += v[m] * v[m];
        if (h >= h0 && h < h0 + kLen) {
          const uint4 packed = Pack8<__nv_bfloat16>(v);
          *reinterpret_cast<uint4*>(&xs[r][h - h0]) = packed;
          if constexpr (kPost) {
            if (j == 0) {
              *reinterpret_cast<uint4*>(streams_out + static_cast<int64_t>(r) * K + static_cast<int64_t>(c) * kHidden + h) =
                  packed;
            }
          }
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    if (lane == 0) sq_red[warp][r] = sum_sq;
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += sq_red[w][r];
    const float inv_rms = rsqrtf(total / static_cast<float>(kHidden) + p.epsilon);
    if (j == 0 && piece == 0 && tid == 0) {
      inv_rms_out[r * kBranches + c] = inv_rms;
    }
    if (norm_active) {
      float x[8], w[8];
      Unpack8<__nv_bfloat16>(*reinterpret_cast<const uint4*>(&xs[r][tid * 8]), x);
      Unpack8<__nv_bfloat16>(wv, w);
#pragma unroll
      for (int m = 0; m < 8; ++m) x[m] = x[m] * inv_rms * w[m];
      *reinterpret_cast<uint4*>(&xs[r][tid * 8]) = Pack8<__nv_bfloat16>(x);
    }
  }
  CpWaitAll();
  __syncthreads();

  if (!is_inject) {
    float acc[4][4] = {};
#pragma unroll
    for (int it = 0; it < kKIters; ++it) {
      const int r_k0 = (it * 8 + warp) * 16 + 2 * t;
      uint4 wv0, wv1, wv2, wv3;
      if (it < kDownPre) {
        wv0 = wv_pre[it][0];
        wv1 = wv_pre[it][1];
        wv2 = wv_pre[it][2];
        wv3 = wv_pre[it][3];
      } else {
        const __nv_bfloat16* base = w_down + static_cast<int64_t>(k0 + r_k0) * kRank + col0;
        wv0 = __ldcg(reinterpret_cast<const uint4*>(base));
        wv1 = __ldcg(reinterpret_cast<const uint4*>(base + kRank));
        wv2 = __ldcg(reinterpret_cast<const uint4*>(base + 8 * kRank));
        wv3 = __ldcg(reinterpret_cast<const uint4*>(base + 9 * kRank));
      }
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&xs[g][r_k0]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&xs[g][r_k0 + 8]);
#pragma unroll
      for (int mma_j = 0; mma_j < 4; ++mma_j) {
        const uint32_t v0 = (&wv0.x)[mma_j];
        const uint32_t v1 = (&wv1.x)[mma_j];
        const uint32_t v2 = (&wv2.x)[mma_j];
        const uint32_t v3 = (&wv3.x)[mma_j];
        const uint32_t a[4] = {__byte_perm(v0, v1, 0x5410), __byte_perm(v0, v1, 0x7632),
                               __byte_perm(v2, v3, 0x5410), __byte_perm(v2, v3, 0x7632)};
        HcMma16816Bf16(acc[mma_j], a, b0, b1);
      }
    }
    __syncthreads();
    float (*red)[kRows][64] = reinterpret_cast<float (*)[kRows][64]>(xs);
#pragma unroll
    for (int mma_j = 0; mma_j < 4; ++mma_j) {
      const int c_local = g * 8 + 2 * mma_j;
      red[warp][2 * t][c_local] = acc[mma_j][0];
      red[warp][2 * t + 1][c_local] = acc[mma_j][1];
      red[warp][2 * t][c_local + 1] = acc[mma_j][2];
      red[warp][2 * t + 1][c_local + 1] = acc[mma_j][3];
    }
    __syncthreads();
    const int r_out = warp;
    const int c_out = lane * 2;
    float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      v0 += red[q][r_out][c_out];
      v1 += red[q][r_out][c_out + 1];
    }
    *reinterpret_cast<float2*>(partial + (r_out * 8 + s) * p.partial_stride + j * 64 + c_out) =
        make_float2(v0, v1);
  } else {
    const __nv_bfloat16* wi = reinterpret_cast<const __nv_bfloat16*>(wsm_inj);
    float a[kRows][kBranches] = {};
#pragma unroll
    for (int i = 0; i < kInjectIters; ++i) {
      const int k = tid + kThreads * i;
      float wf[kBranches];
#pragma unroll
      for (int m = 0; m < kBranches; ++m) wf[m] = to_float<__nv_bfloat16>(wi[k * kBranches + m]);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float xv = BitsToFloat<__nv_bfloat16>(xs[r][k]);
#pragma unroll
        for (int m = 0; m < kBranches; ++m) a[r][m] = fmaf(xv, wf[m], a[r][m]);
      }
    }
    __syncthreads();
    float (*red)[kRows][kBranches] = reinterpret_cast<float (*)[kRows][kBranches]>(wsm_inj);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int m = 0; m < kBranches; ++m) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a[r][m] += __shfl_xor_sync(0xffffffffu, a[r][m], off);
        if (lane == 0) red[warp][r][m] = a[r][m];
      }
    }
    __syncthreads();
    if (tid < kBranches * kRows) {
      const int r = tid / kBranches;
      const int b = tid % kBranches;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[q][r][b];
      partial[(r * 8 + s) * p.partial_stride + kRank + b] = v;
    }
  }
}

template <int kHidden, int kRank>
__global__ void __launch_bounds__(kThreads, 2)
    HcUpPreTc8Kernel(const __nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ norm_w,
                     const __nv_bfloat16* __restrict__ w_up, const float* __restrict__ partial,
                     const float* __restrict__ inv_rms_in, __nv_bfloat16* __restrict__ pre_out,
                     __nv_bfloat16* __restrict__ gate_out, UpParams p) {
  static_assert(IsTc8Shape<kHidden, kRank>(), "unsupported Tc8 shape");
  constexpr int kRows = 8;
  constexpr int kBranches = 4;
  constexpr int kRankIters = kRank / 64;  // 64 rank rows (4 warps x 16) per MMA step
  constexpr int kRankQuads = kRank / 4;
  constexpr int64_t K = static_cast<int64_t>(kBranches) * kHidden;
  constexpr int kUpPre = kRank == 256 ? 4 : 3;  // weight MMA steps issued before GridWait
  static_assert(kRankIters >= kUpPre, "prefetched MMA steps must exist");

  const int hb = static_cast<int>(blockIdx.x);  // 0..kHidden / 32 - 1
  const int h0 = hb * 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int ti = warp >> 2;  // 0..1
  const int wq = warp & 3;   // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int b_col = g >> 1;
  const int half_col = g & 1;
  const int col0 = b_col * kHidden + h0 + ti * 16 + half_col * 8;

  __shared__ __align__(16) float red[2][4][kRows][64];
  __shared__ __align__(16) uint16_t sf[kRows][kRank + 8];

  GridTrigger();

  uint4 wp[kUpPre][4];
  {
    const int r_k0 = wq * 16 + 2 * t;
    const __nv_bfloat16* base0 = w_up + static_cast<int64_t>(r_k0) * K + col0;
#pragma unroll
    for (int it = 0; it < kUpPre; ++it) {
      const __nv_bfloat16* base = base0 + it * 64 * K;
      wp[it][0] = __ldcg(reinterpret_cast<const uint4*>(base));
      wp[it][1] = __ldcg(reinterpret_cast<const uint4*>(base + K));
      wp[it][2] = __ldcg(reinterpret_cast<const uint4*>(base + 8 * K));
      wp[it][3] = __ldcg(reinterpret_cast<const uint4*>(base + 9 * K));
    }
  }

  const int r_ep = tid >> 6;
  const int hl_ep = (tid >> 2) & 15;
  const int b_ep = tid & 3;
  const float nw0 = to_float<__nv_bfloat16>(__ldg(norm_w + static_cast<int64_t>(b_ep) * kHidden + h0 + hl_ep));
  const float nw1 = to_float<__nv_bfloat16>(__ldg(norm_w + static_cast<int64_t>(b_ep) * kHidden + h0 + 16 + hl_ep));

  GridWait();

  for (int idx = tid; idx < kRows * kRankQuads; idx += kThreads) {
    const int r = idx / kRankQuads;
    const int cq = (idx % kRankQuads) * 4;
    float4 va = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* p_base = partial + static_cast<int64_t>(r) * 8 * p.partial_stride + cq;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float4 q = __ldcg(reinterpret_cast<const float4*>(p_base + u * p.partial_stride));
      va.x += q.x;
      va.y += q.y;
      va.z += q.z;
      va.w += q.w;
    }
    const float v[4] = {va.x, va.y, va.z, va.w};
    uint16_t b16[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float z = Rnd<__nv_bfloat16>(Rnd<__nv_bfloat16>(v[m]) * p.silu_alpha);
      b16[m] = FloatToBits<__nv_bfloat16>(z * Rnd<__nv_bfloat16>(SigmoidF32(z)));
    }
    *reinterpret_cast<uint2*>(&sf[r][cq]) =
        make_uint2(static_cast<uint32_t>(b16[0]) | (static_cast<uint32_t>(b16[1]) << 16),
                   static_cast<uint32_t>(b16[2]) | (static_cast<uint32_t>(b16[3]) << 16));
  }

  const int gt = tid - 128;
  if (hb == 0 && gt >= 0 && gt < kBranches * kRows) {
    const int r = gt / kBranches;
    const int b = gt % kBranches;
    float v = 0.0f;
    const float* p_base = partial + static_cast<int64_t>(r) * 8 * p.partial_stride + kRank + b;
#pragma unroll
    for (int sp = 0; sp < 8; ++sp) {
      v += __ldcg(p_base + sp * p.partial_stride);
    }
    const float inject = Rnd<__nv_bfloat16>(v);
    const float u = Rnd<__nv_bfloat16>(SigmoidF32(Rnd<__nv_bfloat16>(inject / p.gate_div)));
    gate_out[r * kBranches + b] = from_float<__nv_bfloat16>(u * p.gate_mul);
  }
  __syncthreads();

  float acc[4][4] = {};
#pragma unroll
  for (int it = 0; it < kRankIters; ++it) {
    const int r_k0 = (it * 4 + wq) * 16 + 2 * t;
    uint4 wv0, wv1, wv2, wv3;
    if (it < kUpPre) {
      wv0 = wp[it][0];
      wv1 = wp[it][1];
      wv2 = wp[it][2];
      wv3 = wp[it][3];
    } else {
      const __nv_bfloat16* base = w_up + static_cast<int64_t>(r_k0) * K + col0;
      wv0 = __ldcg(reinterpret_cast<const uint4*>(base));
      wv1 = __ldcg(reinterpret_cast<const uint4*>(base + K));
      wv2 = __ldcg(reinterpret_cast<const uint4*>(base + 8 * K));
      wv3 = __ldcg(reinterpret_cast<const uint4*>(base + 9 * K));
    }
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sf[g][r_k0]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sf[g][r_k0 + 8]);
#pragma unroll
    for (int mma_j = 0; mma_j < 4; ++mma_j) {
      const uint32_t v0 = (&wv0.x)[mma_j];
      const uint32_t v1 = (&wv1.x)[mma_j];
      const uint32_t v2 = (&wv2.x)[mma_j];
      const uint32_t v3 = (&wv3.x)[mma_j];
      const uint32_t a[4] = {__byte_perm(v0, v1, 0x5410), __byte_perm(v0, v1, 0x7632),
                             __byte_perm(v2, v3, 0x5410), __byte_perm(v2, v3, 0x7632)};
      HcMma16816Bf16(acc[mma_j], a, b0, b1);
    }
  }

#pragma unroll
  for (int mma_j = 0; mma_j < 4; ++mma_j) {
    const int c_local = g * 8 + 2 * mma_j;
    red[ti][wq][2 * t][c_local] = acc[mma_j][0];
    red[ti][wq][2 * t + 1][c_local] = acc[mma_j][1];
    red[ti][wq][2 * t][c_local + 1] = acc[mma_j][2];
    red[ti][wq][2 * t + 1][c_local + 1] = acc[mma_j][3];
  }
  __syncthreads();

#pragma unroll
  for (int ti_it = 0; ti_it < 2; ++ti_it) {
    const int h_col = h0 + ti_it * 16 + hl_ep;
    const float nw = ti_it == 0 ? nw0 : nw1;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int r_cur = r_ep + rh * 4;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        v += red[ti_it][q][r_cur][b_ep * 16 + hl_ep];
      }
      const float my_s = Rnd<__nv_bfloat16>(SigmoidF32(Rnd<__nv_bfloat16>(v)));
      const float xv = BitsToFloat<__nv_bfloat16>(__ldcg(reinterpret_cast<const uint16_t*>(
          streams + static_cast<int64_t>(r_cur) * K + static_cast<int64_t>(b_ep) * kHidden + h_col)));
      const float inv = __ldcg(inv_rms_in + r_cur * kBranches + b_ep);
      const float my_n = Rnd<__nv_bfloat16>(xv * inv * nw);
      float sum = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float nb = __shfl_sync(0xffffffffu, my_n, b, 4);
        const float sb = __shfl_sync(0xffffffffu, my_s, b, 4);
        sum = fmaf(nb, sb, sum);
      }
      if (b_ep == 0) {
        pre_out[static_cast<int64_t>(r_cur) * kHidden + h_col] =
            from_float<__nv_bfloat16>(sum * p.reduction_scale);
      }
    }
  }
}

template <int kHidden, int kRank>
bool IsTc8ProgrammaticLaunchAvailable() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
  static thread_local int cached_device = -1;
  static thread_local bool cached_available = false;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (device != cached_device) {
    int driver_version = 0;
    int sm_major = 0;
    bool available = cudaDriverGetVersion(&driver_version) == cudaSuccess && driver_version >= 12030 &&
                     cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                     sm_major >= 9;
    auto image_has_griddepcontrol = [](auto kernel) {
      cudaFuncAttributes attributes{};
      return cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= 90 &&
             attributes.binaryVersion >= 90;
    };
    available = available && image_has_griddepcontrol(HcDownTc8Kernel<true, kHidden, kRank>) &&
                image_has_griddepcontrol(HcDownTc8Kernel<false, kHidden, kRank>) &&
                image_has_griddepcontrol(HcUpPreTc8Kernel<kHidden, kRank>);
    (void)cudaGetLastError();
    cached_device = device;
    cached_available = available;
  }
  return cached_available;
#else
  return false;
#endif
}

template <int kHidden, int kRank>
Status LaunchFusedTc8(bool use_pdl, cudaStream_t stream,
                      const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors,
                      float* partial, float* inv_rms, const DownParams& down, const UpParams& up) {
  static const bool carveout_set = []() {
    (void)cudaFuncSetAttribute(HcDownTc8Kernel<true, kHidden, kRank>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(HcDownTc8Kernel<false, kHidden, kRank>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(HcUpPreTc8Kernel<kHidden, kRank>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
    return true;
  }();
  (void)carveout_set;
  use_pdl = use_pdl && IsTc8ProgrammaticLaunchAvailable<kHidden, kRank>();
  const dim3 down_grid(kRank / 64 + 1, 8, 1);
  const dim3 up_grid(kHidden / 32, 1, 1);
  if (tensors.prev_block_output != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
        use_pdl, HcDownTc8Kernel<true, kHidden, kRank>, down_grid, dim3(kThreads), stream, tensors.streams,
        tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, tensors.down_weight,
        tensors.inject_weight, tensors.streams_out, partial, inv_rms, down));
  } else {
    ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
        use_pdl, HcDownTc8Kernel<false, kHidden, kRank>, down_grid, dim3(kThreads), stream, tensors.streams,
        static_cast<const __nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr), tensors.norm_scale,
        tensors.down_weight, tensors.inject_weight, static_cast<__nv_bfloat16*>(nullptr), partial, inv_rms, down));
  }
  const __nv_bfloat16* up_streams = tensors.prev_block_output != nullptr ? tensors.streams_out : tensors.streams;
  return LaunchWithProgrammaticSerialization(use_pdl, HcUpPreTc8Kernel<kHidden, kRank>, up_grid, dim3(kThreads),
                                             stream, up_streams, tensors.norm_scale, tensors.up_weight,
                                             static_cast<const float*>(partial),
                                             static_cast<const float*>(inv_rms), tensors.pre_output,
                                             tensors.post_gate, up);
}

// Non-cluster single-wave Tensor-Core (m16n8k16) + 8-bit hc8 fused kernels for rows=8, branches=4 (BF16) supporting
// both (2560, 320) and (2048, 256) on SM 8.0+ / consumer Blackwell SM 12.0 & SM 12.1 (where cluster size > 1 is not
// supported). Halves down/up weight DRAM traffic compared to BF16 Tc8 kernels with full 32B coalesced sector loads.
template <bool kPost, int kHidden, int kRank>
__global__ void __launch_bounds__(kThreads, 2)
    HcDownTc8Hc8Kernel(const __nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ prev_out,
                       const __nv_bfloat16* __restrict__ prev_gate, const __nv_bfloat16* __restrict__ norm_w,
                       const int8_t* __restrict__ w_down_q8, const half* __restrict__ w_down_scale,
                       const __nv_bfloat16* __restrict__ w_inject, __nv_bfloat16* __restrict__ streams_out,
                       float* __restrict__ partial, float* __restrict__ inv_rms_out, DownParams p) {
  static_assert(IsTc8Shape<kHidden, kRank>(), "unsupported Tc8Hc8 shape");
  constexpr int kRows = 8;
  constexpr int kBranches = 4;
  constexpr int kLen = kHidden / 2;
  constexpr int kKIters = kLen / 128;  // 128 K rows (8 warps x 16) per MMA step
  constexpr int kInjectIters = kLen / kThreads;
  constexpr int kColBlock = 32;                  // 32 rank columns per CTA (4 cols/lane -> 32B full sector/row)
  constexpr int kColBlocks = kRank / kColBlock;  // blockIdx.x == kColBlocks is the inject CTA
  constexpr int kDownPre = 2;
  constexpr int64_t K = static_cast<int64_t>(kBranches) * kHidden;

  const int j = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int c = s >> 1;
  const int piece = s & 1;
  const int h0 = piece * kLen;
  const int64_t k0 = static_cast<int64_t>(c) * kHidden + h0;
  const bool is_inject = (j == kColBlocks);
  const int col0 = j * kColBlock + g * 4;

  __shared__ __align__(16) uint16_t xs[kRows][kLen + 8];
  __shared__ __align__(16) uint4 wsm_inj[kLen * kBranches / 8];
  __shared__ float sq_red[8][kRows];
  static_assert(sizeof(xs) >= sizeof(float) * 8 * kRows * kColBlock, "xs is reused for the MMA reduction");

  GridTrigger();

  auto load_q = [](const int8_t* q) { return make_uint2(__ldcg(reinterpret_cast<const unsigned int*>(q)), 0u); };
  auto load_sc = [&](int64_t row) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(w_down_scale + (row >> 5) * kRank + col0));
    return make_uint4(v.x, v.y, 0u, 0u);
  };

  uint2 qp_pre[kDownPre][4] = {};
  uint4 sc_pre[kDownPre] = {};
  if (!is_inject) {
    const int r_k0 = warp * 16 + 2 * t;
#pragma unroll
    for (int it = 0; it < kDownPre; ++it) {
      const int64_t row_abs = k0 + r_k0 + it * 128;
      const int8_t* qb = w_down_q8 + row_abs * kRank + col0;
      sc_pre[it] = load_sc(row_abs);
      qp_pre[it][0] = load_q(qb);
      qp_pre[it][1] = load_q(qb + kRank);
      qp_pre[it][2] = load_q(qb + 8 * kRank);
      qp_pre[it][3] = load_q(qb + 9 * kRank);
    }
    // The weights of the later iterations are only requested for the L2 cache. A 128-byte line holds a row of four
    // CTAs.
    if ((j & 3) == 0) {
      for (int row = kDownPre * 128 + tid; row < kLen; row += kThreads) {
        PrefetchL2(w_down_q8 + (k0 + row) * kRank + j * kColBlock);
        if ((row & 31) == 0) PrefetchL2(w_down_scale + ((k0 + row) >> 5) * kRank + j * kColBlock);
        if ((row & 31) == 1) PrefetchL2(w_down_scale + ((k0 + row) >> 5) * kRank + j * kColBlock + 64);
      }
    }
  } else {
    for (int q = tid; q < kLen * kBranches / 8; q += kThreads) {
      CpAsync16(&wsm_inj[q], w_inject + k0 * kBranches + q * 8);
    }
  }
  CpCommit();

  const bool norm_active = tid * 8 < kLen;
  uint4 wv = make_uint4(0u, 0u, 0u, 0u);
  if (norm_active) wv = *reinterpret_cast<const uint4*>(norm_w + k0 + tid * 8);

  GridWait();

  constexpr int nvec = kHidden / 8;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    uint4 sv[2];
    uint4 bv[2];
    float gate_c = 0.0f;
    const uint4* sp = reinterpret_cast<const uint4*>(streams + static_cast<int64_t>(r) * K + static_cast<int64_t>(c) * kHidden);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int qi = tid + kThreads * i;
      sv[i] = qi < nvec ? __ldcg(sp + qi) : make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (kPost) {
      gate_c = BitsToFloat<__nv_bfloat16>(__ldcg(reinterpret_cast<const uint16_t*>(prev_gate + r * kBranches + c)));
      const uint4* bp = reinterpret_cast<const uint4*>(prev_out + static_cast<int64_t>(r) * kHidden);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int qi = tid + kThreads * i;
        bv[i] = qi < nvec ? __ldcg(bp + qi) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int qi = tid + kThreads * i;
      if (qi < nvec) {
        const int h = qi * 8;
        float v[8];
        Unpack8<__nv_bfloat16>(sv[i], v);
        if constexpr (kPost) {
          float b[8];
          Unpack8<__nv_bfloat16>(bv[i], b);
#pragma unroll
          for (int m = 0; m < 8; ++m) v[m] = Rnd<__nv_bfloat16>(fmaf(gate_c, b[m], v[m]));
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) sum_sq += v[m] * v[m];
        if (h >= h0 && h < h0 + kLen) {
          const uint4 packed = Pack8<__nv_bfloat16>(v);
          *reinterpret_cast<uint4*>(&xs[r][h - h0]) = packed;
          if constexpr (kPost) {
            if (j == 0) {
              *reinterpret_cast<uint4*>(streams_out + static_cast<int64_t>(r) * K + static_cast<int64_t>(c) * kHidden + h) =
                  packed;
            }
          }
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    if (lane == 0) sq_red[warp][r] = sum_sq;
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += sq_red[w][r];
    const float inv_rms = rsqrtf(total / static_cast<float>(kHidden) + p.epsilon);
    if (j == 0 && piece == 0 && tid == 0) {
      inv_rms_out[r * kBranches + c] = inv_rms;
    }
    if (norm_active) {
      float x[8], w[8];
      Unpack8<__nv_bfloat16>(*reinterpret_cast<const uint4*>(&xs[r][tid * 8]), x);
      Unpack8<__nv_bfloat16>(wv, w);
#pragma unroll
      for (int m = 0; m < 8; ++m) x[m] = x[m] * inv_rms * w[m];
      *reinterpret_cast<uint4*>(&xs[r][tid * 8]) = Pack8<__nv_bfloat16>(x);
    }
  }
  CpWaitAll();
  __syncthreads();

  if (!is_inject) {
    // 2-deep register software pipeline: qp_pre[0..1] were issued before GridWait(); while consuming iteration `it`,
    // prefetch iteration `it + 2` so DRAM latency is hidden with minimal register pressure.
    float acc[2][4] = {};
#pragma unroll
    for (int it = 0; it < kKIters; ++it) {
      const int cur = it & 1;
      const uint2 q0 = qp_pre[cur][0];
      const uint2 q1 = qp_pre[cur][1];
      const uint2 q2 = qp_pre[cur][2];
      const uint2 q3 = qp_pre[cur][3];
      const uint4 scu = sc_pre[cur];
      if (it + 2 < kKIters) {
        const int64_t next_row = k0 + ((it + 2) * 8 + warp) * 16 + 2 * t;
        const int8_t* qb = w_down_q8 + next_row * kRank + col0;
        sc_pre[cur] = load_sc(next_row);
        qp_pre[cur][0] = load_q(qb);
        qp_pre[cur][1] = load_q(qb + kRank);
        qp_pre[cur][2] = load_q(qb + 8 * kRank);
        qp_pre[cur][3] = load_q(qb + 9 * kRank);
      }
      const int r_k0 = (it * 8 + warp) * 16 + 2 * t;
      float sc[8];
      UnpackHc8Scales8(scu, sc);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&xs[g][r_k0]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&xs[g][r_k0 + 8]);
#pragma unroll
      for (int mma_j = 0; mma_j < 2; ++mma_j) {
        uint32_t a[4];
        BuildHc8MmaTileA(q0, q1, q2, q3, sc, mma_j, a);
        HcMma16816Bf16(acc[mma_j], a, b0, b1);
      }
    }
    __syncthreads();
    float (*red)[kRows][kColBlock] = reinterpret_cast<float (*)[kRows][kColBlock]>(xs);
#pragma unroll
    for (int mma_j = 0; mma_j < 2; ++mma_j) {
      const int c_local = g * 4 + 2 * mma_j;
      red[warp][2 * t][c_local] = acc[mma_j][0];
      red[warp][2 * t + 1][c_local] = acc[mma_j][1];
      red[warp][2 * t][c_local + 1] = acc[mma_j][2];
      red[warp][2 * t + 1][c_local + 1] = acc[mma_j][3];
    }
    __syncthreads();
    const int r_out = warp;
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) v += red[q][r_out][lane];
    partial[(r_out * 8 + s) * p.partial_stride + j * kColBlock + lane] = v;
  } else {
    const __nv_bfloat16* wi = reinterpret_cast<const __nv_bfloat16*>(wsm_inj);
    float a[kRows][kBranches] = {};
#pragma unroll
    for (int i = 0; i < kInjectIters; ++i) {
      const int k = tid + kThreads * i;
      float wf[kBranches];
#pragma unroll
      for (int m = 0; m < kBranches; ++m) wf[m] = to_float<__nv_bfloat16>(wi[k * kBranches + m]);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float xv = BitsToFloat<__nv_bfloat16>(xs[r][k]);
#pragma unroll
        for (int m = 0; m < kBranches; ++m) a[r][m] = fmaf(xv, wf[m], a[r][m]);
      }
    }
    __syncthreads();
    float (*red)[kRows][kBranches] = reinterpret_cast<float (*)[kRows][kBranches]>(wsm_inj);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int m = 0; m < kBranches; ++m) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a[r][m] += __shfl_xor_sync(0xffffffffu, a[r][m], off);
        if (lane == 0) red[warp][r][m] = a[r][m];
      }
    }
    __syncthreads();
    if (tid < kBranches * kRows) {
      const int r = tid / kBranches;
      const int b = tid % kBranches;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[q][r][b];
      partial[(r * 8 + s) * p.partial_stride + kRank + b] = v;
    }
  }
}

template <int kHidden, int kRank>
__global__ void __launch_bounds__(kThreads, 2)
    HcUpPreTc8Hc8Kernel(const __nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ norm_w,
                        const int8_t* __restrict__ w_up_q8, const half* __restrict__ w_up_scale,
                        const float* __restrict__ partial, const float* __restrict__ inv_rms_in,
                        __nv_bfloat16* __restrict__ pre_out, __nv_bfloat16* __restrict__ gate_out, UpParams p) {
  static_assert(IsTc8Shape<kHidden, kRank>(), "unsupported Tc8Hc8 shape");
  constexpr int kRows = 8;
  constexpr int kBranches = 4;
  constexpr int kRankIters = kRank / 64;
  constexpr int kRankQuads = kRank / 4;
  constexpr int64_t K = static_cast<int64_t>(kBranches) * kHidden;
  constexpr int kUpPre = kRank == 256 ? 4 : 3;

  const int hb = static_cast<int>(blockIdx.x);
  const int h0 = hb * 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int ti = warp >> 2;
  const int wq = warp & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  // Map each warp to 2 branches x 32 contiguous columns (4 lanes x 8B = 32B full memory sector for w_up_q8,
  // 4 lanes x 16B = 64B = two 32B sectors for w_up_scale) matching red_ti = b_ep >> 1 in the epilogue.
  const int b_col = ti * 2 + (g >> 2);
  const int q_col = g & 3;
  const int col0 = b_col * kHidden + h0 + q_col * 8;

  __shared__ __align__(16) float red[2][4][kRows][64];
  __shared__ __align__(16) uint16_t sf[kRows][kRank + 8];

  GridTrigger();

  uint2 qp[kUpPre][4];
  uint4 sc_pre[kUpPre];
  {
    const int r_k0 = wq * 16 + 2 * t;
#pragma unroll
    for (int it = 0; it < kUpPre; ++it) {
      const int row_abs = r_k0 + it * 64;
      const int8_t* qb = w_up_q8 + static_cast<int64_t>(row_abs) * K + col0;
      sc_pre[it] = __ldg(reinterpret_cast<const uint4*>(w_up_scale + static_cast<int64_t>(row_abs >> 5) * K + col0));
      qp[it][0] = __ldcg(reinterpret_cast<const uint2*>(qb));
      qp[it][1] = __ldcg(reinterpret_cast<const uint2*>(qb + K));
      qp[it][2] = __ldcg(reinterpret_cast<const uint2*>(qb + 8 * K));
      qp[it][3] = __ldcg(reinterpret_cast<const uint2*>(qb + 9 * K));
    }
  }

  const int r_ep = tid >> 6;
  const int hl_ep = (tid >> 2) & 15;
  const int b_ep = tid & 3;
  const float nw0 = to_float<__nv_bfloat16>(__ldg(norm_w + static_cast<int64_t>(b_ep) * kHidden + h0 + hl_ep));
  const float nw1 = to_float<__nv_bfloat16>(__ldg(norm_w + static_cast<int64_t>(b_ep) * kHidden + h0 + 16 + hl_ep));

  GridWait();

  // Overlap epilogue streams / inv_rms loads with the partial reduction and MMA loop.
  float ep_x[2][2];
  float ep_inv[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int r_cur = r_ep + rh * 4;
    ep_inv[rh] = __ldcg(inv_rms_in + r_cur * kBranches + b_ep);
#pragma unroll
    for (int ti_it = 0; ti_it < 2; ++ti_it) {
      ep_x[ti_it][rh] = BitsToFloat<__nv_bfloat16>(__ldcg(reinterpret_cast<const uint16_t*>(
          streams + static_cast<int64_t>(r_cur) * K + static_cast<int64_t>(b_ep) * kHidden + h0 + ti_it * 16 + hl_ep)));
    }
  }

  for (int idx = tid; idx < kRows * kRankQuads; idx += kThreads) {
    const int r = idx / kRankQuads;
    const int cq = (idx % kRankQuads) * 4;
    float4 va = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* p_base = partial + static_cast<int64_t>(r) * 8 * p.partial_stride + cq;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float4 q = __ldcg(reinterpret_cast<const float4*>(p_base + u * p.partial_stride));
      va.x += q.x;
      va.y += q.y;
      va.z += q.z;
      va.w += q.w;
    }
    const float v[4] = {va.x, va.y, va.z, va.w};
    uint16_t b16[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float z = Rnd<__nv_bfloat16>(Rnd<__nv_bfloat16>(v[m]) * p.silu_alpha);
      b16[m] = FloatToBits<__nv_bfloat16>(z * Rnd<__nv_bfloat16>(SigmoidF32(z)));
    }
    *reinterpret_cast<uint2*>(&sf[r][cq]) =
        make_uint2(static_cast<uint32_t>(b16[0]) | (static_cast<uint32_t>(b16[1]) << 16),
                   static_cast<uint32_t>(b16[2]) | (static_cast<uint32_t>(b16[3]) << 16));
  }

  const int gt = tid - 128;
  if (hb == 0 && gt >= 0 && gt < kBranches * kRows) {
    const int r = gt / kBranches;
    const int b = gt % kBranches;
    float v = 0.0f;
    const float* p_base = partial + static_cast<int64_t>(r) * 8 * p.partial_stride + kRank + b;
#pragma unroll
    for (int sp = 0; sp < 8; ++sp) {
      v += __ldcg(p_base + sp * p.partial_stride);
    }
    const float inject = Rnd<__nv_bfloat16>(v);
    const float u = Rnd<__nv_bfloat16>(SigmoidF32(Rnd<__nv_bfloat16>(inject / p.gate_div)));
    gate_out[r * kBranches + b] = from_float<__nv_bfloat16>(u * p.gate_mul);
  }
  __syncthreads();

  float acc[4][4] = {};
#pragma unroll
  for (int it = 0; it < kRankIters; ++it) {
    const int r_k0 = (it * 4 + wq) * 16 + 2 * t;
    uint2 q0, q1, q2, q3;
    uint4 scu;
    if (it < kUpPre) {
      q0 = qp[it][0];
      q1 = qp[it][1];
      q2 = qp[it][2];
      q3 = qp[it][3];
      scu = sc_pre[it];
    } else {
      const int8_t* qb = w_up_q8 + static_cast<int64_t>(r_k0) * K + col0;
      scu = __ldg(reinterpret_cast<const uint4*>(w_up_scale + static_cast<int64_t>(r_k0 >> 5) * K + col0));
      q0 = __ldcg(reinterpret_cast<const uint2*>(qb));
      q1 = __ldcg(reinterpret_cast<const uint2*>(qb + K));
      q2 = __ldcg(reinterpret_cast<const uint2*>(qb + 8 * K));
      q3 = __ldcg(reinterpret_cast<const uint2*>(qb + 9 * K));
    }
    float sc[8];
    UnpackHc8Scales8(scu, sc);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sf[g][r_k0]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sf[g][r_k0 + 8]);
#pragma unroll
    for (int mma_j = 0; mma_j < 4; ++mma_j) {
      uint32_t a[4];
      BuildHc8MmaTileA(q0, q1, q2, q3, sc, mma_j, a);
      HcMma16816Bf16(acc[mma_j], a, b0, b1);
    }
  }

#pragma unroll
  for (int mma_j = 0; mma_j < 4; ++mma_j) {
    const int c_local = g * 8 + 2 * mma_j;
    red[ti][wq][2 * t][c_local] = acc[mma_j][0];
    red[ti][wq][2 * t + 1][c_local] = acc[mma_j][1];
    red[ti][wq][2 * t][c_local + 1] = acc[mma_j][2];
    red[ti][wq][2 * t + 1][c_local + 1] = acc[mma_j][3];
  }
  __syncthreads();

#pragma unroll
  for (int ti_it = 0; ti_it < 2; ++ti_it) {
    const int h_col = h0 + ti_it * 16 + hl_ep;
    const float nw = ti_it == 0 ? nw0 : nw1;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int r_cur = r_ep + rh * 4;
      const int red_ti = b_ep >> 1;
      const int red_col = (b_ep & 1) * 32 + ti_it * 16 + hl_ep;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) v += red[red_ti][q][r_cur][red_col];
      const float my_s = Rnd<__nv_bfloat16>(SigmoidF32(Rnd<__nv_bfloat16>(v)));
      const float xv = ep_x[ti_it][rh];
      const float inv = ep_inv[rh];
      const float my_n = Rnd<__nv_bfloat16>(xv * inv * nw);
      float sum = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float nb = __shfl_sync(0xffffffffu, my_n, b, 4);
        const float sb = __shfl_sync(0xffffffffu, my_s, b, 4);
        sum = fmaf(nb, sb, sum);
      }
      if (b_ep == 0) {
        pre_out[static_cast<int64_t>(r_cur) * kHidden + h_col] = from_float<__nv_bfloat16>(sum * p.reduction_scale);
      }
    }
  }
}

template <int kHidden, int kRank>
bool IsTc8Hc8ProgrammaticLaunchAvailable() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
  static thread_local int cached_device = -1;
  static thread_local bool cached_available = false;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (device != cached_device) {
    int driver_version = 0;
    int sm_major = 0;
    bool available = cudaDriverGetVersion(&driver_version) == cudaSuccess && driver_version >= 12030 &&
                     cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                     sm_major >= 9;
    auto image_has_griddepcontrol = [](auto kernel) {
      cudaFuncAttributes attributes{};
      return cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= 90 &&
             attributes.binaryVersion >= 90;
    };
    available = available && image_has_griddepcontrol(HcDownTc8Hc8Kernel<true, kHidden, kRank>) &&
                image_has_griddepcontrol(HcDownTc8Hc8Kernel<false, kHidden, kRank>) &&
                image_has_griddepcontrol(HcUpPreTc8Hc8Kernel<kHidden, kRank>);
    (void)cudaGetLastError();
    cached_device = device;
    cached_available = available;
  }
  return cached_available;
#else
  return false;
#endif
}

template <int kHidden, int kRank>
Status LaunchFusedTc8Hc8(bool use_pdl, cudaStream_t stream,
                         const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors,
                         float* partial, float* inv_rms, const DownParams& down, const UpParams& up) {
  static const bool carveout_set = []() {
    (void)cudaFuncSetAttribute(HcDownTc8Hc8Kernel<true, kHidden, kRank>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(HcDownTc8Hc8Kernel<false, kHidden, kRank>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(HcUpPreTc8Hc8Kernel<kHidden, kRank>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
    return true;
  }();
  (void)carveout_set;
  use_pdl = use_pdl && IsTc8Hc8ProgrammaticLaunchAvailable<kHidden, kRank>();
  const dim3 down_grid(kRank / 32 + 1, 8, 1);
  const dim3 up_grid(kHidden / 32, 1, 1);
  const auto* down_sc = static_cast<const half*>(tensors.down_scale_f16);
  const auto* up_sc = static_cast<const half*>(tensors.up_scale_f16);
  if (tensors.prev_block_output != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
        use_pdl, HcDownTc8Hc8Kernel<true, kHidden, kRank>, down_grid, dim3(kThreads), stream, tensors.streams,
        tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, tensors.down_q8, down_sc,
        tensors.inject_weight, tensors.streams_out, partial, inv_rms, down));
  } else {
    ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
        use_pdl, HcDownTc8Hc8Kernel<false, kHidden, kRank>, down_grid, dim3(kThreads), stream, tensors.streams,
        static_cast<const __nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr), tensors.norm_scale,
        tensors.down_q8, down_sc, tensors.inject_weight, static_cast<__nv_bfloat16*>(nullptr), partial, inv_rms, down));
  }
  const __nv_bfloat16* up_streams = tensors.prev_block_output != nullptr ? tensors.streams_out : tensors.streams;
  return LaunchWithProgrammaticSerialization(use_pdl, HcUpPreTc8Hc8Kernel<kHidden, kRank>, up_grid,
                                             dim3(kThreads), stream, up_streams, tensors.norm_scale,
                                             tensors.up_q8, up_sc, static_cast<const float*>(partial),
                                             static_cast<const float*>(inv_rms), tensors.pre_output,
                                             tensors.post_gate, up);
}

// Split hc8 kernels for rows = 8, branches = 4 (BF16) on SM 8.x, which has no thread block clusters. The time of the Tc8Hc8
// kernels there is the L2 traffic of an SM: every down block reads a whole branch of the streams and of the previous block
// output to normalize half of it, and every up block reads the partial sums of all K slices. Here a down block reads only its
// slice (a quarter of a branch): the RMS of the branch is a factor of the whole slice, so it is applied to the partial sums.
// A small kernel then adds the slices once and writes the activated input of the up kernel.
constexpr int kSplitPieces = 4;
constexpr int kSplitSlices = 4 * kSplitPieces;

constexpr int HcSplitPartialStride(int rank) { return (rank + 4 + 3) / 4 * 4; }

// Scratch in floats: partial sums [8][slices][stride], squared sums [8][slices], activated input [8][rank] (BF16) and
// inverse RMS [8][4].
constexpr size_t HcSplitScratchElements(int rank) {
  return static_cast<size_t>(8) * kSplitSlices * (HcSplitPartialStride(rank) + 1) + 8 * rank / 2 + 32;
}

template <bool kPost, int kHidden, int kRank>
__global__ void __launch_bounds__(kThreads, 2)
    HcDownSplitKernel(const __nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ prev_out,
                      const __nv_bfloat16* __restrict__ prev_gate, const __nv_bfloat16* __restrict__ norm_w,
                      const int8_t* __restrict__ w_down_q8, const half* __restrict__ w_down_scale,
                      const __nv_bfloat16* __restrict__ w_inject, __nv_bfloat16* __restrict__ streams_out,
                      float* __restrict__ partial, float* __restrict__ sum_sq_out) {
  constexpr int kRows = 8;
  constexpr int kBranches = 4;
  constexpr int kLen = kHidden / kSplitPieces;
  constexpr int kVecs = kLen / 8;
  constexpr int kRowGroups = kThreads / kVecs;  // rows that one pass of the block covers
  constexpr int kItems = kRows / kRowGroups;    // 16-byte vectors per thread
  constexpr int kKIters = kLen / 128;           // 128 K rows (8 warps x 16) per MMA step
  constexpr int kColBlock = 32;
  constexpr int kColBlocks = kRank / kColBlock;  // blockIdx.x == kColBlocks computes the inject columns
  constexpr int kStride = HcSplitPartialStride(kRank);
  constexpr int64_t K = static_cast<int64_t>(kBranches) * kHidden;
  static_assert(kLen % 128 == 0 && kVecs >= 32 && kThreads % kVecs == 0 && kRows % kRowGroups == 0, "unsupported slice");
  static_assert(kLen * kBranches / 8 <= kThreads, "one inject vector per thread");

  const int j = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int c = s / kSplitPieces;
  const int h0 = (s % kSplitPieces) * kLen;
  const int64_t k0 = static_cast<int64_t>(c) * kHidden + h0;
  const bool is_inject = j == kColBlocks;
  const int col0 = j * kColBlock + g * 4;
  const int vec = tid % kVecs;
  const int row0 = tid / kVecs;

  __shared__ __align__(16) uint16_t xs[kRows][kLen + 8];
  __shared__ float red[8][kRows][kColBlock];

  // All constants of the block are in flight before the activations.
  uint32_t q[kKIters][4] = {};
  uint2 sc_bits[kKIters] = {};
  uint4 inject_bits = make_uint4(0u, 0u, 0u, 0u);
  const bool has_inject = is_inject && tid < kLen * kBranches / 8;
  if (!is_inject) {
#pragma unroll
    for (int it = 0; it < kKIters; ++it) {
      const int64_t row = k0 + it * 128 + warp * 16 + 2 * t;
      const int8_t* qb = w_down_q8 + row * kRank + col0;
      sc_bits[it] = __ldg(reinterpret_cast<const uint2*>(w_down_scale + (row >> 5) * kRank + col0));
      q[it][0] = __ldcg(reinterpret_cast<const uint32_t*>(qb));
      q[it][1] = __ldcg(reinterpret_cast<const uint32_t*>(qb + kRank));
      q[it][2] = __ldcg(reinterpret_cast<const uint32_t*>(qb + 8 * kRank));
      q[it][3] = __ldcg(reinterpret_cast<const uint32_t*>(qb + 9 * kRank));
    }
  } else if (has_inject) {
    inject_bits = __ldg(reinterpret_cast<const uint4*>(w_inject + k0 * kBranches) + tid);
  }
  const uint4 norm_bits = __ldg(reinterpret_cast<const uint4*>(norm_w + k0) + vec);

  uint4 sv[kItems], bv[kItems];
  float gate[kItems];
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    const int r = row0 + i * kRowGroups;
    sv[i] = __ldcg(reinterpret_cast<const uint4*>(streams + static_cast<int64_t>(r) * K + k0) + vec);
    if constexpr (kPost) {
      bv[i] = __ldcg(reinterpret_cast<const uint4*>(prev_out + static_cast<int64_t>(r) * kHidden + h0) + vec);
      gate[i] = BitsToFloat<__nv_bfloat16>(__ldcg(reinterpret_cast<const uint16_t*>(prev_gate + r * kBranches + c)));
    }
  }
  float nw[8];
  Unpack8<__nv_bfloat16>(norm_bits, nw);
  float sq[kItems];
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    const int r = row0 + i * kRowGroups;
    float v[8];
    uint4 packed = sv[i];
    Unpack8<__nv_bfloat16>(sv[i], v);
    if constexpr (kPost) {
      float b[8];
      Unpack8<__nv_bfloat16>(bv[i], b);
#pragma unroll
      for (int m = 0; m < 8; ++m) v[m] = fmaf(gate[i], b[m], v[m]);
      packed.x = RndPairBf16(v[0], v[1]);
      packed.y = RndPairBf16(v[2], v[3]);
      packed.z = RndPairBf16(v[4], v[5]);
      packed.w = RndPairBf16(v[6], v[7]);
      if (j == 0) *(reinterpret_cast<uint4*>(streams_out + static_cast<int64_t>(r) * K + k0) + vec) = packed;
    }
    float sum = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      sum = fmaf(v[m], v[m], sum);
      v[m] *= nw[m];
    }
    sq[i] = sum;
    *reinterpret_cast<uint4*>(&xs[r][vec * 8]) = Pack8<__nv_bfloat16>(v);
  }
  if (j == 0) {
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], off);
      if (lane == 0) red[vec >> 5][row0 + i * kRowGroups][0] = sq[i];
    }
  }
  __syncthreads();
  if (j == 0) {
    if (tid < kRows) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kVecs / 32; ++w) sum += red[w][tid][0];
      sum_sq_out[tid * kSplitSlices + s] = sum;
    }
    __syncthreads();
  }

  if (!is_inject) {
    float acc[2][4] = {};
#pragma unroll
    for (int it = 0; it < kKIters; ++it) {
      const float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sc_bits[it].x));
      const float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sc_bits[it].y));
      const float sc[8] = {s01.x, s01.y, s23.x, s23.y, 0.0f, 0.0f, 0.0f, 0.0f};
      const int k = it * 128 + warp * 16 + 2 * t;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&xs[g][k]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&xs[g][k + 8]);
#pragma unroll
      for (int mma = 0; mma < 2; ++mma) {
        uint32_t a[4];
        BuildHc8MmaTileA(make_uint2(q[it][0], 0u), make_uint2(q[it][1], 0u), make_uint2(q[it][2], 0u),
                         make_uint2(q[it][3], 0u), sc, mma, a);
        HcMma16816Bf16(acc[mma], a, b0, b1);
      }
    }
#pragma unroll
    for (int mma = 0; mma < 2; ++mma) {
      const int col = g * 4 + 2 * mma;
      red[warp][2 * t][col] = acc[mma][0];
      red[warp][2 * t + 1][col] = acc[mma][1];
      red[warp][2 * t][col + 1] = acc[mma][2];
      red[warp][2 * t + 1][col + 1] = acc[mma][3];
    }
    __syncthreads();
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[w][warp][lane];
    partial[(warp * kSplitSlices + s) * kStride + j * kColBlock + lane] = v;
  } else {
    float a[kRows][kBranches] = {};
    if (has_inject) {
      float w[8];
      Unpack8<__nv_bfloat16>(inject_bits, w);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float x0 = BitsToFloat<__nv_bfloat16>(xs[r][2 * tid]);
        const float x1 = BitsToFloat<__nv_bfloat16>(xs[r][2 * tid + 1]);
#pragma unroll
        for (int m = 0; m < kBranches; ++m) a[r][m] = fmaf(x1, w[kBranches + m], x0 * w[m]);
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int m = 0; m < kBranches; ++m) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a[r][m] += __shfl_xor_sync(0xffffffffu, a[r][m], off);
        if (lane == 0) red[warp][r][m] = a[r][m];
      }
    }
    __syncthreads();
    if (tid < kRows * kBranches) {
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) v += red[w][tid / kBranches][tid % kBranches];
      partial[(tid / kBranches * kSplitSlices + s) * kStride + kRank + tid % kBranches] = v;
    }
  }
}

// Block b < rank / 16: activated input of row 0..7, columns [16 b, 16 b + 16). The last block: gates and inverse RMS.
template <int kRank>
__global__ void __launch_bounds__(32) HcReduceSplitKernel(const float* __restrict__ partial, const float* __restrict__ sum_sq,
                                                          __nv_bfloat16* __restrict__ activated,
                                                          float* __restrict__ inv_rms_out,
                                                          __nv_bfloat16* __restrict__ gate_out, float mean_factor,
                                                          float epsilon, UpParams p) {
  constexpr int kBranches = 4;
  constexpr int kStride = HcSplitPartialStride(kRank);
  const int lane = static_cast<int>(threadIdx.x);
  const int r = lane >> 2;
  const int m4 = lane & 3;
  const bool gates = static_cast<int>(blockIdx.x) == kRank / 16;
  const int col = gates ? kRank : static_cast<int>(blockIdx.x) * 16 + m4 * 4;
  float4 part[kSplitSlices];
  float sq[kSplitSlices];
#pragma unroll
  for (int s = 0; s < kSplitSlices; ++s) {
    part[s] = __ldcg(reinterpret_cast<const float4*>(partial + (r * kSplitSlices + s) * kStride + col));
    sq[s] = __ldcg(sum_sq + r * kSplitSlices + s);
  }
  float v[4] = {};
  float my_inv = 0.0f;
#pragma unroll
  for (int c = 0; c < kBranches; ++c) {
    float total = 0.0f;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < kSplitPieces; ++i) {
      const int s = c * kSplitPieces + i;
      total += sq[s];
      sum.x += part[s].x;
      sum.y += part[s].y;
      sum.z += part[s].z;
      sum.w += part[s].w;
    }
    const float inv = rsqrtf(total * mean_factor + epsilon);
    if (c == m4) my_inv = inv;
    v[0] = fmaf(sum.x, inv, v[0]);
    v[1] = fmaf(sum.y, inv, v[1]);
    v[2] = fmaf(sum.z, inv, v[2]);
    v[3] = fmaf(sum.w, inv, v[3]);
  }
  if (gates) {
    const float inject = Rnd<__nv_bfloat16>(v[m4]);
    const float u = Rnd<__nv_bfloat16>(SigmoidF32(Rnd<__nv_bfloat16>(inject / p.gate_div)));
    gate_out[r * kBranches + m4] = from_float<__nv_bfloat16>(u * p.gate_mul);
    inv_rms_out[r * kBranches + m4] = my_inv;
    return;
  }
  uint2 bits;
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    float z0 = v[2 * m], z1 = v[2 * m + 1];
    static_cast<void>(RndPairBf16(z0, z1));
    z0 *= p.silu_alpha;
    z1 *= p.silu_alpha;
    static_cast<void>(RndPairBf16(z0, z1));
    float s0 = SigmoidF32(z0), s1 = SigmoidF32(z1);
    static_cast<void>(RndPairBf16(s0, s1));
    (m == 0 ? bits.x : bits.y) = Pack2<__nv_bfloat16>(z0 * s0, z1 * s1);
  }
  *reinterpret_cast<uint2*>(activated + r * kRank + col) = bits;
}

// Pre output of 16 features per block. Every warp multiplies its 32-wide part of the rank with the 64 up columns of these
// features (four branches); a warp then mixes the branches.
template <int kHidden, int kRank>
__global__ void __launch_bounds__(kThreads, 2)
    HcUpSplitKernel(const __nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ norm_w,
                    const int8_t* __restrict__ w_up_q8, const half* __restrict__ w_up_scale,
                    const __nv_bfloat16* __restrict__ activated, const float* __restrict__ inv_rms_in,
                    __nv_bfloat16* __restrict__ pre_out, float reduction_scale) {
  constexpr int kRows = 8;
  constexpr int kBranches = 4;
  constexpr int kRankIters = kRank / 128;  // 128 of the rank (8 warps x 16) per MMA step
  constexpr int64_t K = static_cast<int64_t>(kBranches) * kHidden;
  static_assert(kRank % 128 == 0 && kRows * kRank / 8 % kThreads == 0, "unsupported rank");

  const int h0 = static_cast<int>(blockIdx.x) * 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col0 = (g >> 1) * kHidden + h0 + (g & 1) * 8;

  __shared__ __align__(16) float red[8][kRows][64];
  __shared__ __align__(16) uint16_t sf[kRows * kRank];

  uint2 q[kRankIters][4];
  uint4 sc_bits[kRankIters];
#pragma unroll
  for (int it = 0; it < kRankIters; ++it) {
    const int row = it * 128 + warp * 16 + 2 * t;
    const int8_t* qb = w_up_q8 + static_cast<int64_t>(row) * K + col0;
    sc_bits[it] = __ldg(reinterpret_cast<const uint4*>(w_up_scale + static_cast<int64_t>(row >> 5) * K + col0));
    q[it][0] = __ldcg(reinterpret_cast<const uint2*>(qb));
    q[it][1] = __ldcg(reinterpret_cast<const uint2*>(qb + K));
    q[it][2] = __ldcg(reinterpret_cast<const uint2*>(qb + 8 * K));
    q[it][3] = __ldcg(reinterpret_cast<const uint2*>(qb + 9 * K));
  }
  // Thread (r, 2 features, branch) of the epilogue.
  const int r_ep = warp;
  const int pair_ep = lane >> 2;
  const int b_ep = lane & 3;
  const uint32_t norm_bits = __ldg(reinterpret_cast<const uint32_t*>(norm_w + static_cast<int64_t>(b_ep) * kHidden + h0) + pair_ep);
  const float inv = __ldcg(inv_rms_in + r_ep * kBranches + b_ep);
  const uint32_t x_bits = __ldcg(reinterpret_cast<const uint32_t*>(streams + static_cast<int64_t>(r_ep) * K +
                                                                   static_cast<int64_t>(b_ep) * kHidden + h0) +
                                 pair_ep);
  for (int i = tid; i < kRows * kRank / 8; i += kThreads) {
    reinterpret_cast<uint4*>(sf)[i] = __ldcg(reinterpret_cast<const uint4*>(activated) + i);
  }
  __syncthreads();

  float acc[4][4] = {};
#pragma unroll
  for (int it = 0; it < kRankIters; ++it) {
    const int k = g * kRank + it * 128 + warp * 16 + 2 * t;
    float sc[8];
    UnpackHc8Scales8(sc_bits[it], sc);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sf[k]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sf[k + 8]);
#pragma unroll
    for (int mma = 0; mma < 4; ++mma) {
      uint32_t a[4];
      BuildHc8MmaTileA(q[it][0], q[it][1], q[it][2], q[it][3], sc, mma, a);
      HcMma16816Bf16(acc[mma], a, b0, b1);
    }
  }
#pragma unroll
  for (int mma = 0; mma < 4; ++mma) {
    const int col = g * 8 + 2 * mma;
    *reinterpret_cast<float2*>(&red[warp][2 * t][col]) = make_float2(acc[mma][0], acc[mma][2]);
    *reinterpret_cast<float2*>(&red[warp][2 * t + 1][col]) = make_float2(acc[mma][1], acc[mma][3]);
  }
  __syncthreads();

  float2 v = make_float2(0.0f, 0.0f);
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float2 p = *reinterpret_cast<const float2*>(&red[w][r_ep][b_ep * 16 + pair_ep * 2]);
    v.x += p.x;
    v.y += p.y;
  }
  static_cast<void>(RndPairBf16(v.x, v.y));
  float s0 = SigmoidF32(v.x), s1 = SigmoidF32(v.y);
  static_cast<void>(RndPairBf16(s0, s1));
  float x0, x1, n0, n1;
  Unpack2<__nv_bfloat16>(x_bits, x0, x1);
  Unpack2<__nv_bfloat16>(norm_bits, n0, n1);
  x0 = x0 * inv * n0;
  x1 = x1 * inv * n1;
  static_cast<void>(RndPairBf16(x0, x1));
  float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    sum0 = fmaf(__shfl_sync(0xffffffffu, x0, b, 4), __shfl_sync(0xffffffffu, s0, b, 4), sum0);
    sum1 = fmaf(__shfl_sync(0xffffffffu, x1, b, 4), __shfl_sync(0xffffffffu, s1, b, 4), sum1);
  }
  if (b_ep == 0) {
    *(reinterpret_cast<uint32_t*>(pre_out + static_cast<int64_t>(r_ep) * kHidden + h0) + pair_ep) =
        Pack2<__nv_bfloat16>(sum0 * reduction_scale, sum1 * reduction_scale);
  }
}

// Whether the split hc8 kernels run this problem: they replace the Tc8Hc8 pair on SM 8.x (RTX 4090: 11.9 instead of 14.2 us
// with cold weights).
bool UseSplitHc8(const cudaDeviceProp& device_prop, const HyperConnectionLowRankMixConfig& config) {
  return device_prop.major == 8 && config.rows == 8 && config.branches == 4 && config.hidden == 2048 && config.rank == 256;
}

template <int kHidden, int kRank>
Status LaunchFusedSplitHc8(cudaStream_t stream, const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors,
                           float* scratch, const DownParams& down, const UpParams& up) {
  float* partial = scratch;
  float* sum_sq = partial + static_cast<size_t>(8) * kSplitSlices * HcSplitPartialStride(kRank);
  auto* activated = reinterpret_cast<__nv_bfloat16*>(sum_sq + 8 * kSplitSlices);
  float* inv_rms = reinterpret_cast<float*>(activated + 8 * kRank);
  const auto* down_scale = static_cast<const half*>(tensors.down_scale_f16);
  const bool prologue = tensors.prev_block_output != nullptr;
  const __nv_bfloat16* mixed = prologue ? tensors.streams_out : tensors.streams;
  const auto down_kernel = prologue ? HcDownSplitKernel<true, kHidden, kRank> : HcDownSplitKernel<false, kHidden, kRank>;
  down_kernel<<<dim3(kRank / 32 + 1, kSplitSlices), kThreads, 0, stream>>>(
      tensors.streams, tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, tensors.down_q8, down_scale,
      tensors.inject_weight, tensors.streams_out, partial, sum_sq);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  HcReduceSplitKernel<kRank><<<kRank / 16 + 1, 32, 0, stream>>>(partial, sum_sq, activated, inv_rms, tensors.post_gate,
                                                                1.0f / static_cast<float>(kHidden), down.epsilon, up);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  HcUpSplitKernel<kHidden, kRank><<<kHidden / 16, kThreads, 0, stream>>>(
      mixed, tensors.norm_scale, tensors.up_q8, static_cast<const half*>(tensors.up_scale_f16), activated, inv_rms,
      tensors.pre_output, up.reduction_scale);
  return CUDA_CALL(cudaGetLastError());
}
// Single-wave Tensor-Core (m16n8k16) + 8-bit hc8 fused HyperConnectionLowRankMix kernels for rows=8, branches=4,
// (hidden, rank) = (2560, 320) or (2048, 256) (BF16). Combines hc8's -50% weight DRAM traffic & VRAM footprint with
// single-wave grid=(rank/32+1, 8, 1) / grid=(hidden/32, 1, 1) m16n8k16 Tensor-Core execution. The down kernel finishes
// the K reduction across its cluster and writes the up kernel's activated bf16 input (and the post gate).
// kGrouped: the grid's z dimension runs over groups of eight rows, for the verify steps of several requests. The last group may
// have fewer rows; it repeats the last one and does not store the copies.
constexpr int kDownThreads = 256;

template <bool kPost, int kHidden = 2560, int kRank = 320, bool kGrouped = false>
__global__ void __launch_bounds__(kDownThreads, 2)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __cluster_dims__(1, 8, 1)
#endif
        HcDownHc8Tc8Kernel(const __nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ prev_out,
                           const __nv_bfloat16* __restrict__ prev_gate, const __nv_bfloat16* __restrict__ norm_w,
                           const int8_t* __restrict__ w_down_q8, const half* __restrict__ w_down_scale,
                           const __nv_bfloat16* __restrict__ w_inject, __nv_bfloat16* __restrict__ streams_out,
                           float* __restrict__ partial, float* __restrict__ inv_rms_out,
                           __nv_bfloat16* __restrict__ gate_out, DownParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  static_assert((kHidden == 2560 && kRank == 320) || (kHidden == 2048 && kRank == 256), "unsupported hc8 tc8 shape");
  constexpr int kRows = 8;
  constexpr int kBranches = 4;
  constexpr int kLen = kHidden / 2;
  constexpr int kKIters = kLen / 128;
  constexpr int kKeepVecs = kLen / 256;
  constexpr int kInjIters = kLen / kThreads;
  constexpr int kReadyIters = kHidden == 2048 ? kKIters : 3;  // MMA steps converted ahead, as registers permit
  constexpr int64_t K = static_cast<int64_t>(kBranches) * kHidden;

  constexpr int kColBlock = 32;                    // rank columns per CTA
  constexpr int kInjectBlock = kRank / kColBlock;  // blockIdx.x of the inject CTAs
  const int j = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);  // 0..7
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7: row `warp` in the row phases, K steps 8 * it + warp in the MMA
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int c = s >> 1;
  const int piece = s & 1;
  const int first_row = kGrouped ? 8 * static_cast<int>(blockIdx.z) : 0;
  const auto row_of = [&](int r) { return kGrouped ? min(first_row + r, static_cast<int>(p.rows) - 1) : r; };
  const auto is_live = [&](int r) { return !kGrouped || first_row + r < p.rows; };
  const int h0 = piece * kLen;
  const int64_t k0 = static_cast<int64_t>(c) * kHidden + h0;
  const bool is_inject = (j == kInjectBlock);
  const int col0 = j * kColBlock + g * 4;

  __shared__ __align__(16) uint16_t xs[kRows][kLen + 8];
  __shared__ __align__(16) uint4 norm_sm[kLen / 8];
  __shared__ float sq_red[8][kRows];
  __shared__ float cpart_in[8][kColBlock];
  __shared__ __align__(8) uint64_t mbar[2];  // 0: the partner piece's warp sums; 1: the eight slice partials

  if (tid == 0) {
    constexpr uint32_t kPiece0Recv = (kHidden == 2560) ? 3u : 4u;
    constexpr uint32_t kPiece1Recv = (kHidden == 2560) ? 5u : 4u;
    MbarInitExpectTx(&mbar[0], (piece == 0 ? kPiece0Recv : kPiece1Recv) * kRows * static_cast<uint32_t>(sizeof(float)));
    MbarInitExpectTx(&mbar[1], 8u * (is_inject ? kBranches : kColBlock) * static_cast<uint32_t>(sizeof(float)));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  ClusterBarrierRelaxed();

  GridTrigger();

  // Constants are loaded, and converted as far as the registers permit, before GridWait(): what follows the wait then
  // depends on the predecessor's output only.
  if (tid < kLen / 8) CpAsync16(&norm_sm[tid], norm_w + c * kHidden + h0 + tid * 8);
  CpCommit();
  uint2 qw[kKIters][4] = {};
  uint4 sw[kKIters] = {};
  auto load_step = [&](int it) {
    const int64_t row_abs = k0 + (it * 8 + warp) * 16 + 2 * t;
    const int8_t* qb = w_down_q8 + row_abs * kRank + col0;
    auto load_q = [](const int8_t* q) { return make_uint2(__ldcg(reinterpret_cast<const unsigned int*>(q)), 0u); };
    const uint2 v = __ldcg(reinterpret_cast<const uint2*>(w_down_scale + (row_abs >> 5) * kRank + col0));
    sw[it] = make_uint4(v.x, v.y, 0u, 0u);
    qw[it][0] = load_q(qb);
    qw[it][1] = load_q(qb + kRank);
    qw[it][2] = load_q(qb + 8 * kRank);
    qw[it][3] = load_q(qb + 9 * kRank);
  };
  auto convert_step = [&](int it, uint32_t (&a)[2][4]) {
    float sc[8];
    UnpackHc8Scales8(sw[it], sc);
#pragma unroll
    for (int mma_j = 0; mma_j < 2; ++mma_j) {
      BuildHc8MmaTileA(qw[it][0], qw[it][1], qw[it][2], qw[it][3], sc, mma_j, a[mma_j]);
    }
  };
  uint32_t ready[kReadyIters][2][4] = {};
  float wi[kInjIters][kBranches] = {};
  if (!is_inject) {
    load_step(0);
    load_step(1);
    if (lane == 0 && warp < 2) {
      constexpr uint32_t kPrefetchBytes = static_cast<uint32_t>((kLen - 256) * kColBlock);
      constexpr uint32_t kPrefetchScaleRows = static_cast<uint32_t>((kLen - 256) >> 5);
      if (warp == 0) {
        BulkPrefetchL2(w_down_q8 + (k0 + 256) * kRank + j * kPrefetchBytes, kPrefetchBytes);
      } else if (j == 0) {
        BulkPrefetchL2(w_down_scale + ((k0 + 256) >> 5) * kRank,
                       kPrefetchScaleRows * kRank * static_cast<uint32_t>(sizeof(half)));
      }
    }
#pragma unroll
    for (int it = 2; it < kKIters; ++it) load_step(it);
#pragma unroll
    for (int it = 0; it < kReadyIters; ++it) convert_step(it, ready[it]);
  } else {
#pragma unroll
    for (int i = 0; i < kInjIters; ++i) {
      const uint2 v = __ldcg(reinterpret_cast<const uint2*>(w_inject + (k0 + tid + kThreads * i) * kBranches));
      Unpack2<__nv_bfloat16>(v.x, wi[i][0], wi[i][1]);
      Unpack2<__nv_bfloat16>(v.y, wi[i][2], wi[i][3]);
    }
  }
  auto vec_of = [&](int k) {
    if constexpr (kHidden == 2560) {
      return piece == 0 ? (k < 5 ? 32 * k + lane : 256 + 32 * (k - 5) + lane)
                        : (k < 3 ? 160 + 32 * k + lane : 256 + 32 * (k - 3) + lane);
    } else {
      return (piece * 128) + 32 * k + lane;
    }
  };

  uint4 keep[kKeepVecs];
  {
    const int r = warp;
    const uint4* sp =
        reinterpret_cast<const uint4*>(streams + static_cast<int64_t>(row_of(r)) * K + static_cast<int64_t>(c) * kHidden);
    auto row_pass = [&](auto piece_tag) {
      constexpr int kPiece = decltype(piece_tag)::value;
      constexpr int kVec = (kHidden == 2560) ? (kPiece == 0 ? 7 : 5) : 4;
      constexpr int kUnits = (kHidden == 2560) ? (kPiece == 0 ? 5 : 3) : 4;
      auto vec_of_p = [&](int k) {
        if constexpr (kHidden == 2560) {
          return kPiece == 0 ? (k < 5 ? 32 * k + lane : 256 + 32 * (k - 5) + lane)
                             : (k < 3 ? 160 + 32 * k + lane : 256 + 32 * (k - 3) + lane);
        } else {
          return (kPiece * 128) + 32 * k + lane;
        }
      };
      uint4 sv[kVec];
      uint4 bv[kVec];
      float gate_c = 0.0f;
      const auto load_streams = [&]() {
#pragma unroll
        for (int k = 0; k < kVec; ++k) sv[k] = __ldcg(sp + vec_of_p(k));
        if constexpr (kPost) {
          gate_c = BitsToFloat<__nv_bfloat16>(__ldcg(reinterpret_cast<const uint16_t*>(prev_gate + row_of(r) * kBranches + c)));
        }
      };
      const bool early = kPost && p.prologue_is_written;
      if (early) load_streams();
      GridWait();
      if (!early) load_streams();
      if constexpr (kPost) {
        const uint4* bp = reinterpret_cast<const uint4*>(prev_out + static_cast<int64_t>(row_of(r)) * kHidden);
#pragma unroll
        for (int k = 0; k < kVec; ++k) bv[k] = __ldcg(bp + vec_of_p(k));
      }
      float part[kUnits];
#pragma unroll
      for (int u = 0; u < kUnits; ++u) part[u] = 0.0f;
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        float v[8];
        Unpack8<__nv_bfloat16>(sv[k], v);
        uint4 packed = sv[k];
        if constexpr (kPost) {
          float b[8];
          Unpack8<__nv_bfloat16>(bv[k], b);
          uint32_t words[4];
#pragma unroll
          for (int m = 0; m < 8; m += 2) {
            v[m] = fmaf(gate_c, b[m], v[m]);
            v[m + 1] = fmaf(gate_c, b[m + 1], v[m + 1]);
            words[m / 2] = RndPairBf16(v[m], v[m + 1]);
          }
          packed = make_uint4(words[0], words[1], words[2], words[3]);
        }
        const int unit = (kHidden == 2560) ? (kPiece == 0 ? (k < 5 ? k : k - 5) : (k < 3 ? k : -1)) : k;
        if (unit >= 0) {
          float sum_sq = part[unit];
#pragma unroll
          for (int m = 0; m < 8; ++m) sum_sq += v[m] * v[m];
          part[unit] = sum_sq;
        }
        if (k < kKeepVecs) keep[k] = packed;
      }
#pragma unroll
      for (int u = 0; u < kUnits; ++u) {
        float sum_sq = part[u];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        if (lane == 0) {
          const int w = (kHidden == 2560) ? (kPiece == 0 ? u : 5 + u) : (kPiece * 4 + u);
          sq_red[w][r] = sum_sq;
          StAsyncF32(&sq_red[w][r], sum_sq, &mbar[0], static_cast<uint32_t>(s ^ 1));
        }
      }
    };
    if (piece == 0) {
      row_pass(std::integral_constant<int, 0>{});
    } else {
      row_pass(std::integral_constant<int, 1>{});
    }
  }
  if constexpr (kPost) {
    if (!is_inject && warp == j && is_live(warp)) {
#pragma unroll
      for (int k = 0; k < kKeepVecs; ++k) {
        *reinterpret_cast<uint4*>(streams_out + static_cast<int64_t>(row_of(warp)) * K + static_cast<int64_t>(c) * kHidden +
                                  vec_of(k) * 8) = keep[k];
      }
    }
  }
  CpWaitAll();
  __syncthreads();
  MbarWaitPhase0(&mbar[0]);
  {
    const int r = warp;
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += sq_red[w][r];
    const float inv_rms = rsqrtf(total / static_cast<float>(kHidden) + p.epsilon);
    if (j == 0 && piece == 0 && lane == 0) {
      inv_rms_out[(first_row + r) * kBranches + c] = inv_rms;
    }
#pragma unroll
    for (int k = 0; k < kKeepVecs; ++k) {
      float x[8], w[8];
      Unpack8<__nv_bfloat16>(keep[k], x);
      Unpack8<__nv_bfloat16>(norm_sm[vec_of(k) - h0 / 8], w);
#pragma unroll
      for (int m = 0; m < 8; ++m) x[m] = x[m] * inv_rms * w[m];
      *reinterpret_cast<uint4*>(&xs[r][vec_of(k) * 8 - h0]) = Pack8<__nv_bfloat16>(x);
    }
  }
  __syncthreads();

  if (!is_inject) {
    float acc[2][4] = {};
#pragma unroll
    for (int it = 0; it < kKIters; ++it) {
      const int r_k0 = (it * 8 + warp) * 16 + 2 * t;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&xs[g][r_k0]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&xs[g][r_k0 + 8]);
      if (it < kReadyIters) {
#pragma unroll
        for (int mma_j = 0; mma_j < 2; ++mma_j) {
          HcMma16816Bf16(acc[mma_j], ready[it < kReadyIters ? it : 0][mma_j], b0, b1);
        }
      } else {
        uint32_t a[2][4];
        convert_step(it, a);
#pragma unroll
        for (int mma_j = 0; mma_j < 2; ++mma_j) HcMma16816Bf16(acc[mma_j], a[mma_j], b0, b1);
      }
    }
    __syncthreads();
    float (*red)[kRows][kColBlock] = reinterpret_cast<float (*)[kRows][kColBlock]>(xs);
#pragma unroll
    for (int mma_j = 0; mma_j < 2; ++mma_j) {
      const int c_local = g * 4 + 2 * mma_j;
      red[warp][2 * t][c_local] = acc[mma_j][0];
      red[warp][2 * t + 1][c_local] = acc[mma_j][1];
      red[warp][2 * t][c_local + 1] = acc[mma_j][2];
      red[warp][2 * t + 1][c_local + 1] = acc[mma_j][3];
    }
    __syncthreads();
    const int r_out = warp;
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) v += red[q][r_out][lane];
    StAsyncF32(&cpart_in[s][lane], v, &mbar[1], static_cast<uint32_t>(r_out));
  } else {
    float a[kRows * kBranches] = {};
#pragma unroll
    for (int i = 0; i < kInjIters; ++i) {
      const int k = tid + kThreads * i;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float xv = BitsToFloat<__nv_bfloat16>(xs[r][k]);
#pragma unroll
        for (int m = 0; m < kBranches; ++m) a[r * kBranches + m] = fmaf(xv, wi[i][m], a[r * kBranches + m]);
      }
    }
    // Every lane ends up with the warp's sum of value `lane`: each exchange with the partner halves the values a lane
    // is responsible for.
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const bool upper = (lane & off) != 0;
#pragma unroll
      for (int i = 0; i < off; ++i) {
        const float got = __shfl_xor_sync(0xffffffffu, upper ? a[i] : a[i + off], off);
        a[i] = (upper ? a[i + off] : a[i]) + got;
      }
    }
    __syncthreads();
    float (*red)[kRows][kBranches] = reinterpret_cast<float (*)[kRows][kBranches]>(xs);
    red[warp][lane / kBranches][lane % kBranches] = a[0];
    __syncthreads();
    if (tid < kBranches * kRows) {
      const int r = tid / kBranches;
      const int b = tid % kBranches;
      float v = 0.0f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[q][r][b];
      StAsyncF32(&cpart_in[s][b], v, &mbar[1], static_cast<uint32_t>(r));
    }
  }

  // Slice s finishes row s once all eight slices pushed their partial: the K slices are added in slice order, as
  // the up kernel did before.
  MbarWaitPhase0(&mbar[1]);
  const int n_cols = is_inject ? kBranches : kColBlock;
  if (tid < n_cols) {
    float v = 0.0f;
#pragma unroll
    for (int u = 0; u < 8; ++u) v += cpart_in[u][tid];
    if (!is_inject) {
      const float z = Rnd<__nv_bfloat16>(Rnd<__nv_bfloat16>(v) * p.silu_alpha);
      reinterpret_cast<uint16_t*>(partial)[(first_row + s) * kRank + j * kColBlock + tid] =
          FloatToBits<__nv_bfloat16>(z * Rnd<__nv_bfloat16>(SigmoidF32(z)));
    } else if (is_live(s)) {
      const float inject = Rnd<__nv_bfloat16>(v);
      const float u = Rnd<__nv_bfloat16>(SigmoidF32(Rnd<__nv_bfloat16>(inject / p.gate_div)));
      gate_out[row_of(s) * kBranches + tid] = from_float<__nv_bfloat16>(u * p.gate_mul);
    }
  }
  // A CTA may exit only when no peer can still store into its shared memory: every CTA arrives here after its own
  // receives completed, so once all have arrived every store was delivered. No release fence is needed.
  ClusterBarrierRelaxed();
#else
  (void)streams;
  (void)prev_out;
  (void)prev_gate;
  (void)norm_w;
  (void)w_down_q8;
  (void)w_down_scale;
  (void)w_inject;
  (void)streams_out;
  (void)partial;
  (void)inv_rms_out;
  (void)gate_out;
  (void)p;
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
}

template <int kHidden = 2560, int kRank = 320, bool kGrouped = false>
__global__ void __launch_bounds__(kThreads, 2)
    HcUpPreHc8Tc8Kernel(const __nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ norm_w,
                        const int8_t* __restrict__ w_up_q8, const half* __restrict__ w_up_scale,
                        const float* __restrict__ partial, const float* __restrict__ inv_rms_in,
                        __nv_bfloat16* __restrict__ pre_out, __nv_bfloat16* __restrict__ gate_out, UpParams p) {
  static_assert((kHidden == 2560 && kRank == 320) || (kHidden == 2048 && kRank == 256), "unsupported hc8 tc8 shape");
  constexpr int kRows = 8;
  constexpr int kBranches = 4;
  constexpr int kRankIters = kRank / 64;  // 5 or 4
  constexpr int64_t K = static_cast<int64_t>(kBranches) * kHidden;
  (void)gate_out;  // written by the down kernel
  const int first_row = kGrouped ? 8 * static_cast<int>(blockIdx.y) : 0;
  const int row_out = kGrouped ? min(first_row + static_cast<int>(threadIdx.x >> 5), static_cast<int>(p.rows) - 1)
                               : static_cast<int>(threadIdx.x >> 5);

  const int hb = static_cast<int>(blockIdx.x);
  const int h0 = hb * 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int ti = warp >> 2;  // 0..1
  const int wq = warp & 3;   // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int b_col = ti * 2 + (g >> 2);
  const int q_col = g & 3;
  const int col0 = b_col * kHidden + h0 + q_col * 8;

  __shared__ __align__(16) float red[2][4][kRows][64];
  __shared__ __align__(16) uint16_t sf[kRows][kRank + 8];

  GridTrigger();

  // The weights are fetched and converted before GridWait(): the MMA loop only waits for the down kernel's output. The
  // loads are coherent because the compiler moves read-only loads (__ldg) below the wait.
  uint32_t a[kRankIters][4][4] = {};
  if (p.rank > 0) {  // always: the compiler does not move arithmetic from a branch below the wait
    uint2 qp[kRankIters][4];
    uint4 scp[kRankIters];
    const int r_k0 = wq * 16 + 2 * t;
    const int8_t* qb0 = w_up_q8 + static_cast<int64_t>(r_k0) * K + col0;
#pragma unroll
    for (int it = 0; it < kRankIters; ++it) {
      const int r_ki = r_k0 + it * 64;
      const int8_t* qbi = qb0 + static_cast<int64_t>(it * 64) * K;
      scp[it] = __ldcg(reinterpret_cast<const uint4*>(w_up_scale + static_cast<int64_t>(r_ki >> 5) * K + col0));
      qp[it][0] = __ldcg(reinterpret_cast<const uint2*>(qbi));
      qp[it][1] = __ldcg(reinterpret_cast<const uint2*>(qbi + K));
      qp[it][2] = __ldcg(reinterpret_cast<const uint2*>(qbi + 8 * K));
      qp[it][3] = __ldcg(reinterpret_cast<const uint2*>(qbi + 9 * K));
    }
#pragma unroll
    for (int it = 0; it < kRankIters; ++it) {
      float sc[8];
      UnpackHc8Scales8(scp[it], sc);
#pragma unroll
      for (int mma_j = 0; mma_j < 4; ++mma_j) {
        BuildHc8MmaTileA(qp[it][0], qp[it][1], qp[it][2], qp[it][3], sc, mma_j, a[it][mma_j]);
      }
    }
  }
  // After the product, warp r and lane h compute feature h0 + h of output row r.
  float nw[kBranches];
#pragma unroll
  for (int b = 0; b < kBranches; ++b) {
    nw[b] = to_float<__nv_bfloat16>(__ldcg(norm_w + static_cast<int64_t>(b) * kHidden + h0 + lane));
  }

  GridWait();

  const float4 inv = __ldcg(reinterpret_cast<const float4*>(inv_rms_in + (first_row + warp) * kBranches));
  float x[kBranches];
#pragma unroll
  for (int b = 0; b < kBranches; ++b) {
    x[b] = BitsToFloat<__nv_bfloat16>(__ldcg(reinterpret_cast<const uint16_t*>(
        streams + static_cast<int64_t>(row_out) * K + static_cast<int64_t>(b) * kHidden + h0 + lane)));
  }

  const uint16_t* sf_in = reinterpret_cast<const uint16_t*>(partial);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int q = tid + kThreads * i;
    if (q < kRows * kRank / 8) {
      const int r = q / (kRank / 8);
      const int col = (q % (kRank / 8)) * 8;
      *reinterpret_cast<uint4*>(&sf[r][col]) = __ldcg(reinterpret_cast<const uint4*>(sf_in + (first_row + r) * kRank + col));
    }
  }
  __syncthreads();

  float acc[4][4] = {};
#pragma unroll
  for (int it = 0; it < kRankIters; ++it) {
    const int r_k0 = (it * 4 + wq) * 16 + 2 * t;
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sf[g][r_k0]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sf[g][r_k0 + 8]);
#pragma unroll
    for (int mma_j = 0; mma_j < 4; ++mma_j) HcMma16816Bf16(acc[mma_j], a[it][mma_j], b0, b1);
  }

#pragma unroll
  for (int row = 0; row < 2; ++row) {
#pragma unroll
    for (int half_j = 0; half_j < 2; ++half_j) {
      *reinterpret_cast<float4*>(&red[ti][wq][2 * t + row][g * 8 + 4 * half_j]) =
          make_float4(acc[2 * half_j][row], acc[2 * half_j][2 + row], acc[2 * half_j + 1][row],
                      acc[2 * half_j + 1][2 + row]);
    }
  }
  __syncthreads();

  const float inv_rms[kBranches] = {inv.x, inv.y, inv.z, inv.w};
  float sum = 0.0f;
#pragma unroll
  for (int b = 0; b < kBranches; ++b) {
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) v += red[b >> 1][q][warp][(b & 1) * 32 + lane];
    const float s = Rnd<__nv_bfloat16>(SigmoidF32(Rnd<__nv_bfloat16>(v)));
    sum = fmaf(Rnd<__nv_bfloat16>(x[b] * inv_rms[b] * nw[b]), s, sum);
  }
  if (!kGrouped || first_row + warp < p.rows) {
    pre_out[static_cast<int64_t>(row_out) * kHidden + h0 + lane] = from_float<__nv_bfloat16>(sum * p.reduction_scale);
  }
}

template <int kHidden = 2560, int kRank = 320>
bool IsHc8Tc8ProgrammaticLaunchAvailable() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
  static thread_local int cached_device = -1;
  static thread_local bool cached_available = false;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (device != cached_device) {
    int driver_version = 0;
    int sm_major = 0;
    bool available = cudaDriverGetVersion(&driver_version) == cudaSuccess && driver_version >= 12030 &&
                     cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                     sm_major >= 9;
    auto image_has_griddepcontrol = [](auto kernel) {
      cudaFuncAttributes attributes{};
      return cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= 90 &&
             attributes.binaryVersion >= 90;
    };
    available = available && image_has_griddepcontrol(HcDownHc8Tc8Kernel<true, kHidden, kRank>) &&
                image_has_griddepcontrol(HcDownHc8Tc8Kernel<false, kHidden, kRank>) &&
                image_has_griddepcontrol(HcUpPreHc8Tc8Kernel<kHidden, kRank>);
    (void)cudaGetLastError();
    cached_device = device;
    cached_available = available;
  }
  return cached_available;
#else
  return false;
#endif
}

// Whether the current device can hold a cluster of the Hc8Tc8 down kernel. Cached per device.
template <int kHidden, int kRank>
bool DeviceRunsHc8Tc8Clusters() {
  static thread_local int cached_device = -1;
  static thread_local bool cached_result = false;
  int device = -1;
  if (cudaGetDevice(&device) == cudaSuccess && device != cached_device) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kRank / 32 + 1, 8, 1);
    config.blockDim = dim3(kDownThreads);
    int clusters = 0;
    cached_result = cudaOccupancyMaxActiveClusters(&clusters, HcDownHc8Tc8Kernel<true, kHidden, kRank>, &config) ==
                        cudaSuccess &&
                    clusters > 0;
    cached_device = device;
  }
  (void)cudaGetLastError();
  return cached_result;
}

template <int kHidden = 2560, int kRank = 320, bool kGrouped = false>
Status LaunchFusedHc8Tc8(bool use_pdl, cudaStream_t stream,
                         const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors,
                         float* partial, float* inv_rms, const DownParams& down, const UpParams& up) {
  static const bool carveout_set = []() {
    (void)cudaFuncSetAttribute(HcDownHc8Tc8Kernel<true, kHidden, kRank, kGrouped>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(HcDownHc8Tc8Kernel<false, kHidden, kRank, kGrouped>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(HcUpPreHc8Tc8Kernel<kHidden, kRank, kGrouped>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
    return true;
  }();
  (void)carveout_set;
  use_pdl = use_pdl && IsHc8Tc8ProgrammaticLaunchAvailable<kHidden, kRank>();
  const auto* down_sc = static_cast<const half*>(tensors.down_scale_f16);
  const auto* up_sc = static_cast<const half*>(tensors.up_scale_f16);
  const unsigned groups = kGrouped ? static_cast<unsigned>((down.rows + 7) / 8) : 1;
  const dim3 down_grid(kRank / 32 + 1, 8, groups);
  const dim3 up_grid(kHidden / 32, groups, 1);
  if (tensors.prev_block_output != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
        use_pdl, HcDownHc8Tc8Kernel<true, kHidden, kRank, kGrouped>, down_grid, dim3(kDownThreads), stream, tensors.streams,
        tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, tensors.down_q8, down_sc,
        tensors.inject_weight, tensors.streams_out, partial, inv_rms, tensors.post_gate, down));
  } else {
    ORT_RETURN_IF_ERROR(LaunchWithProgrammaticSerialization(
        use_pdl, HcDownHc8Tc8Kernel<false, kHidden, kRank, kGrouped>, down_grid, dim3(kDownThreads), stream, tensors.streams,
        static_cast<const __nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr), tensors.norm_scale,
        tensors.down_q8, down_sc, tensors.inject_weight, static_cast<__nv_bfloat16*>(nullptr), partial, inv_rms,
        tensors.post_gate, down));
  }
  const __nv_bfloat16* up_streams = tensors.prev_block_output != nullptr ? tensors.streams_out : tensors.streams;
  return LaunchWithProgrammaticSerialization(
      use_pdl, HcUpPreHc8Tc8Kernel<kHidden, kRank, kGrouped>, up_grid, dim3(kThreads), stream, up_streams, tensors.norm_scale,
      tensors.up_q8, up_sc, static_cast<const float*>(partial), static_cast<const float*>(inv_rms),
      tensors.pre_output, tensors.post_gate, up);
}

template <int kHidden, int kRank>
bool HasHc8Tc8Kernels() {
  cudaFuncAttributes attributes{};
  const bool ready = DeviceRunsHc8Tc8Clusters<kHidden, kRank>() &&
                     cudaFuncGetAttributes(&attributes, HcDownHc8Tc8Kernel<true, kHidden, kRank, true>) == cudaSuccess &&
                     attributes.ptxVersion >= 90;
  (void)cudaGetLastError();
  return ready;
}

}  // namespace

bool CanUseGroupedHyperConnectionLowRankMix(const cudaDeviceProp& device_prop, const HyperConnectionLowRankMixConfig& config,
                                            const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors) {
  static const bool enabled = onnxruntime::ParseEnvironmentVariableWithDefault<bool>("ORT_HC8_GROUPED_ROWS", true);
  const auto aligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
  if (!enabled || device_prop.major < 9 || config.hc8_noncluster || config.branches != 4 ||
      config.rows <= kHyperConnectionLowRankMixMaxFusedRows || config.rows > kHyperConnectionLowRankMixMaxGroupedRows ||
      tensors.down_q8 == nullptr || tensors.up_q8 == nullptr || tensors.down_scale_f16 == nullptr ||
      tensors.up_scale_f16 == nullptr || !aligned(tensors.streams) || !aligned(tensors.norm_scale) ||
      !aligned(tensors.inject_weight) || !aligned(tensors.down_scale_f16) || !aligned(tensors.up_scale_f16) ||
      !aligned(tensors.prev_block_output) || !aligned(tensors.streams_out)) {
    return false;
  }
  return (config.hidden == 2560 && config.rank == 320 && HasHc8Tc8Kernels<2560, 320>()) ||
         (config.hidden == 2048 && config.rank == 256 && HasHc8Tc8Kernels<2048, 256>());
}

size_t HyperConnectionLowRankMixGroupedScratchElements(const HyperConnectionLowRankMixConfig& config) {
  const size_t rows = static_cast<size_t>((config.rows + 7) / 8 * 8);
  return rows * static_cast<size_t>(config.rank / 2 + config.branches);  // 16-bit activations of the up kernel, inverse RMS
}

Status LaunchHyperConnectionLowRankMixGrouped(cudaStream_t stream, const HyperConnectionLowRankMixConfig& config,
                                              const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors, float* scratch,
                                              bool weights_are_constant) {
  DownParams down{};
  down.rows = config.rows;
  down.epsilon = config.epsilon;
  down.silu_alpha = config.silu_alpha;
  down.gate_div = config.gate_div;
  down.gate_mul = config.gate_mul;
  down.prologue_is_written = tensors.prologue_is_written;
  UpParams up{};
  up.rows = config.rows;
  up.rank = config.rank;
  up.reduction_scale = config.reduction_scale;
  static const bool enable_pdl = onnxruntime::ParseEnvironmentVariableWithDefault<bool>("ORT_HYPER_CONNECTION_PDL", true);
  const bool use_pdl = enable_pdl && weights_are_constant;
  float* inv_rms = scratch + static_cast<size_t>((config.rows + 7) / 8 * 8) * static_cast<size_t>(config.rank / 2);
  return config.hidden == 2560 ? LaunchFusedHc8Tc8<2560, 320, true>(use_pdl, stream, tensors, scratch, inv_rms, down, up)
                               : LaunchFusedHc8Tc8<2048, 256, true>(use_pdl, stream, tensors, scratch, inv_rms, down, up);
}

template <typename T>
bool CanUseFusedHyperConnectionLowRankMix(const cudaDeviceProp& device_prop,
                                          const HyperConnectionLowRankMixConfig& config) {
  if constexpr (sizeof(T) != 2) {
    return false;
  } else {
    const bool branches_ok = config.branches == 1 || config.branches == 2 || config.branches == 4 ||
                             config.branches == 8;
    return device_prop.major >= 8 && config.rows >= 1 &&
           config.rows <= kHyperConnectionLowRankMixMaxFusedRows && branches_ok &&
           config.hidden % 8 == 0 && config.hidden <= kMaxFusedHidden &&
           config.rank % 8 == 0 && config.rank >= 8 && config.rank <= kMaxFusedRank;
  }
}

size_t HyperConnectionLowRankMixFusedScratchElements(const HyperConnectionLowRankMixConfig& config) {
  const FusedGeometry g = GetFusedGeometry(config);
  const size_t elements = static_cast<size_t>(config.rows) *
                          (static_cast<size_t>(g.splits) * g.partial_stride + static_cast<size_t>(config.branches));
  const bool split_shape = config.rows == 8 && config.branches == 4 && config.hidden == 2048 && config.rank == 256;
  return split_shape ? std::max(elements, HcSplitScratchElements(config.rank)) : elements;
}

bool CanUseFusedHyperConnectionLowRankMixHc8(const HyperConnectionLowRankMixConfig& config) {
  return Hc8FusedShapeOk(config, GetFusedGeometry(config));
}

template <typename T>
Status LaunchHyperConnectionLowRankMixFused(const cudaDeviceProp& device_prop, cudaStream_t stream,
                                            const HyperConnectionLowRankMixConfig& config,
                                            const HyperConnectionLowRankMixTensors<T>& tensors,
                                            float* scratch, bool weights_are_constant) {
  if constexpr (sizeof(T) != 2) {
    ORT_UNUSED_PARAMETER(device_prop);
    ORT_UNUSED_PARAMETER(stream);
    ORT_UNUSED_PARAMETER(config);
    ORT_UNUSED_PARAMETER(tensors);
    ORT_UNUSED_PARAMETER(scratch);
    ORT_UNUSED_PARAMETER(weights_are_constant);
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "fused HyperConnectionLowRankMix requires a 16-bit type");
  } else {
    ORT_RETURN_IF_NOT(CanUseFusedHyperConnectionLowRankMix<T>(device_prop, config),
                      "unsupported problem for the fused HyperConnectionLowRankMix path");
    ORT_RETURN_IF_NOT(tensors.prev_block_output == nullptr || tensors.streams_out != nullptr,
                      "fused HyperConnectionLowRankMix requires streams_out buffer when prologue is present");
    const FusedGeometry g = GetFusedGeometry(config);
    float* partial = scratch;
    float* inv_rms = scratch + static_cast<size_t>(config.rows) * g.splits * g.partial_stride;

    DownParams down{config.rows, config.branches, config.hidden, config.rank, g.pieces, g.slice,
                    g.splits, g.partial_stride, config.epsilon};
    UpParams up{config.rows, config.branches, config.hidden, config.rank, g.splits, g.partial_stride,
                config.silu_alpha, config.reduction_scale, config.gate_div, config.gate_mul};
    down.silu_alpha = config.silu_alpha;
    down.gate_div = config.gate_div;
    down.gate_mul = config.gate_mul;
    down.prologue_is_written = tensors.prologue_is_written;
    static const bool enable_pdl =
        onnxruntime::ParseEnvironmentVariableWithDefault<bool>("ORT_HYPER_CONNECTION_PDL", true);
    const bool use_pdl = enable_pdl && device_prop.major >= 9 && weights_are_constant;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const bool tc8_shape = (config.hidden == 2560 && config.rank == 320) ||
                             (config.hidden == 2048 && config.rank == 256);
      if (config.rows == 8 && config.branches == 4 && tc8_shape &&
          tensors.down_q8 != nullptr && tensors.up_q8 != nullptr &&
          tensors.down_scale_f16 != nullptr && tensors.up_scale_f16 != nullptr &&
          (reinterpret_cast<uintptr_t>(tensors.streams) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(tensors.norm_scale) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(tensors.inject_weight) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(tensors.down_scale_f16) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(tensors.up_scale_f16) & 15u) == 0 &&
          (tensors.prev_block_output == nullptr ||
           ((reinterpret_cast<uintptr_t>(tensors.prev_block_output) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(tensors.streams_out) & 15u) == 0))) {
        cudaFuncAttributes tc8_attr{};
        // Where the device can run the clusters of the down kernel, use the cluster-fused Hc8Tc8 kernels for both
        // (2560, 320) and (2048, 256), else Tc8Hc8.
        if (!config.hc8_noncluster && device_prop.major >= 9) {
          if (config.hidden == 2560 && DeviceRunsHc8Tc8Clusters<2560, 320>() &&
              cudaFuncGetAttributes(&tc8_attr, HcDownHc8Tc8Kernel<true, 2560, 320>) == cudaSuccess &&
              tc8_attr.ptxVersion >= 90) {
            return LaunchFusedHc8Tc8<2560, 320>(use_pdl, stream, tensors, partial, inv_rms, down, up);
          }
          if (config.hidden == 2048 && DeviceRunsHc8Tc8Clusters<2048, 256>() &&
              cudaFuncGetAttributes(&tc8_attr, HcDownHc8Tc8Kernel<true, 2048, 256>) == cudaSuccess &&
              tc8_attr.ptxVersion >= 90) {
            return LaunchFusedHc8Tc8<2048, 256>(use_pdl, stream, tensors, partial, inv_rms, down, up);
          }
        }
        (void)cudaGetLastError();
        if (g.splits == 8 && (g.partial_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(partial) & 15u) == 0) {
          if (config.hidden == 2560) {
            if (cudaFuncGetAttributes(&tc8_attr, HcDownTc8Hc8Kernel<true, 2560, 320>) == cudaSuccess &&
                tc8_attr.ptxVersion >= 80) {
              return LaunchFusedTc8Hc8<2560, 320>(use_pdl, stream, tensors, partial, inv_rms, down, up);
            }
          } else if (cudaFuncGetAttributes(&tc8_attr, HcDownTc8Hc8Kernel<true, 2048, 256>) == cudaSuccess &&
                     tc8_attr.ptxVersion >= 80) {
            if (UseSplitHc8(device_prop, config)) return LaunchFusedSplitHc8<2048, 256>(stream, tensors, scratch, down, up);
            return LaunchFusedTc8Hc8<2048, 256>(use_pdl, stream, tensors, partial, inv_rms, down, up);
          }
          (void)cudaGetLastError();
        }
      }
    }
    if (config.rows == 1) {
      return LaunchFusedRows<T, 1>(use_pdl, stream, config, tensors, g, partial, inv_rms, down, up);
    }
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      // Without hc8 the fused kernels read the 16-bit weights, which are released when hc8 weights are prepacked.
      const bool tc8_shape = (config.hidden == 2560 && config.rank == 320) ||
                             (config.hidden == 2048 && config.rank == 256);
      if (config.rows == 8 && config.branches == 4 && tc8_shape &&
          tensors.down_q8 == nullptr && tensors.up_q8 == nullptr &&
          tensors.down_weight != nullptr && tensors.up_weight != nullptr &&
          g.splits == 8 && (g.partial_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(partial) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(tensors.streams) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(tensors.norm_scale) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(tensors.down_weight) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(tensors.up_weight) & 15u) == 0 &&
          (reinterpret_cast<uintptr_t>(tensors.inject_weight) & 15u) == 0 &&
          (tensors.prev_block_output == nullptr ||
           ((reinterpret_cast<uintptr_t>(tensors.prev_block_output) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(tensors.streams_out) & 15u) == 0))) {
        cudaFuncAttributes tc8_attr{};
        if (config.hidden == 2560) {
          if (cudaFuncGetAttributes(&tc8_attr, HcDownTc8Kernel<true, 2560, 320>) == cudaSuccess &&
              tc8_attr.ptxVersion >= 80) {
            return LaunchFusedTc8<2560, 320>(use_pdl, stream, tensors, partial, inv_rms, down, up);
          }
        } else if (cudaFuncGetAttributes(&tc8_attr, HcDownTc8Kernel<true, 2048, 256>) == cudaSuccess &&
                   tc8_attr.ptxVersion >= 80) {
          return LaunchFusedTc8<2048, 256>(use_pdl, stream, tensors, partial, inv_rms, down, up);
        }
        (void)cudaGetLastError();
      }
      if (config.require_tc8) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                               "ORT_TEST_ONLY_HC_REQUIRE_TC8=1 but TC8 specialization was not dispatched");
      }
    } else if (config.require_tc8) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "ORT_TEST_ONLY_HC_REQUIRE_TC8=1 requires BFloat16 inputs for TC8 specialization");
    }
    if (config.rows >= 3 && config.branches == 4 && config.rank == 320) {
      return LaunchFusedRows<T, 4, 4>(use_pdl, stream, config, tensors, g, partial, inv_rms, down, up);
    }
    if (config.rows >= 8) {
      return LaunchFusedRows<T, 4, 2>(use_pdl, stream, config, tensors, g, partial, inv_rms, down, up);
    }
    return LaunchFusedRows<T, 2, 2>(use_pdl, stream, config, tensors, g, partial, inv_rms, down, up);
  }
}

template <typename T>
Status LaunchHyperConnectionLowRankMixUnfused(cublasHandle_t cublas, cudaStream_t stream,
                                              const HyperConnectionLowRankMixConfig& config,
                                              const HyperConnectionLowRankMixTensors<T>& tensors,
                                              T* hn, T* down, T* up) {
  const int64_t rows = config.rows;
  const int64_t K = static_cast<int64_t>(config.branches) * config.hidden;
  const int64_t groups = rows * config.branches;
  ORT_RETURN_IF_NOT(groups <= std::numeric_limits<int>::max(), "CUDA launch requires too many blocks");

  const bool use_vec8_norm =
      sizeof(T) == 2 && config.hidden % 8 == 0 && config.hidden <= kMaxFusedHidden &&
      (reinterpret_cast<uintptr_t>(tensors.streams) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(tensors.norm_scale) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(hn) & 15u) == 0 &&
      (tensors.prev_block_output == nullptr ||
       ((reinterpret_cast<uintptr_t>(tensors.prev_block_output) & 15u) == 0 &&
        (tensors.streams_out == nullptr || (reinterpret_cast<uintptr_t>(tensors.streams_out) & 15u) == 0)));
  if (tensors.prev_block_output != nullptr) {
    if constexpr (sizeof(T) == 2) {
      if (use_vec8_norm && config.hidden == 2560 && groups > 0) {
        NormVec8FixedKernel<T, true, 2560><<<static_cast<int>(groups), 320, 0, stream>>>(
            tensors.streams, tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, hn,
            tensors.streams_out, config.branches, config.epsilon);
      } else if (use_vec8_norm && config.hidden == 2048 && groups > 0) {
        NormVec8FixedKernel<T, true, 2048><<<static_cast<int>(groups), 256, 0, stream>>>(
            tensors.streams, tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, hn,
            tensors.streams_out, config.branches, config.epsilon);
      } else if (use_vec8_norm) {
        NormVec8Kernel<T, true><<<static_cast<int>(groups), kThreads, 0, stream>>>(
            tensors.streams, tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, hn,
            tensors.streams_out, config.branches, config.hidden, config.epsilon);
      } else {
        NormKernel<T, true><<<static_cast<int>(groups), kThreads, 0, stream>>>(
            tensors.streams, tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, hn,
            tensors.streams_out, config.branches, config.hidden, config.epsilon);
      }
    } else {
      NormKernel<T, true><<<static_cast<int>(groups), kThreads, 0, stream>>>(
          tensors.streams, tensors.prev_block_output, tensors.prev_post_gate, tensors.norm_scale, hn,
          tensors.streams_out, config.branches, config.hidden, config.epsilon);
    }
  } else {
    if constexpr (sizeof(T) == 2) {
      if (use_vec8_norm && config.hidden == 2560 && groups > 0) {
        NormVec8FixedKernel<T, false, 2560><<<static_cast<int>(groups), 320, 0, stream>>>(
            tensors.streams, nullptr, nullptr, tensors.norm_scale, hn, nullptr, config.branches, config.epsilon);
      } else if (use_vec8_norm && config.hidden == 2048 && groups > 0) {
        NormVec8FixedKernel<T, false, 2048><<<static_cast<int>(groups), 256, 0, stream>>>(
            tensors.streams, nullptr, nullptr, tensors.norm_scale, hn, nullptr, config.branches, config.epsilon);
      } else if (use_vec8_norm) {
        NormVec8Kernel<T, false><<<static_cast<int>(groups), kThreads, 0, stream>>>(
            tensors.streams, nullptr, nullptr, tensors.norm_scale, hn, nullptr, config.branches, config.hidden,
            config.epsilon);
      } else {
        NormKernel<T, false><<<static_cast<int>(groups), kThreads, 0, stream>>>(
            tensors.streams, nullptr, nullptr, tensors.norm_scale, hn, nullptr, config.branches, config.hidden,
            config.epsilon);
      }
    } else {
      NormKernel<T, false><<<static_cast<int>(groups), kThreads, 0, stream>>>(
          tensors.streams, nullptr, nullptr, tensors.norm_scale, hn, nullptr, config.branches, config.hidden,
          config.epsilon);
    }
  }
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  ScopedCublasMathMode math_mode;
  ORT_RETURN_IF_ERROR(math_mode.Set(cublas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));

  ORT_RETURN_IF_ERROR(Gemm<T>(cublas, rows, config.rank, K, hn, tensors.down_weight, down));

  const int64_t down_count = rows * config.rank;
  ORT_RETURN_IF_NOT(BlocksFor(down_count) <= std::numeric_limits<int>::max(),
                    "CUDA launch requires too many blocks");
  ScaledSiluKernel<T><<<static_cast<int>(BlocksFor(down_count)), kThreads, 0, stream>>>(
      down, down_count, config.silu_alpha);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  if (up == nullptr) {
    return Status::OK();
  }
  ORT_RETURN_IF_ERROR(Gemm<T>(cublas, rows, K, config.rank, down, tensors.up_weight, up));

  if constexpr (sizeof(T) == 2) {
    if (config.branches == 4 && (config.hidden == 2560 || config.hidden == 2048) &&
        rows <= std::numeric_limits<int>::max() &&
        (reinterpret_cast<uintptr_t>(hn) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(up) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(tensors.pre_output) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(tensors.inject_weight) & 15u) == 0) {
      if (config.hidden == 2560) {
        FusedPreMixInjectPostGateB4FixedKernel<T, 2560><<<static_cast<int>(rows), 320, 0, stream>>>(
            hn, up, tensors.inject_weight, tensors.pre_output, tensors.post_gate, rows,
            config.reduction_scale, config.gate_div, config.gate_mul);
      } else {
        FusedPreMixInjectPostGateB4FixedKernel<T, 2048><<<static_cast<int>(rows), 256, 0, stream>>>(
            hn, up, tensors.inject_weight, tensors.pre_output, tensors.post_gate, rows,
            config.reduction_scale, config.gate_div, config.gate_mul);
      }
      return CUDA_CALL(cudaGetLastError());
    }
  }

  const int64_t pre_count = rows * config.hidden;
  if constexpr (sizeof(T) == 2) {
    const int64_t vec_count = pre_count / 8;
    if (config.hidden % 8 == 0 && vec_count <= std::numeric_limits<uint32_t>::max() &&
        (reinterpret_cast<uintptr_t>(hn) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(up) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(tensors.pre_output) & 15u) == 0) {
      PreMixVec8Kernel<T><<<static_cast<int>(BlocksFor(vec_count)), kThreads, 0, stream>>>(
          hn, up, tensors.pre_output, static_cast<uint32_t>(vec_count),
          static_cast<uint32_t>(config.hidden / 8), config.branches, config.hidden, config.reduction_scale);
    } else {
      ORT_RETURN_IF_NOT(BlocksFor(pre_count) <= std::numeric_limits<int>::max(),
                        "CUDA launch requires too many blocks");
      PreMixKernel<T><<<static_cast<int>(BlocksFor(pre_count)), kThreads, 0, stream>>>(
          hn, up, tensors.pre_output, pre_count, config.branches, config.hidden, config.reduction_scale);
    }
  } else {
    ORT_RETURN_IF_NOT(BlocksFor(pre_count) <= std::numeric_limits<int>::max(),
                      "CUDA launch requires too many blocks");
    PreMixKernel<T><<<static_cast<int>(BlocksFor(pre_count)), kThreads, 0, stream>>>(
        hn, up, tensors.pre_output, pre_count, config.branches, config.hidden, config.reduction_scale);
  }
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  if constexpr (sizeof(T) == 2) {
    if (config.branches == 4 && (reinterpret_cast<uintptr_t>(tensors.inject_weight) & 7u) == 0) {
      const int64_t row_blocks = (rows + 3) / 4;
      FusedInjectPostGateB4Kernel<T, 4><<<static_cast<int>(row_blocks), kThreads, 0, stream>>>(
          hn, tensors.inject_weight, tensors.post_gate, rows, K, config.gate_div, config.gate_mul);
      return CUDA_CALL(cudaGetLastError());
    }
  }
  const dim3 inject_grid(static_cast<unsigned>(rows), static_cast<unsigned>((config.branches + 7) / 8));
  FusedInjectPostGateKernel<T><<<inject_grid, kThreads, 0, stream>>>(
      hn, tensors.inject_weight, tensors.post_gate, rows, config.branches, K, config.gate_div, config.gate_mul);
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status QuantizeHyperConnectionHc8AlongRows(cudaStream_t stream, const T* src, int64_t rows, int64_t cols,
                                           int8_t* dst_q8, void* dst_scale_f16) {
  ORT_RETURN_IF_NOT(rows > 0 && (rows % 32) == 0 && cols > 0, "hc8 quantization requires rows % 32 == 0");
  const int64_t num_groups = (rows >> 5) * cols;
  ORT_RETURN_IF_NOT(BlocksFor(num_groups) <= std::numeric_limits<int>::max(), "hc8 quantization grid overflow");
  QuantizeHc8AlongRowsKernel<T><<<static_cast<int>(BlocksFor(num_groups)), kThreads, 0, stream>>>(
      src, rows, cols, dst_q8, static_cast<half*>(dst_scale_f16));
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status DequantizeHyperConnectionHc8AlongRows(cudaStream_t stream, const int8_t* src_q8, const void* src_scale_f16,
                                             int64_t rows, int64_t cols, T* dst) {
  const int64_t total = rows * cols;
  if (total == 0) return Status::OK();
  ORT_RETURN_IF_NOT(BlocksFor(total) <= std::numeric_limits<int>::max(), "hc8 dequantization grid overflow");
  DequantizeHc8AlongRowsKernel<T><<<static_cast<int>(BlocksFor(total)), kThreads, 0, stream>>>(
      src_q8, static_cast<const half*>(src_scale_f16), rows, cols, dst);
  return CUDA_CALL(cudaGetLastError());
}

namespace {

inline size_t Align256(size_t v) { return (v + 255u) & ~size_t{255u}; }

// Per-row symmetric INT8 quantization of down [rows, rank] (rank <= 256, rank % 32 == 0). A row with a non-finite
// value gets scale +Inf and zero bytes; FixupNonfiniteHcUpRowsKernel recomputes its pre_out from the 16-bit row.
template <typename T>
__global__ void __launch_bounds__(256, 4)
    QuantizeDownRowsInt8Kernel(const T* __restrict__ down, int8_t* __restrict__ down_i8,
                               float* __restrict__ down_scale, int64_t rows, int rank) {
  __shared__ float red[8];
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const T* src = down + row * rank;
  int8_t* dst = down_i8 + row * rank;

  float val = (tid < rank) ? to_float<T>(src[tid]) : 0.0f;
  float amax = fabsf(val);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  if ((tid & 31) == 0) red[tid >> 5] = amax;
  const bool nonfinite = __syncthreads_or(!isfinite(val)) != 0;

  float row_amax = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, red[w]);
  const float row_s = nonfinite ? INFINITY : row_amax * (1.0f / 127.0f);
  if (tid == 0) down_scale[row] = row_s;
  if (tid < rank) {
    int q = 0;
    if (!nonfinite && row_s > 0.0f) {
      q = __float2int_rn(fminf(fmaxf(val * (1.0f / row_s), -127.0f), 127.0f));
    }
    dst[tid] = static_cast<int8_t>(q);
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void MmaS8M16N8K32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Up projection of one down row onto hc8 columns `col` and `col + 1` with the grouped weights rounded to T, as the
// cuBLAS path computes it (keeps signed infinities and Inf * 0). `down` holds T values, as T or as float.
template <typename T, typename D>
__device__ __forceinline__ float2 ProjectNonfiniteDownRow(
    const D* down, const int8_t* up_q8, const half* up_scale, int rank, int64_t cols, int64_t col) {
  float2 sum = make_float2(0.0f, 0.0f);
  for (int k = 0; k < rank; ++k) {
    const int64_t w = k * cols + col;
    const int64_t s = (k >> 5) * cols + col;
    float x;
    if constexpr (std::is_same_v<D, float>) {
      x = down[k];
    } else {
      x = to_float<T>(down[k]);
    }
    sum.x = fmaf(x, Rnd<T>(up_q8[w] * __half2float(up_scale[s])), sum.x);
    sum.y = fmaf(x, Rnd<T>(up_q8[w + 1] * __half2float(up_scale[s + 1])), sum.y);
  }
  return sum;
}

__device__ __forceinline__ float HcFastIntToFloat(int32_t c) {
  // Exact for |c| < 2^22; 32 * 127 * 127 = 516,128 < 4,194,304.
  return __uint_as_float(static_cast<uint32_t>(c) + 0x4B400000u) - 12582912.0f;
}

// Scale hn_amax * reduction_scale / 127 of the PreMix sums over INT8 normalized streams. It is formed in double, and
// a sum is scaled in FP32 unless the scale is not a normal FP32 number: the scale alone can then overflow or flush
// although the scaled sum is representable, so such rows are scaled in double.
struct Int8PreMixScale {
  double d;
  float f;
  bool wide;
};

__device__ __forceinline__ Int8PreMixScale MakeInt8PreMixScale(float amax, float reduction_scale) {
  const double d = static_cast<double>(amax) * reduction_scale * (1.0 / 127.0);
  const float f = static_cast<float>(d);
  const float a = fabsf(f);
  return {d, f, !(a <= 3.4028234663852886e+38f) || (a != 0.0f && a < 1.1754943508222875e-38f)};
}

__device__ __forceinline__ float ApplyInt8PreMixScale(float sum, const Int8PreMixScale& s) {
  return s.wide ? static_cast<float>(static_cast<double>(sum) * s.d) : sum * s.f;
}

// Fused INT8 TC (m16n8k32) hc8 up projection + Sigmoid + PreMix + InjectPostGate accumulation.
// Uses up_q8's native 32-row group scales directly per k=32 MMA step: zero weight repack, zero up DRAM traffic.
// Grid: (H / 64, (rows + 63) / 64), Block: 256 (8 warps arranged 4x2 covering 64 rows x 64 hidden cols).
// Each 256-thread CTA doubles up_q8 reuse (2x less weight traffic & transpose work), loads 2 k=32 groups per
// barrier (halving __syncthreads), and writes one deterministic gate partial per hidden tile.
// kW8A8: down_scale holds the row maximum of down (not max / 127), and the normalized streams come from hn_i8 with
// the row maximum hn_amax instead of the 16-bit hn. Rows with a non-finite row scale produce NaN here and are
// recomputed afterwards (FixupNonfiniteHcUpRowsKernel / RecomputeExceptionalHc8W8A8RowsKernel).
template <typename T, int kHidden, bool kW8A8 = false>
__global__ void __launch_bounds__(256, 3)
    FusedHcUpPreMixInjectHc8Kernel(const int8_t* __restrict__ down_i8,
                                   const float* __restrict__ down_scale,
                                   const int8_t* __restrict__ up_q8,
                                   const half* __restrict__ up_scale_f16,
                                   const T* __restrict__ hn,
                                   const int8_t* __restrict__ hn_i8,
                                   const float* __restrict__ hn_amax,
                                   const T* __restrict__ w_inject,
                                   T* __restrict__ pre_out,
                                   float* __restrict__ gate_accum,
                                   int64_t rows, int rank, float reduction_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kBM = 64;
  constexpr int kBH = 64;
  constexpr int64_t kK = 4 * kHidden;

  // sDown [64, 272] (17.4 KB), double-buffered 2-group sW [2][2][64][9] (9.2 KB),
  // sScale [2][2][64] (1.0 KB), sDownSc [64] (256 B), sInj [64][4] (1.0 KB). Total ~28.9 KB -> 3 CTAs/SM.
  __shared__ __align__(16) int8_t sDown[kBM][272];
  __shared__ uint32_t sW[2][2][kBH][9];
  __shared__ float sScale[2][2][kBH];
  __shared__ float sDownSc[kBM];
  __shared__ float sInj[kBM][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const int warp_m = warp >> 1;  // 0..3 (16 rows each -> 64 rows)
  const int warp_n = warp & 1;   // 0..1 (32 cols each = 4 x n8)
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3

  const int h0 = static_cast<int>(blockIdx.x) * kBH;
  const int64_t row0 = static_cast<int64_t>(blockIdx.y) * kBM;

  // 1. Load entire down_i8 tile [64, rank] and down_scale[64] once into shared memory.
  if (tid < kBM) {
    const int64_t rr = row0 + tid;
    sDownSc[tid] = (rr < rows) ? __ldg(&down_scale[rr]) : 0.0f;
  }
  const int vec_per_row = rank >> 4;
  for (int idx = tid; idx < kBM * vec_per_row; idx += 256) {
    const int r_loc = idx / vec_per_row;
    const int c_vec = (idx - r_loc * vec_per_row) << 4;
    const int64_t rr = row0 + r_loc;
    const uint4 v = (rr < rows) ? __ldg(reinterpret_cast<const uint4*>(down_i8 + rr * rank + c_vec))
                                : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sDown[r_loc][c_vec]) = v;
  }
  sInj[tid >> 2][tid & 3] = 0.0f;
  __syncthreads();

  const int r_loc0 = warp_m * 16 + g;
  const int r_loc1 = r_loc0 + 8;
  const int64_t row_a = row0 + r_loc0;
  const int64_t row_b = row0 + r_loc1;
  const float ds_a = sDownSc[r_loc0];
  const float ds_b = sDownSc[r_loc1];
  constexpr float kInt8Factor = kW8A8 ? 1.0f / 127.0f : 1.0f;
  const int num_groups = rank >> 5;

  // Coalesced 4x4 byte-perm loader for TWO consecutive k=32 x 64-col weight tiles into sW[buf][0..1].
  const int sub_g = tid >> 7;       // 0 or 1 (which of the two k=32 groups)
  const int local_tid = tid & 127;  // 0..127
  const int rg = local_tid >> 4;    // 0..7 (4 consecutive k rows)
  const int cg = local_tid & 15;    // 0..15 (4 consecutive cols)
  auto load_w_pair = [&](int buf, int64_t col0, int grp_pair) {
    const int grp = grp_pair * 2 + sub_g;
    if (grp < num_groups) {
      const int64_t k_base = static_cast<int64_t>(grp) * 32 + rg * 4;
      const int64_t c_base = col0 + cg * 4;
      const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(up_q8 + (k_base + 0) * kK + c_base));
      const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(up_q8 + (k_base + 1) * kK + c_base));
      const uint32_t w2 = __ldg(reinterpret_cast<const uint32_t*>(up_q8 + (k_base + 2) * kK + c_base));
      const uint32_t w3 = __ldg(reinterpret_cast<const uint32_t*>(up_q8 + (k_base + 3) * kK + c_base));
      const uint32_t p0 = __byte_perm(w0, w1, 0x5140);
      const uint32_t p1 = __byte_perm(w2, w3, 0x5140);
      const uint32_t p2 = __byte_perm(w0, w1, 0x7362);
      const uint32_t p3 = __byte_perm(w2, w3, 0x7362);
      sW[buf][sub_g][cg * 4 + 0][rg] = __byte_perm(p0, p1, 0x5410);
      sW[buf][sub_g][cg * 4 + 1][rg] = __byte_perm(p0, p1, 0x7632);
      sW[buf][sub_g][cg * 4 + 2][rg] = __byte_perm(p2, p3, 0x5410);
      sW[buf][sub_g][cg * 4 + 3][rg] = __byte_perm(p2, p3, 0x7632);
      if (local_tid < kBH) {
        // The W8A8 epilogue keeps the down maximum unscaled to preserve tiny rows.
        sScale[buf][sub_g][local_tid] =
            __half2float(__ldg(&up_scale_f16[static_cast<int64_t>(grp) * kK + col0 + local_tid])) * kInt8Factor;
      }
    }
  };

  float pre_sum[4][4] = {{0}};
  float inj_a[4] = {0.f, 0.f, 0.f, 0.f};
  float inj_b[4] = {0.f, 0.f, 0.f, 0.f};
  const int num_pairs = (num_groups + 1) >> 1;

  // 2. Loop over all 4 branches, double-buffering sW across k=64 group pairs (1 __syncthreads per 64 K).
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int64_t col0 = static_cast<int64_t>(b) * kHidden + h0;
    float acc_up[4][4] = {{0}};

    load_w_pair(0, col0, 0);
    __syncthreads();

    for (int gp = 0; gp < num_pairs; ++gp) {
      const int cur = gp & 1;
      if (gp + 1 < num_pairs) {
        load_w_pair(cur ^ 1, col0, gp + 1);
      }

#pragma unroll
      for (int sg = 0; sg < 2; ++sg) {
        const int grp = gp * 2 + sg;
        if (grp >= num_groups) break;
        const int k_off = grp * 32;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sDown[r_loc0][k_off + 4 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sDown[r_loc1][k_off + 4 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sDown[r_loc0][k_off + 4 * t + 16]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sDown[r_loc1][k_off + 4 * t + 16]);

#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int n_col = warp_n * 32 + n * 8;
          const uint32_t b0 = sW[cur][sg][n_col + g][t];
          const uint32_t b1 = sW[cur][sg][n_col + g][t + 4];
          const float ws0 = sScale[cur][sg][n_col + 2 * t];
          const float ws1 = sScale[cur][sg][n_col + 2 * t + 1];

          int32_t d[4] = {0, 0, 0, 0};
          MmaS8M16N8K32(d, a0, a1, a2, a3, b0, b1);
          acc_up[n][0] = fmaf(HcFastIntToFloat(d[0]), ws0, acc_up[n][0]);
          acc_up[n][1] = fmaf(HcFastIntToFloat(d[1]), ws1, acc_up[n][1]);
          acc_up[n][2] = fmaf(HcFastIntToFloat(d[2]), ws0, acc_up[n][2]);
          acc_up[n][3] = fmaf(HcFastIntToFloat(d[3]), ws1, acc_up[n][3]);
        }
      }
      __syncthreads();
    }

    // Fuse Sigmoid + PreMix + Inject in registers (single read of hn and w_inject per branch).
    const float ha_a = (kW8A8 && row_a < rows) ? __ldg(&hn_amax[row_a]) : 1.0f;
    const float ha_b = (kW8A8 && row_b < rows) ? __ldg(&hn_amax[row_b]) : 1.0f;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int c_off = warp_n * 32 + n * 8 + 2 * t;
      const int64_t k_idx = col0 + c_off;

      float wf[8];
      Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(w_inject + k_idx * 4)), wf);

      const auto load_hn = [&](int64_t row, float ha) -> float2 {
        if constexpr (kW8A8) {
          if (!isfinite(ha)) return make_float2(NAN, NAN);
          const uint32_t h2 =
              static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(hn_i8 + row * kK + k_idx)));
          const uint32_t b2 = h2 ^ 0x8080u;
          return make_float2(__uint_as_float(0x4B000000u | (b2 & 0xFFu)) - 8388736.0f,
                             __uint_as_float(0x4B000000u | (b2 >> 8)) - 8388736.0f);
        } else {
          const uint32_t bits = __ldg(reinterpret_cast<const uint32_t*>(hn + row * kK + k_idx));
          if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
          } else {
            return __half22float2(*reinterpret_cast<const half2*>(&bits));
          }
        }
      };
      if (row_a < rows) {
        auto [hv0, hv1] = load_hn(row_a, ha_a);
        const float g0 = Rnd<T>(SigmoidF32(Rnd<T>(acc_up[n][0] * ds_a)));
        const float g1 = Rnd<T>(SigmoidF32(Rnd<T>(acc_up[n][1] * ds_a)));
        pre_sum[n][0] = fmaf(hv0, g0, pre_sum[n][0]);
        pre_sum[n][1] = fmaf(hv1, g1, pre_sum[n][1]);
        if constexpr (kW8A8) {
          // Dequantize before the inject dot product; unscaled INT8 values can overflow it.
          hv0 = (hv0 * (1.0f / 127.0f)) * ha_a;
          hv1 = (hv1 * (1.0f / 127.0f)) * ha_a;
        }
        inj_a[0] = fmaf(hv0, wf[0], fmaf(hv1, wf[4], inj_a[0]));
        inj_a[1] = fmaf(hv0, wf[1], fmaf(hv1, wf[5], inj_a[1]));
        inj_a[2] = fmaf(hv0, wf[2], fmaf(hv1, wf[6], inj_a[2]));
        inj_a[3] = fmaf(hv0, wf[3], fmaf(hv1, wf[7], inj_a[3]));
      }
      if (row_b < rows) {
        auto [hv0, hv1] = load_hn(row_b, ha_b);
        const float g2 = Rnd<T>(SigmoidF32(Rnd<T>(acc_up[n][2] * ds_b)));
        const float g3 = Rnd<T>(SigmoidF32(Rnd<T>(acc_up[n][3] * ds_b)));
        pre_sum[n][2] = fmaf(hv0, g2, pre_sum[n][2]);
        pre_sum[n][3] = fmaf(hv1, g3, pre_sum[n][3]);
        if constexpr (kW8A8) {
          hv0 = (hv0 * (1.0f / 127.0f)) * ha_b;
          hv1 = (hv1 * (1.0f / 127.0f)) * ha_b;
        }
        inj_b[0] = fmaf(hv0, wf[0], fmaf(hv1, wf[4], inj_b[0]));
        inj_b[1] = fmaf(hv0, wf[1], fmaf(hv1, wf[5], inj_b[1]));
        inj_b[2] = fmaf(hv0, wf[2], fmaf(hv1, wf[6], inj_b[2]));
        inj_b[3] = fmaf(hv0, wf[3], fmaf(hv1, wf[7], inj_b[3]));
      }
    }
  }

  // 3. Write pre_out [rows, H] coalesced. With kW8A8 the INT8 sums are scaled by hn_amax * reduction_scale / 127.
  [[maybe_unused]] Int8PreMixScale out_scale_a{};
  [[maybe_unused]] Int8PreMixScale out_scale_b{};
  if constexpr (kW8A8) {
    if (row_a < rows) out_scale_a = MakeInt8PreMixScale(__ldg(&hn_amax[row_a]), reduction_scale);
    if (row_b < rows) out_scale_b = MakeInt8PreMixScale(__ldg(&hn_amax[row_b]), reduction_scale);
  }
  const auto scale_out = [&](float sum, const Int8PreMixScale& out_scale) -> float {
    if constexpr (kW8A8) {
      return ApplyInt8PreMixScale(sum, out_scale);
    } else {
      return sum * reduction_scale;
    }
  };
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const int c_off = h0 + warp_n * 32 + n * 8 + 2 * t;
    if (row_a < rows) {
      const float o0 = scale_out(pre_sum[n][0], out_scale_a);
      const float o1 = scale_out(pre_sum[n][1], out_scale_a);
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        *reinterpret_cast<__nv_bfloat162*>(pre_out + row_a * kHidden + c_off) = __floats2bfloat162_rn(o0, o1);
      } else {
        *reinterpret_cast<half2*>(pre_out + row_a * kHidden + c_off) = __floats2half2_rn(o0, o1);
      }
    }
    if (row_b < rows) {
      const float o2 = scale_out(pre_sum[n][2], out_scale_b);
      const float o3 = scale_out(pre_sum[n][3], out_scale_b);
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        *reinterpret_cast<__nv_bfloat162*>(pre_out + row_b * kHidden + c_off) = __floats2bfloat162_rn(o2, o3);
      } else {
        *reinterpret_cast<half2*>(pre_out + row_b * kHidden + c_off) = __floats2half2_rn(o2, o3);
      }
    }
  }

  // 4. Reduce inject dot-products across t=0..3, merge warp_n=0..1 in smem, then store deterministic per-tile partials.
  constexpr int kNumTiles = kHidden / kBH;
#pragma unroll
  for (int bb = 0; bb < 4; ++bb) {
    inj_a[bb] += __shfl_xor_sync(0xffffffffu, inj_a[bb], 1);
    inj_a[bb] += __shfl_xor_sync(0xffffffffu, inj_a[bb], 2);
    inj_b[bb] += __shfl_xor_sync(0xffffffffu, inj_b[bb], 1);
    inj_b[bb] += __shfl_xor_sync(0xffffffffu, inj_b[bb], 2);
  }
  if (t == 0 && warp_n == 0) {
#pragma unroll
    for (int bb = 0; bb < 4; ++bb) {
      sInj[r_loc0][bb] = inj_a[bb];
      sInj[r_loc1][bb] = inj_b[bb];
    }
  }
  __syncthreads();
  if (t == 0 && warp_n == 1) {
    const int64_t bx = static_cast<int64_t>(blockIdx.x);
    if (row_a < rows) {
      float* dst = gate_accum + (row_a * kNumTiles + bx) * 4;
#pragma unroll
      for (int bb = 0; bb < 4; ++bb) {
        dst[bb] = sInj[r_loc0][bb] + inj_a[bb];
      }
    }
    if (row_b < rows) {
      float* dst = gate_accum + (row_b * kNumTiles + bx) * 4;
#pragma unroll
      for (int bb = 0; bb < 4; ++bb) {
        dst[bb] = sInj[r_loc1][bb] + inj_b[bb];
      }
    }
  }
#endif
}

template <typename T, int kNumTiles>
__global__ void FinalizePostGatePartialsKernel(const float* __restrict__ gate_partials, T* __restrict__ gate_out,
                                               int64_t count, float gate_div, float gate_mul) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t row = i >> 2;
  const int bb = static_cast<int>(i & 3);
  const float* base = gate_partials + row * (kNumTiles * 4) + bb;
  float sum = 0.0f;
#pragma unroll 4
  for (int tx = 0; tx < kNumTiles; ++tx) {
    sum += base[tx * 4];
  }
  const float t = Rnd<T>(Rnd<T>(sum) / gate_div);
  const float u = Rnd<T>(SigmoidF32(t));
  gate_out[i] = from_float<T>(u * gate_mul);
}

// The exceptional-row recompute kernels interleave the rows of a row group over this many blocks (blockIdx.y), so a
// group with many exceptional rows is not recomputed serially by one block.
constexpr int kExceptionalRowSlices = 16;

// Recomputes pre_out of the rows whose down activation is non-finite (scale +Inf) from the 16-bit hn and down rows,
// so signed infinities and Inf * 0 reach the up projection as on the cuBLAS path. Block (x, y) checks rows
// 256 x + y + kExceptionalRowSlices j at once and returns unless one of them is non-finite.
template <typename T, int kHidden>
__global__ void __launch_bounds__(256)
    FixupNonfiniteHcUpRowsKernel(const float* __restrict__ down_scale, const T* __restrict__ down,
                                 const int8_t* __restrict__ up_q8, const half* __restrict__ up_scale_f16,
                                 const T* __restrict__ hn, T* __restrict__ pre_out, int64_t rows, int rank,
                                 float reduction_scale) {
  constexpr int64_t kK = 4 * kHidden;
  __shared__ bool s_nonfinite[256];
  const int tid = static_cast<int>(threadIdx.x);
  const int slice = static_cast<int>(blockIdx.y);
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * 256;
  const bool mine = tid % kExceptionalRowSlices == slice && row0 + tid < rows &&
                    !isfinite(__ldg(&down_scale[row0 + tid]));
  s_nonfinite[tid] = mine;
  if (__syncthreads_or(mine) == 0) return;
  for (int i = slice; i < 256; i += kExceptionalRowSlices) {
    if (!s_nonfinite[i]) continue;
    const int64_t r = row0 + i;
    for (int h = tid * 2; h < kHidden; h += 256 * 2) {
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      for (int b = 0; b < 4; ++b) {
        const int64_t k_idx = static_cast<int64_t>(b) * kHidden + h;
        const float2 up = ProjectNonfiniteDownRow<T>(down + r * rank, up_q8, up_scale_f16, rank, kK, k_idx);
        acc0 = fmaf(to_float<T>(hn[r * kK + k_idx]), Rnd<T>(SigmoidF32(Rnd<T>(up.x))), acc0);
        acc1 = fmaf(to_float<T>(hn[r * kK + k_idx + 1]), Rnd<T>(SigmoidF32(Rnd<T>(up.y))), acc1);
      }
      pre_out[r * kHidden + h] = from_float<T>(acc0 * reduction_scale);
      pre_out[r * kHidden + h + 1] = from_float<T>(acc1 * reduction_scale);
    }
  }
}

// Post-mix (optional) and branch-wise RMSNorm of one row by kHidden / 8 threads: thread i owns elements
// [8 i, 8 i + 8) of each branch. NormVec8B4W8A8Kernel and RecomputeExceptionalHc8W8A8RowsKernel share it, so a
// recomputed row is bit-identical to the one the norm kernel quantized.
template <typename T, bool kPost, int kHidden>
__device__ __forceinline__ void NormRowVec8B4(const T* __restrict__ streams, const T* __restrict__ prev_out,
                                              const T* __restrict__ prev_gate, const T* __restrict__ norm_w,
                                              T* __restrict__ streams_out, float epsilon, int64_t row,
                                              float* sm_red, float (&out_reg)[4][8]) {
  constexpr int kWarps = (kHidden / 8) / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t row_base = row * (4 * kHidden);

  float prev_b[8];
  if constexpr (kPost) {
    Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(prev_out + row * kHidden) + tid), prev_b);
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int64_t base = row_base + static_cast<int64_t>(c) * kHidden;
    float v_reg[8];
    Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(streams + base) + tid), v_reg);
    if constexpr (kPost) {
      const float gate_c = to_float<T>(__ldg(prev_gate + row * 4 + c));
#pragma unroll
      for (int m = 0; m < 8; ++m) v_reg[m] = Rnd<T>(fmaf(gate_c, prev_b[m], v_reg[m]));
      if (streams_out != nullptr) {
        reinterpret_cast<uint4*>(streams_out + base)[tid] = Pack8<T>(v_reg);
      }
    }

    float sum_sq = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; ++m) sum_sq += v_reg[m] * v_reg[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    if (lane == 0) sm_red[warp] = sum_sq;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total += sm_red[w];
    const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kHidden)) + epsilon);

    float nw[8];
    Unpack8<T>(__ldg(reinterpret_cast<const uint4*>(norm_w + static_cast<int64_t>(c) * kHidden) + tid), nw);
#pragma unroll
    for (int m = 0; m < 8; ++m) out_reg[c][m] = Rnd<T>(v_reg[m] * inv_rms * nw[m]);
    __syncthreads();
  }
}

// Fused 4-branch RMSNorm + optional post-mix + symmetric per-row INT8 quantization of the normalized streams. A row
// with a non-finite normalized value gets hn_amax = +Inf and zero bytes (recomputed later from the inputs).
template <typename T, bool kPost, int kHidden>
__global__ void __launch_bounds__(kHidden / 8, 2)
    NormVec8B4W8A8Kernel(const T* __restrict__ streams, const T* __restrict__ prev_out,
                         const T* __restrict__ prev_gate, const T* __restrict__ norm_w,
                         int8_t* __restrict__ hn_i8, float* __restrict__ hn_amax,
                         T* __restrict__ streams_out, float epsilon) {
  static_assert(kHidden == 2560 || kHidden == 2048, "unsupported fixed hidden size");
  constexpr int kWarps = (kHidden / 8) / 32;
  __shared__ float sm_red[kWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t row_base = row * (4 * kHidden);

  float out_reg[4][8];
  NormRowVec8B4<T, kPost, kHidden>(streams, prev_out, prev_gate, norm_w, streams_out, epsilon, row, sm_red, out_reg);

  float local_amax = 0.0f;
  bool nonfinite = false;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      nonfinite |= !isfinite(out_reg[c][m]);
      local_amax = fmaxf(local_amax, fabsf(out_reg[c][m]));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
  if (lane == 0) sm_red[warp] = local_amax;
  const bool row_nonfinite = __syncthreads_or(nonfinite) != 0;

  float row_amax = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) row_amax = fmaxf(row_amax, sm_red[w]);
  if (tid == 0) {
    hn_amax[row] = row_nonfinite ? INFINITY : row_amax;
  }
  if (row_nonfinite) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      reinterpret_cast<uint2*>(hn_i8 + row_base + static_cast<int64_t>(c) * kHidden)[tid] = make_uint2(0, 0);
    }
    return;
  }
  const float inv = row_amax > 0.0f ? 127.0f / row_amax : 0.0f;
  const bool inv_overflows = !isfinite(inv);

  auto q_byte = [&](float x) -> uint8_t {
    const int qi = __float2int_rn(inv_overflows ? __fdiv_rn(x, row_amax) * 127.0f : x * inv);
    return static_cast<uint8_t>(static_cast<int8_t>(qi > 127 ? 127 : (qi < -127 ? -127 : qi)));
  };
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int64_t base = row_base + static_cast<int64_t>(c) * kHidden;
    uint32_t p0 = static_cast<uint32_t>(q_byte(out_reg[c][0])) |
                  (static_cast<uint32_t>(q_byte(out_reg[c][1])) << 8) |
                  (static_cast<uint32_t>(q_byte(out_reg[c][2])) << 16) |
                  (static_cast<uint32_t>(q_byte(out_reg[c][3])) << 24);
    uint32_t p1 = static_cast<uint32_t>(q_byte(out_reg[c][4])) |
                  (static_cast<uint32_t>(q_byte(out_reg[c][5])) << 8) |
                  (static_cast<uint32_t>(q_byte(out_reg[c][6])) << 16) |
                  (static_cast<uint32_t>(q_byte(out_reg[c][7])) << 24);
    reinterpret_cast<uint2*>(hn_i8 + base)[tid] = make_uint2(p0, p1);
  }
}

// W8A8 prefill: recomputes the exceptional rows the INT8 kernels cannot represent.
// - A row whose normalized streams are non-finite (hn_amax = +Inf) is recomputed from the op inputs as the 16-bit
//   path computes it: the normalized row (bit-identical to NormVec8B4W8A8Kernel), the down projection and ScaledSiLU
//   with the grouped weights, the up projection, PreMix, and the injection with post_gate. Signed infinities and
//   Inf * 0 therefore match the path without W8A8.
// - A finite row whose down activation is non-finite (down_amax = +Inf) keeps its INT8 normalized streams; only its
//   PreMix is recomputed from the exact 16-bit down row, as FixupNonfiniteHcUpRowsKernel does for the fused up path.
// Block (x, y) checks rows kHidden / 8 x + y + kExceptionalRowSlices j at once and returns unless one of them is
// exceptional.
template <typename T, bool kPost, int kHidden>
__global__ void __launch_bounds__(kHidden / 8)
    RecomputeExceptionalHc8W8A8RowsKernel(const float* __restrict__ hn_amax, const float* __restrict__ down_amax,
                                          const T* __restrict__ streams, const T* __restrict__ prev_out,
                                          const T* __restrict__ prev_gate, const T* __restrict__ norm_w,
                                          const int8_t* __restrict__ hn_i8, const T* __restrict__ nonfinite_down,
                                          const int8_t* __restrict__ down_q8, const half* __restrict__ down_scale_f16,
                                          const int8_t* __restrict__ up_q8, const half* __restrict__ up_scale_f16,
                                          const T* __restrict__ w_inject, T* __restrict__ pre_out,
                                          T* __restrict__ post_gate, int64_t rows, int rank, float epsilon,
                                          float silu_alpha, float reduction_scale, float gate_div, float gate_mul) {
  constexpr int kBlock = kHidden / 8;
  constexpr int kWarps = kBlock / 32;
  constexpr int64_t kK = 4 * kHidden;
  // 0: finite row, 1: recompute from the inputs, 2: INT8 streams with the exact down row.
  __shared__ unsigned char s_kind[kBlock];
  __shared__ float hn_s[kK];
  __shared__ float down_s[256];
  __shared__ float sm_red[kWarps];
  __shared__ float inj_s[kWarps][4];
  static_assert(kBlock % kExceptionalRowSlices == 0, "row slices must divide the row group");
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slice = static_cast<int>(blockIdx.y);

  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * kBlock;
  unsigned char kind = 0;
  if (tid % kExceptionalRowSlices == slice && row0 + tid < rows) {
    kind = !isfinite(__ldg(&hn_amax[row0 + tid])) ? 1 : (!isfinite(__ldg(&down_amax[row0 + tid])) ? 2 : 0);
  }
  s_kind[tid] = kind;
  if (__syncthreads_or(kind != 0) == 0) return;

  for (int i = slice; i < kBlock; i += kExceptionalRowSlices) {
    if (s_kind[i] == 0) continue;
    const int64_t row = row0 + i;
    const bool exact_row = s_kind[i] == 1;
    const float ha = __ldg(&hn_amax[row]);

    if (exact_row) {
      float out_reg[4][8];
      NormRowVec8B4<T, kPost, kHidden>(streams, prev_out, prev_gate, norm_w, nullptr, epsilon, row, sm_red, out_reg);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int m = 0; m < 8; ++m) hn_s[c * kHidden + tid * 8 + m] = out_reg[c][m];
      }
      __syncthreads();
      for (int r = tid; r < rank; r += kBlock) {
        float raw = 0.0f;
        for (int64_t k = 0; k < kK; ++k) {
          const float w = Rnd<T>(down_q8[k * rank + r] * __half2float(down_scale_f16[(k >> 5) * rank + r]));
          raw = fmaf(hn_s[k], w, raw);
        }
        const float z = Rnd<T>(Rnd<T>(raw) * silu_alpha);
        down_s[r] = Rnd<T>(z * Rnd<T>(SigmoidF32(z)));
      }
      float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int64_t k = tid; k < kK; k += kBlock) {
#pragma unroll
        for (int b = 0; b < 4; ++b) inj[b] = fmaf(hn_s[k], to_float<T>(w_inject[k * 4 + b]), inj[b]);
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) inj[b] += __shfl_xor_sync(0xffffffffu, inj[b], off);
        if (lane == 0) inj_s[warp][b] = inj[b];
      }
      __syncthreads();
      if (tid < 4) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += inj_s[w][tid];
        const float tt = Rnd<T>(Rnd<T>(sum) / gate_div);
        post_gate[row * 4 + tid] = from_float<T>(Rnd<T>(SigmoidF32(tt)) * gate_mul);
      }
    } else {
      for (int r = tid; r < rank; r += kBlock) down_s[r] = to_float<T>(nonfinite_down[row * rank + r]);
      for (int64_t k = tid; k < kK; k += kBlock) hn_s[k] = static_cast<float>(hn_i8[row * kK + k]);
      __syncthreads();
    }

    // As in FusedHcUpPreMixInjectHc8Kernel: INT8 sums use the INT8 PreMix scale, 16-bit sums reduction_scale in FP32.
    const Int8PreMixScale int8_scale = MakeInt8PreMixScale(ha, reduction_scale);
    for (int h = tid * 2; h < kHidden; h += kBlock * 2) {
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      for (int b = 0; b < 4; ++b) {
        const int64_t k_idx = static_cast<int64_t>(b) * kHidden + h;
        const float2 up = ProjectNonfiniteDownRow<T>(down_s, up_q8, up_scale_f16, rank, kK, k_idx);
        acc0 = fmaf(hn_s[k_idx], Rnd<T>(SigmoidF32(Rnd<T>(up.x))), acc0);
        acc1 = fmaf(hn_s[k_idx + 1], Rnd<T>(SigmoidF32(Rnd<T>(up.y))), acc1);
      }
      const float o0 = exact_row ? acc0 * reduction_scale : ApplyInt8PreMixScale(acc0, int8_scale);
      const float o1 = exact_row ? acc1 * reduction_scale : ApplyInt8PreMixScale(acc1, int8_scale);
      pre_out[row * kHidden + h] = from_float<T>(o0);
      pre_out[row * kHidden + h + 1] = from_float<T>(o1);
    }
    __syncthreads();
  }
}

constexpr int kPackDownChunks = 16;

// Pass 1: compute per-column max abs of down_q8 [features, rank] across 16 K-chunks (32-col coalesced warps).
__global__ void __launch_bounds__(256)
    PackDownColInt8MaxKernel(const int8_t* __restrict__ down_q8, const half* __restrict__ down_scale_f16,
                             float* __restrict__ col_max_part, int features, int rank) {
  const int col = static_cast<int>(blockIdx.x) * 32 + (static_cast<int>(threadIdx.x) & 31);
  const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
  const int chunk = static_cast<int>(blockIdx.y);       // 0..15
  if (col >= rank) return;
  const int total_groups = features >> 5;
  const int groups_per_chunk = total_groups / kPackDownChunks;
  const int g0 = chunk * groups_per_chunk;
  const int g1 = (chunk + 1 == kPackDownChunks) ? total_groups : (g0 + groups_per_chunk);

  float local_max = 0.0f;
  for (int grp = g0 + warp; grp < g1; grp += 8) {
    const float sc = fabsf(__half2float(__ldg(&down_scale_f16[static_cast<int64_t>(grp) * rank + col])));
    const int8_t* p = down_q8 + static_cast<int64_t>(grp * 32) * rank + col;
    int m = 0;
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
      int v = static_cast<int>(__ldg(p + static_cast<int64_t>(j) * rank));
      v = v < 0 ? -v : v;
      if (v > m) m = v;
    }
    local_max = fmaxf(local_max, sc * static_cast<float>(m));
  }

  __shared__ float sm[8][32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  sm[warp][lane] = local_max;
  __syncthreads();
  if (warp == 0) {
    float cmax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) cmax = fmaxf(cmax, sm[w][lane]);
    col_max_part[static_cast<int64_t>(chunk) * rank + col] = cmax;
  }
}

// Pass 2: transpose & requantize down_q8 [features, rank] -> down_col_i8 [rank, features] + down_col_sc [rank]
// with 32x32 shared-memory transpose so both reads and writes are 32-byte coalesced.
__global__ void __launch_bounds__(256)
    PackDownColInt8QuantKernel(const int8_t* __restrict__ down_q8, const half* __restrict__ down_scale_f16,
                               const float* __restrict__ col_max_part, int8_t* __restrict__ down_col_i8,
                               float* __restrict__ down_col_sc, int features, int rank) {
  const int col0 = static_cast<int>(blockIdx.x) * 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
  const int chunk = static_cast<int>(blockIdx.y);       // 0..15
  const int col = col0 + lane;

  __shared__ float s_inv[32];
  __shared__ int8_t s_tile[32][33];

  if (warp == 0 && col < rank) {
    float cmax = 0.0f;
#pragma unroll
    for (int ch = 0; ch < kPackDownChunks; ++ch) {
      cmax = fmaxf(cmax, col_max_part[static_cast<int64_t>(ch) * rank + col]);
    }
    if (chunk == 0) {
      down_col_sc[col] = cmax * (1.0f / 127.0f);
    }
    s_inv[lane] = (cmax > 0.0f && isfinite(cmax)) ? (127.0f / cmax) : 0.0f;
  }
  __syncthreads();

  const int total_groups = features >> 5;
  const int groups_per_chunk = total_groups / kPackDownChunks;
  const int g0 = chunk * groups_per_chunk;
  const int g1 = (chunk + 1 == kPackDownChunks) ? total_groups : (g0 + groups_per_chunk);
  const float inv = (col < rank) ? s_inv[lane] : 0.0f;

  for (int grp = g0; grp < g1; ++grp) {
    const float factor = (col < rank)
                             ? (__half2float(__ldg(&down_scale_f16[static_cast<int64_t>(grp) * rank + col])) * inv)
                             : 0.0f;
    const int k_base = grp * 32;
    const int8_t* src_base = down_q8 + static_cast<int64_t>(k_base) * rank + col;
#pragma unroll
    for (int j = warp; j < 32; j += 8) {
      int8_t qv = 0;
      if (col < rank) {
        const int qi = __float2int_rn(static_cast<float>(__ldg(src_base + static_cast<int64_t>(j) * rank)) * factor);
        qv = static_cast<int8_t>(qi > 127 ? 127 : (qi < -127 ? -127 : qi));
      }
      s_tile[lane][j] = qv;
    }
    __syncthreads();
#pragma unroll
    for (int r_sub = warp; r_sub < 32; r_sub += 8) {
      if (col0 + r_sub < rank) {
        down_col_i8[static_cast<int64_t>(col0 + r_sub) * features + k_base + lane] = s_tile[r_sub][lane];
      }
    }
    __syncthreads();
  }
}

// Fused epilogue for W8A8 HC Down: dequantize INT32 -> ScaledSiLU -> symmetric INT8 [rows, rank]. A row whose
// normalized streams or down activation are non-finite gets down_amax = +Inf (recomputed later); for a finite
// normalized row the 16-bit down row is kept so the up projection sees its signed infinities.
template <typename T>
__global__ void __launch_bounds__(256)
    DequantDownSiluQuantInt8Kernel(const int32_t* __restrict__ c_i32, const float* __restrict__ hn_amax,
                                   const float* __restrict__ down_col_sc, int8_t* __restrict__ down_i8,
                                   float* __restrict__ down_amax, T* __restrict__ nonfinite_down,
                                   int64_t rows, int rank, float silu_alpha) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float amax_hn = __ldg(&hn_amax[row]);

  float val = 0.0f;
  if (tid < rank) {
    const float raw = isfinite(amax_hn)
                          ? (static_cast<float>(c_i32[row * rank + tid]) * (1.0f / 127.0f) * __ldg(&down_col_sc[tid])) *
                                amax_hn
                          : NAN;
    const float z = Rnd<T>(Rnd<T>(raw) * silu_alpha);
    val = Rnd<T>(z * Rnd<T>(SigmoidF32(z)));
  }

  float amax = fabsf(val);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  __shared__ float sm[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) sm[warp] = amax;
  const bool nonfinite = __syncthreads_or(!isfinite(val)) != 0;

  float row_max = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) row_max = fmaxf(row_max, sm[w]);
  if (tid == 0) {
    down_amax[row] = nonfinite ? INFINITY : row_max;
  }
  if (tid < rank) {
    if (nonfinite) {
      // The up projection must distinguish signed infinities and Inf * 0, not just propagate a NaN.
      nonfinite_down[row * rank + tid] = static_cast<T>(val);
      down_i8[row * rank + tid] = 0;
      return;
    }
    const float inv = row_max > 0.0f ? 127.0f / row_max : 0.0f;
    const int qi = __float2int_rn(isfinite(inv) ? val * inv : __fdiv_rn(val, row_max) * 127.0f);
    down_i8[row * rank + tid] = static_cast<int8_t>(qi > 127 ? 127 : (qi < -127 ? -127 : qi));
  }
}

}  // namespace

bool HyperConnectionFusedHc8UpKernelImageReady() {
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  return sm80_image.Get([](int /*device*/) {
    return onnxruntime::cuda::KernelImagesAtLeast(80, FusedHcUpPreMixInjectHc8Kernel<half, 2048>,
                                                  FusedHcUpPreMixInjectHc8Kernel<__nv_bfloat16, 2048>);
  });
}

namespace {

// W8A8 prefill runs in row chunks so its scratch is bounded by the chunk instead of the prompt length
// (84 MiB at 8192 rows for C = 4, H = 2048, R = 256; 102 MiB for H = 2560).
constexpr int64_t kHc8W8A8ChunkRows = 8192;
static_assert(kHc8W8A8ChunkRows % 64 == 0, "chunks must align to the fused up kernel's 64-row tiles");

}  // namespace

size_t HyperConnectionLowRankMixFusedHc8UpScratchBytes(const HyperConnectionLowRankMixConfig& config) {
  const size_t rows = static_cast<size_t>(config.rows);
  const size_t R = static_cast<size_t>(config.rank);
  const size_t num_tiles = static_cast<size_t>(config.hidden / 64);
  return Align256(rows * R) +                             // down_i8
         Align256(rows * sizeof(float)) +                 // down_scale
         Align256(rows * num_tiles * 4 * sizeof(float));  // gate_partials
}

template <typename T>
Status LaunchHyperConnectionLowRankMixFusedHc8Up(cudaStream_t stream,
                                                 const HyperConnectionLowRankMixConfig& config,
                                                 const HyperConnectionLowRankMixTensors<T>& tensors,
                                                 const T* hn, const T* down, uint8_t* scratch) {
  if constexpr (sizeof(T) != 2) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Fused hc8 up prefill requires 16-bit T");
  } else {
    const int64_t rows = config.rows;
    const int rank = config.rank;
    const size_t num_tiles = static_cast<size_t>(config.hidden / 64);
    uint8_t* p = scratch;
    auto take = [&p](size_t bytes) -> uint8_t* {
      uint8_t* out = p;
      p += Align256(bytes);
      return out;
    };
    int8_t* down_i8 = reinterpret_cast<int8_t*>(take(static_cast<size_t>(rows) * static_cast<size_t>(rank)));
    float* down_sc = reinterpret_cast<float*>(take(static_cast<size_t>(rows) * sizeof(float)));
    float* gate_partials = reinterpret_cast<float*>(take(static_cast<size_t>(rows) * num_tiles * 4 * sizeof(float)));

    QuantizeDownRowsInt8Kernel<T><<<static_cast<int>(rows), 256, 0, stream>>>(down, down_i8, down_sc, rows, rank);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    const dim3 grid(static_cast<unsigned>(num_tiles), static_cast<unsigned>((rows + 63) / 64));
    const int64_t gate_count = rows * 4;
    const unsigned fixup_blocks = static_cast<unsigned>((rows + 255) / 256);
    auto launch = [&]<int kHidden, int kNumTiles>() -> Status {
      FusedHcUpPreMixInjectHc8Kernel<T, kHidden, false><<<grid, 256, 0, stream>>>(
          down_i8, down_sc, tensors.up_q8, static_cast<const half*>(tensors.up_scale_f16), hn, nullptr, nullptr,
          tensors.inject_weight, tensors.pre_output, gate_partials, rows, rank, config.reduction_scale);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      FinalizePostGatePartialsKernel<T, kNumTiles><<<static_cast<int>(BlocksFor(gate_count)), kThreads, 0, stream>>>(
          gate_partials, tensors.post_gate, gate_count, config.gate_div, config.gate_mul);
      FixupNonfiniteHcUpRowsKernel<T, kHidden><<<dim3(fixup_blocks, kExceptionalRowSlices), 256, 0, stream>>>(
          down_sc, down, tensors.up_q8, static_cast<const half*>(tensors.up_scale_f16), hn, tensors.pre_output, rows,
          rank, config.reduction_scale);
      return CUDA_CALL(cudaGetLastError());
    };
    return config.hidden == 2048 ? launch.template operator()<2048, 32>() : launch.template operator()<2560, 40>();
  }
}

size_t HyperConnectionLowRankMixFusedHc8W8A8ScratchBytes(const HyperConnectionLowRankMixConfig& config) {
  const size_t chunk_rows = static_cast<size_t>(std::min(config.rows, kHc8W8A8ChunkRows));
  const size_t features = static_cast<size_t>(config.branches) * static_cast<size_t>(config.hidden);
  const size_t R = static_cast<size_t>(config.rank);
  const size_t num_tiles = static_cast<size_t>(config.hidden / 64);
  return Align256(chunk_rows * features) +                                     // hn_i8
         Align256(chunk_rows * sizeof(float)) +                                // hn_amax
         Align256(R * features) +                                              // down_col_i8
         Align256(R * sizeof(float)) +                                         // down_col_sc
         Align256(static_cast<size_t>(kPackDownChunks) * R * sizeof(float)) +  // col_max_part
         Align256(chunk_rows * R * sizeof(int32_t)) +                          // c_i32
         Align256(chunk_rows * R) +                                            // down_i8
         Align256(chunk_rows * sizeof(float)) +                                // down_amax
         Align256(chunk_rows * R * sizeof(uint16_t)) +                         // nonfinite_down
         Align256(chunk_rows * num_tiles * 4 * sizeof(float));                 // gate_partials
}

template <typename T>
Status LaunchHyperConnectionLowRankMixFusedHc8W8A8(cublasHandle_t cublas, cudaStream_t stream,
                                                   const HyperConnectionLowRankMixConfig& config,
                                                   const HyperConnectionLowRankMixTensors<T>& tensors,
                                                   uint8_t* scratch) {
  if constexpr (sizeof(T) != 2) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Fused hc8 W8A8 prefill requires 16-bit T");
  } else {
    const int64_t total_rows = config.rows;
    const int64_t max_chunk = std::min(total_rows, kHc8W8A8ChunkRows);
    const int features = config.branches * config.hidden;
    const int hidden = config.hidden;
    const int rank = config.rank;
    const size_t num_tiles = static_cast<size_t>(hidden / 64);
    const size_t chunk_sz = static_cast<size_t>(max_chunk);
    uint8_t* p = scratch;
    auto take = [&p](size_t bytes) -> uint8_t* {
      uint8_t* out = p;
      p += Align256(bytes);
      return out;
    };
    int8_t* hn_i8 = reinterpret_cast<int8_t*>(take(chunk_sz * static_cast<size_t>(features)));
    float* hn_amax = reinterpret_cast<float*>(take(chunk_sz * sizeof(float)));
    int8_t* down_col_i8 = reinterpret_cast<int8_t*>(take(static_cast<size_t>(rank) * static_cast<size_t>(features)));
    float* down_col_sc = reinterpret_cast<float*>(take(static_cast<size_t>(rank) * sizeof(float)));
    float* col_max_part =
        reinterpret_cast<float*>(take(static_cast<size_t>(kPackDownChunks) * static_cast<size_t>(rank) * sizeof(float)));
    int32_t* c_i32 = reinterpret_cast<int32_t*>(take(chunk_sz * static_cast<size_t>(rank) * sizeof(int32_t)));
    int8_t* down_i8 = reinterpret_cast<int8_t*>(take(chunk_sz * static_cast<size_t>(rank)));
    float* down_amax = reinterpret_cast<float*>(take(chunk_sz * sizeof(float)));
    T* nonfinite_down = reinterpret_cast<T*>(take(chunk_sz * static_cast<size_t>(rank) * sizeof(T)));
    float* gate_partials = reinterpret_cast<float*>(take(chunk_sz * num_tiles * 4 * sizeof(float)));
    const half* down_scale = static_cast<const half*>(tensors.down_scale_f16);
    const half* up_scale = static_cast<const half*>(tensors.up_scale_f16);

    // 1. Pack down_q8 [features, rank] -> per-column symmetric INT8 [rank, features] + scales (once for all chunks).
    const dim3 pack_grid(static_cast<unsigned>((rank + 31) / 32), static_cast<unsigned>(kPackDownChunks));
    PackDownColInt8MaxKernel<<<pack_grid, 256, 0, stream>>>(tensors.down_q8, down_scale, col_max_part, features, rank);
    PackDownColInt8QuantKernel<<<pack_grid, 256, 0, stream>>>(
        tensors.down_q8, down_scale, col_max_part, down_col_i8, down_col_sc, features, rank);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    const bool has_post = tensors.prev_block_output != nullptr;
    for (int64_t row0 = 0; row0 < total_rows; row0 += max_chunk) {
      const int64_t rows = std::min(max_chunk, total_rows - row0);
      const T* streams = tensors.streams + row0 * features;
      const T* prev_out = has_post ? tensors.prev_block_output + row0 * hidden : nullptr;
      const T* prev_gate = has_post ? tensors.prev_post_gate + row0 * 4 : nullptr;
      T* streams_out = has_post && tensors.streams_out != nullptr ? tensors.streams_out + row0 * features : nullptr;
      T* pre_output = tensors.pre_output + row0 * hidden;
      T* post_gate = tensors.post_gate + row0 * 4;

      auto run_chunk = [&]<bool kPost, int kHidden, int kNumTiles>() -> Status {
        // 2. Fused post-mix, RMSNorm, and per-row INT8 quantization of the normalized streams.
        NormVec8B4W8A8Kernel<T, kPost, kHidden><<<static_cast<unsigned>(rows), kHidden / 8, 0, stream>>>(
            streams, prev_out, prev_gate, tensors.norm_scale, hn_i8, hn_amax, streams_out, config.epsilon);
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

        // 3. W8A8 INT8 Tensor Core down GEMM: c_i32 [rows, rank] = hn_i8 [rows, features] * down_col_i8^T.
        const int32_t alpha_i32 = 1;
        const int32_t beta_i32 = 0;
        CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, rank, static_cast<int>(rows), features, &alpha_i32,
            down_col_i8, CUDA_R_8I, features, hn_i8, CUDA_R_8I, features, &beta_i32,
            c_i32, CUDA_R_32I, rank, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));

        // 4. Fused dequant + ScaledSiLU + INT8 row quantization -> down_i8 [rows, rank] + down_amax [rows].
        DequantDownSiluQuantInt8Kernel<T><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            c_i32, hn_amax, down_col_sc, down_i8, down_amax, nonfinite_down, rows, rank, config.silu_alpha);
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

        // 5. Deterministic fused hc8 up, PreMix, and InjectPostGate on the INT8 normalized streams.
        const dim3 grid(static_cast<unsigned>(kNumTiles), static_cast<unsigned>((rows + 63) / 64));
        const int64_t gate_count = rows * 4;
        FusedHcUpPreMixInjectHc8Kernel<T, kHidden, true><<<grid, 256, 0, stream>>>(
            down_i8, down_amax, tensors.up_q8, up_scale, nullptr, hn_i8, hn_amax, tensors.inject_weight, pre_output,
            gate_partials, rows, rank, config.reduction_scale);
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
        FinalizePostGatePartialsKernel<T, kNumTiles><<<static_cast<int>(BlocksFor(gate_count)), kThreads, 0, stream>>>(
            gate_partials, post_gate, gate_count, config.gate_div, config.gate_mul);

        // 6. Exact recompute of the rows with non-finite normalized streams or down activations.
        RecomputeExceptionalHc8W8A8RowsKernel<T, kPost, kHidden>
            <<<dim3(static_cast<unsigned>((rows + kHidden / 8 - 1) / (kHidden / 8)), kExceptionalRowSlices),
               kHidden / 8, 0, stream>>>(
                hn_amax, down_amax, streams, prev_out, prev_gate, tensors.norm_scale, hn_i8, nonfinite_down,
                tensors.down_q8, down_scale, tensors.up_q8, up_scale, tensors.inject_weight, pre_output, post_gate, rows,
                rank, config.epsilon, config.silu_alpha, config.reduction_scale, config.gate_div, config.gate_mul);
        return CUDA_CALL(cudaGetLastError());
      };
      Status status;
      if (hidden == 2048) {
        status = has_post ? run_chunk.template operator()<true, 2048, 32>()
                          : run_chunk.template operator()<false, 2048, 32>();
      } else {
        status = has_post ? run_chunk.template operator()<true, 2560, 40>()
                          : run_chunk.template operator()<false, 2560, 40>();
      }
      ORT_RETURN_IF_ERROR(status);
    }
    return Status::OK();
  }
}

#define INSTANTIATE(T)                                                                           \
  template bool CanUseFusedHyperConnectionLowRankMix<T>(const cudaDeviceProp&,                   \
                                                        const HyperConnectionLowRankMixConfig&); \
  template Status QuantizeHyperConnectionHc8AlongRows<T>(cudaStream_t, const T*, int64_t,        \
                                                         int64_t, int8_t*, void*);               \
  template Status DequantizeHyperConnectionHc8AlongRows<T>(cudaStream_t, const int8_t*,          \
                                                           const void*, int64_t, int64_t, T*);   \
  template Status LaunchHyperConnectionLowRankMixFused<T>(                                       \
      const cudaDeviceProp&, cudaStream_t, const HyperConnectionLowRankMixConfig&,               \
      const HyperConnectionLowRankMixTensors<T>&, float*, bool);                                 \
  template Status LaunchHyperConnectionLowRankMixUnfused<T>(                                     \
      cublasHandle_t, cudaStream_t, const HyperConnectionLowRankMixConfig&,                      \
      const HyperConnectionLowRankMixTensors<T>&, T*, T*, T*);                                   \
  template Status LaunchHyperConnectionLowRankMixFusedHc8Up<T>(                                  \
      cudaStream_t, const HyperConnectionLowRankMixConfig&,                                      \
      const HyperConnectionLowRankMixTensors<T>&, const T*, const T*, uint8_t*);                 \
  template Status LaunchHyperConnectionLowRankMixFusedHc8W8A8<T>(                                \
      cublasHandle_t, cudaStream_t, const HyperConnectionLowRankMixConfig&,                      \
      const HyperConnectionLowRankMixTensors<T>&, uint8_t*);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(__nv_bfloat16)

#undef INSTANTIATE

}  // namespace onnxruntime::contrib::cuda
