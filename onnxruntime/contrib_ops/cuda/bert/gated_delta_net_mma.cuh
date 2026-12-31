// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Device-side building blocks shared by the fused chunked engine
// (gated_delta_net_impl.cu) and the split K1/K2 engine (gated_delta_net_split_impl.cu):
// the m16n8k16 fragment loaders, the shared-memory GEMM they drive, the within-chunk
// decay scan, and the exact (I + M)^-1 construction; and the eight-lane column dot product
// of the staged decode engine and GatedDeltaNetMixer.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <mutex>
#include <unordered_set>

#include "contrib_ops/cuda/bert/gated_delta_net_impl.h"
#include "contrib_ops/cuda/bert/gated_delta_net_plan.h"
#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace gated_delta_net {

constexpr int kChunkedThreads = 512;
constexpr int kChunkedWarps = kChunkedThreads / 32;

__device__ __forceinline__ float SoftPlus(float x) {
  // log1p(exp(x)) without overflow.
  return x > 20.0f ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float Sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

// Resolve the [start, start+len) token range of sequence `b`, guarding malformed device
// offsets so a bad producer cannot steer an out-of-bounds access.
__device__ __forceinline__ void SequenceRange(const int32_t* cu_seqlens, int b, int64_t total,
                                              int64_t uniform_len, int64_t* start, int64_t* len) {
  if (cu_seqlens == nullptr) {
    *start = static_cast<int64_t>(b) * uniform_len;
    *len = uniform_len;
  } else {
    int64_t s = static_cast<int64_t>(cu_seqlens[b]);
    int64_t e = static_cast<int64_t>(cu_seqlens[b + 1]);
    s = s < 0 ? 0 : (s > total ? total : s);
    e = e < 0 ? 0 : (e > total ? total : e);
    *start = s;
    *len = e > s ? e - s : 0;
  }
}

// Effective per-token decay and beta, after the optional fused activations.
__device__ __forceinline__ float EffectiveDecay(float raw, const float* a_log, const float* dt_bias,
                                                int h, int k, int dk, bool dt_bias_per_key_dim,
                                                float gate_lower_bound, GateActivation act) {
  if (act == GateActivation::kSoftplusDecay) {
    const float bias = dt_bias != nullptr ? dt_bias[dt_bias_per_key_dim ? (h * dk + k) : h] : 0.0f;
    const float scale = a_log != nullptr ? -__expf(a_log[h]) : -1.0f;
    return scale * SoftPlus(raw + bias);
  }
  if (act == GateActivation::kSigmoidDecay) {
    const float bias = dt_bias != nullptr ? dt_bias[dt_bias_per_key_dim ? (h * dk + k) : h] : 0.0f;
    const float scale = a_log != nullptr ? __expf(a_log[h]) : 1.0f;
    return gate_lower_bound * Sigmoid(scale * (raw + bias));
  }
  return raw;
}

__device__ __forceinline__ float EffectiveDecay(float raw, const float* a_log, const float* dt_bias,
                                                int h, GateActivation act,
                                                float gate_lower_bound) {
  return EffectiveDecay(raw, a_log, dt_bias, h, 0, 1, false, gate_lower_bound, act);
}

__device__ __forceinline__ float EffectiveBeta(float raw, BetaActivation act) {
  return act == BetaActivation::kSigmoid ? Sigmoid(raw) : raw;
}

// The decode engines that carry a 128-row state column with eight lanes (the staged decode kernel and
// GatedDeltaNetMixer) share this arithmetic: lane j of the eight holds rows 32 i + 4 j + e (i, e in [0, 4)). Returns
// the dot product of the column with the same rows of a key or query vector, complete in all eight lanes.
__device__ __forceinline__ float ColumnDot8Lanes(const float4 (&column)[4], const float4 (&vec)[4]) {
  float acc[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc[i] = column[i].x * vec[i].x;
    acc[i] = fmaf(column[i].y, vec[i].y, acc[i]);
    acc[i] = fmaf(column[i].z, vec[i].z, acc[i]);
    acc[i] = fmaf(column[i].w, vec[i].w, acc[i]);
  }
  float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  return sum;
}

// Descriptor fields the kernels read at run time; everything else is a template parameter.
struct KernelParams {
  int64_t total_tokens;
  int64_t uniform_len;
  int num_heads_q;
  int num_heads_k;
  int num_heads_v;
  float scale;
  float gate_lower_bound;
  GateActivation gate_activation;
  BetaActivation beta_activation;
  UpdateRule update_rule;
  bool qk_l2_norm;
  int state_update_capacity;
  int decay_per_key_dim_flag;
  int dt_bias_per_key_dim_flag;
  Bf16Precision bf16_precision;
  // Hybrid dispatch. The chunked and recurrent launches use complementary predicates, so
  // every row is computed exactly once.
  bool state_update_tail_pass;
  bool short_row_tail_pass;
};

// ---------------------------------------------------------------------------
// mma.sync.m16n8k16 helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ElemToFloat(__half x) { return __half2float(x); }
__device__ __forceinline__ float ElemToFloat(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T FloatToElem(float x);
template <>
__device__ __forceinline__ __half FloatToElem<__half>(float x) {
  return __float2half(x);
}
template <>
__device__ __forceinline__ __nv_bfloat16 FloatToElem<__nv_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}

// Scale in fp32 and round once; narrowing the factor to T first would add a second rounding.
template <typename T>
__device__ __forceinline__ T ScaleElem(T a, float scale) {
  return FloatToElem<T>(ElemToFloat(a) * scale);
}

__device__ __forceinline__ uint32_t PackHalf2(__half lo, __half hi) {
  return static_cast<uint32_t>(__half_as_ushort(lo)) |
         (static_cast<uint32_t>(__half_as_ushort(hi)) << 16);
}

__device__ __forceinline__ uint32_t PackHalf2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

// mma.sync.m16n8k16 is Ampere and later, so ptxas rejects it for a pre-Ampere target. The only
// caller is the chunked engine, and SelectPlan requires sm_major >= 8 before choosing it, so the
// pre-Ampere body below exists purely to let those targets compile and is never executed.
template <typename T>
__device__ __forceinline__ void MmaM16N8K16(float (&d)[4], const uint32_t (&a)[4],
                                            const uint32_t (&b)[2]);

template <>
__device__ __forceinline__ void MmaM16N8K16<__half>(float (&d)[4], const uint32_t (&a)[4],
                                                    const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)d;
  (void)a;
  (void)b;
#endif
}

template <>
__device__ __forceinline__ void MmaM16N8K16<__nv_bfloat16>(float (&d)[4], const uint32_t (&a)[4],
                                                           const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)d;
  (void)a;
  (void)b;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t GdnSmemAddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
#endif

// A-fragment for m16n8k16: lane l holds rows (l>>2, l>>2 + 8) and k-pairs at (l&3)*2.
template <bool Transposed, typename T>
__device__ __forceinline__ void LoadFragA(uint32_t (&a)[4], const T* A, int lda, int m0,
                                          int k0, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (Transposed) {
    const T* ptr = A + (k0 + (lane >> 4) * 8 + (lane & 7)) * lda + m0 + ((lane >> 3) & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(GdnSmemAddr(ptr)));
  } else {
    const T* ptr = A + (m0 + (lane & 15)) * lda + k0 + (lane >> 4) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(GdnSmemAddr(ptr)));
  }
#else
  const int gid = lane >> 2, tig = lane & 3;
  const int r0 = m0 + gid, r1 = m0 + gid + 8;
  const int c0 = k0 + tig * 2, c1 = k0 + tig * 2 + 8;
  if (Transposed) {
    a[0] = PackHalf2(A[c0 * lda + r0], A[(c0 + 1) * lda + r0]);
    a[1] = PackHalf2(A[c0 * lda + r1], A[(c0 + 1) * lda + r1]);
    a[2] = PackHalf2(A[c1 * lda + r0], A[(c1 + 1) * lda + r0]);
    a[3] = PackHalf2(A[c1 * lda + r1], A[(c1 + 1) * lda + r1]);
  } else {
    a[0] = *reinterpret_cast<const uint32_t*>(A + r0 * lda + c0);
    a[1] = *reinterpret_cast<const uint32_t*>(A + r1 * lda + c0);
    a[2] = *reinterpret_cast<const uint32_t*>(A + r0 * lda + c1);
    a[3] = *reinterpret_cast<const uint32_t*>(A + r1 * lda + c1);
  }
#endif
}

// B-fragment for m16n8k16 (col layout): lane l holds column (l>>2) and k-pairs at (l&3)*2.
template <bool Transposed, typename T>
__device__ __forceinline__ void LoadFragB(uint32_t (&b)[2], const T* B, int ldb, int k0,
                                          int n0, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (Transposed) {
    const T* ptr = B + (n0 + (lane & 7)) * ldb + k0 + ((lane >> 3) & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(GdnSmemAddr(ptr)));
  } else {
    const T* ptr = B + (k0 + (lane & 15)) * ldb + n0;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(GdnSmemAddr(ptr)));
  }
#else
  const int gid = lane >> 2, tig = lane & 3;
  const int col = n0 + gid;
  const int r0 = k0 + tig * 2, r1 = k0 + tig * 2 + 8;
  if (Transposed) {
    b[0] = *reinterpret_cast<const uint32_t*>(B + col * ldb + r0);
    b[1] = *reinterpret_cast<const uint32_t*>(B + col * ldb + r1);
  } else {
    b[0] = PackHalf2(B[r0 * ldb + col], B[(r0 + 1) * ldb + col]);
    b[1] = PackHalf2(B[r1 * ldb + col], B[(r1 + 1) * ldb + col]);
  }
#endif
}

__device__ __forceinline__ float LoadC(const float* p) { return *p; }
__device__ __forceinline__ float LoadC(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float LoadC(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void StoreC(float* p, float v) { *p = v; }
__device__ __forceinline__ void StoreC(__half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void StoreC(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void StoreC2(float* p, float v0, float v1) {
  *reinterpret_cast<float2*>(p) = make_float2(v0, v1);
}
__device__ __forceinline__ void StoreC2(__half* p, float v0, float v1) {
  *reinterpret_cast<uint32_t*>(p) = PackHalf2(__float2half(v0), __float2half(v1));
}
__device__ __forceinline__ void StoreC2(__nv_bfloat16* p, float v0, float v1) {
  *reinterpret_cast<uint32_t*>(p) = PackHalf2(__float2bfloat16_rn(v0), __float2bfloat16_rn(v1));
}

// C[M][N] (ldc) = A[M][K] @ B[K][N] (+ c_scale * C if Accumulate).
//
// Each warp owns one m-tile (16 rows) and a strided subset of the n-tiles, so the A
// fragment is loaded once per k-step and reused across every n-tile the warp owns. C may be
// float or T; a 16-bit C with Accumulate lets the recurrent state be updated in place,
// which is one rounding either way because the mma accumulator is float regardless.
template <int M, int N, int K, bool TA, bool TB, bool Accumulate, typename CT = float,
          int kWarps = kChunkedWarps, typename T = __half, bool SyncBeforeStore = false,
          bool IdentityMinus = false>
__device__ __forceinline__ void SmemGemm(CT* C, int ldc, const T* A, int lda,
                                         const T* B, int ldb, int warp_id, int lane,
                                         float c_scale = 1.0f) {
  constexpr int kMTiles = M / 16;
  constexpr int kNTiles = N / 8;
  constexpr int kWarpsPerM = kWarps > kMTiles ? kWarps / kMTiles : 1;
  constexpr int kMGroups = kWarps / kWarpsPerM;
  constexpr int kNPerWarp = (kNTiles + kWarpsPerM - 1) / kWarpsPerM;
  // The barrier sits inside the m-tile loop, so every warp must run the same number of iterations.
  static_assert(!SyncBeforeStore || (kWarps % kWarpsPerM == 0 && kMTiles % kMGroups == 0),
                "SyncBeforeStore requires all warps to execute the same number of m-tile iterations");

  const int m_group = warp_id / kWarpsPerM;
  const int n_group = warp_id % kWarpsPerM;
  const int gid = lane >> 2, tig = lane & 3;

#pragma unroll 1
  for (int mt = m_group; mt < kMTiles; mt += kMGroups) {
    const int m0 = mt * 16;
    const int r0 = m0 + gid, r1 = m0 + gid + 8;
    float acc[kNPerWarp][4];

#pragma unroll
    for (int i = 0; i < kNPerWarp; ++i) {
      const int nt = n_group + i * kWarpsPerM;
      if (nt < kNTiles) {
        const int c0 = nt * 8 + tig * 2;
        acc[i][0] = Accumulate ? c_scale * LoadC(C + r0 * ldc + c0) : 0.0f;
        acc[i][1] = Accumulate ? c_scale * LoadC(C + r0 * ldc + c0 + 1) : 0.0f;
        acc[i][2] = Accumulate ? c_scale * LoadC(C + r1 * ldc + c0) : 0.0f;
        acc[i][3] = Accumulate ? c_scale * LoadC(C + r1 * ldc + c0 + 1) : 0.0f;
      }
    }

    for (int k0 = 0; k0 < K; k0 += 16) {
      uint32_t a[4];
      LoadFragA<TA>(a, A, lda, m0, k0, lane);
#pragma unroll
      for (int i = 0; i < kNPerWarp; ++i) {
        const int nt = n_group + i * kWarpsPerM;
        if (nt < kNTiles) {
          uint32_t b[2];
          LoadFragB<TB>(b, B, ldb, k0, nt * 8, lane);
          MmaM16N8K16<T>(acc[i], a, b);
        }
      }
    }

    if constexpr (SyncBeforeStore) {
      __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < kNPerWarp; ++i) {
      const int nt = n_group + i * kWarpsPerM;
      if (nt < kNTiles) {
        const int c0 = nt * 8 + tig * 2;
        if constexpr (IdentityMinus) {
          const float v00 = (r0 == c0 ? 1.0f : 0.0f) - acc[i][0];
          const float v01 = (r0 == (c0 + 1) ? 1.0f : 0.0f) - acc[i][1];
          const float v10 = (r1 == c0 ? 1.0f : 0.0f) - acc[i][2];
          const float v11 = (r1 == (c0 + 1) ? 1.0f : 0.0f) - acc[i][3];
          StoreC2(C + r0 * ldc + c0, v00, v01);
          StoreC2(C + r1 * ldc + c0, v10, v11);
        } else {
          StoreC2(C + r0 * ldc + c0, acc[i][0], acc[i][1]);
          StoreC2(C + r1 * ldc + c0, acc[i][2], acc[i][3]);
        }
      }
    }
  }
}

// C[M][N] (ldc) = op(A)[M][K] @ S[K][N] (+ C if Accumulate), where A is in T (fp16/bf16) and
// S[K][lds_f] is an FP32 matrix (recurrent state or intermediate chunk update), staged through
// s_h[K][lds_h].
// For bf16, any nonzero finite float with unbiased exponent in [-110, 126]
// (0x08800000 <= abits < 0x7f000000) is reconstructed to all 24 IEEE-754 significand bits by
// three unscaled bf16 slices (hi + mid + lo) without overflow or underflow while keeping the
// tensor-core m16n8k16 path. Columns containing tiny (< 2^-110), near-FLT_MAX (>= 2^127), or
// non-finite values set their bit in `extreme_col_mask`, stage zero into `s_h` so MMA never sees
// Inf, and evaluate their exact FP32 dot product in the epilogue.
// For fp16, a staged element with |x| > 65504 (or non-finite) would saturate to Inf, so the block
// votes on it with the barrier that already follows staging and, if any thread saw one, replaces the
// whole product with the exact FP32 dot product in the epilogue.
template <int M, int N, int K, bool Accumulate, int kWarps = kChunkedWarps, typename T = __half,
          bool TA = false>
__device__ __forceinline__ void SmemGemmFp32State(float* C, int ldc, const T* A, int lda,
                                                  const float* S, int lds_f, T* s_h, int lds_h,
                                                  int warp_id, int lane, int tid) {
  constexpr int kMTiles = M / 16;
  constexpr int kNTiles = N / 8;
  static_assert(kMTiles <= kWarps, "each warp must hold its full M tile in registers");
  constexpr int kWarpsPerM = kWarps / kMTiles;
  constexpr int kNPerWarp = (kNTiles + kWarpsPerM - 1) / kWarpsPerM;
  constexpr bool kIsBf16 = std::is_same_v<T, __nv_bfloat16>;
  constexpr int kSlices = kIsBf16 ? 3 : 1;
  constexpr int kMaskWords = (N + 31) / 32;

  const int m_group = warp_id / kWarpsPerM;
  const int n_group = warp_id % kWarpsPerM;
  const int gid = lane >> 2, tig = lane & 3;
  const int m0 = m_group * 16;
  const int r0 = m0 + gid, r1 = m0 + gid + 8;

  __shared__ uint32_t extreme_col_mask[kIsBf16 ? kMaskWords : 1];
  if constexpr (kIsBf16) {
    if (tid < kMaskWords) extreme_col_mask[tid] = 0u;
    __syncthreads();
  }

  float acc[kNPerWarp][4];
#pragma unroll
  for (int i = 0; i < kNPerWarp; ++i) {
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
  }

  bool fp16_overflow = false;
  bool any_fp16_overflow = false;

  auto slice_elem = [&](float sf, int c, int slice) -> T {
    if constexpr (kIsBf16) {
      const int abits = __float_as_int(fabsf(sf));
      const bool extreme = (abits != 0) && (abits < 0x08800000 || abits >= 0x7f000000);
      if (slice == 0 && extreme) {
        atomicOr(&extreme_col_mask[c >> 5], 1u << (c & 31));
      }
      if (extreme) {
        return __float2bfloat16_rn(0.0f);
      }
      const __nv_bfloat16 hi_bf = __float2bfloat16_rn(sf);
      if (slice == 0) {
        return hi_bf;
      }
      const float hi = __bfloat162float(hi_bf);
      const float rem1 = sf - hi;
      const __nv_bfloat16 mid_bf = __float2bfloat16_rn(rem1);
      if (slice == 1) {
        return mid_bf;
      }
      const float mid = __bfloat162float(mid_bf);
      const float rem2 = rem1 - mid;
      return __float2bfloat16_rn(rem2);
    } else {
      (void)c;
      (void)slice;
      fp16_overflow = fp16_overflow || __float_as_int(fabsf(sf)) > 0x477fe000;
      return FloatToElem<T>(sf);
    }
  };

  constexpr int kKSteps = K / 16;
  uint32_t a_reg[kKSteps][4];
  if (m_group < kMTiles) {
#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
      LoadFragA<TA>(a_reg[ks], A, lda, m0, ks * 16, lane);
    }
  }

  constexpr int kThreads = kWarps * 32;
#pragma unroll
  for (int slice = 0; slice < kSlices; ++slice) {
    if constexpr ((N % 2) == 0) {
      for (int pair_idx = tid; pair_idx < (K * N) / 2; pair_idx += kThreads) {
        const int r = pair_idx / (N / 2);
        const int c = (pair_idx % (N / 2)) * 2;
        const float2 sf2 = *reinterpret_cast<const float2*>(S + r * lds_f + c);
        const T v0 = slice_elem(sf2.x, c, slice);
        const T v1 = slice_elem(sf2.y, c + 1, slice);
        *reinterpret_cast<uint32_t*>(s_h + r * lds_h + c) = PackHalf2(v0, v1);
      }
    } else {
      for (int idx = tid; idx < K * N; idx += kThreads) {
        const int r = idx / N, c = idx % N;
        s_h[r * lds_h + c] = slice_elem(S[r * lds_f + c], c, slice);
      }
    }
    if constexpr (kIsBf16) {
      __syncthreads();
    } else {
      any_fp16_overflow = __syncthreads_or(fp16_overflow ? 1 : 0) != 0;
    }

    if (m_group < kMTiles) {
#pragma unroll
      for (int ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
        for (int i = 0; i < kNPerWarp; ++i) {
          const int nt = n_group + i * kWarpsPerM;
          if (nt < kNTiles) {
            uint32_t b[2];
            LoadFragB<false>(b, s_h, lds_h, ks * 16, nt * 8, lane);
            MmaM16N8K16<T>(acc[i], a_reg[ks], b);
          }
        }
      }
    }
    if constexpr (kSlices > 1) {
      if (slice + 1 < kSlices) {
        __syncthreads();
      }
    }
  }

  auto is_extreme_col = [&](int c) -> bool {
    if constexpr (kIsBf16) {
      return ((extreme_col_mask[c >> 5] >> (c & 31)) & 1u) != 0u;
    } else {
      (void)c;
      return any_fp16_overflow;
    }
  };

  bool any_extreme = any_fp16_overflow;
  if constexpr (kIsBf16) {
#pragma unroll
    for (int w = 0; w < kMaskWords; ++w) {
      any_extreme = any_extreme || (extreme_col_mask[w] != 0u);
    }
  }

  if (m_group < kMTiles) {
    if (!any_extreme) {
#pragma unroll
      for (int i = 0; i < kNPerWarp; ++i) {
        const int nt = n_group + i * kWarpsPerM;
        if (nt < kNTiles) {
          const int c0 = nt * 8 + tig * 2;
          if constexpr (Accumulate) {
            const float2 prev0 = *reinterpret_cast<const float2*>(C + r0 * ldc + c0);
            const float2 prev1 = *reinterpret_cast<const float2*>(C + r1 * ldc + c0);
            StoreC2(C + r0 * ldc + c0, prev0.x + acc[i][0], prev0.y + acc[i][1]);
            StoreC2(C + r1 * ldc + c0, prev1.x + acc[i][2], prev1.y + acc[i][3]);
          } else {
            StoreC2(C + r0 * ldc + c0, acc[i][0], acc[i][1]);
            StoreC2(C + r1 * ldc + c0, acc[i][2], acc[i][3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kNPerWarp; ++i) {
        const int nt = n_group + i * kWarpsPerM;
        if (nt < kNTiles) {
          const int c0 = nt * 8 + tig * 2;
          if (!is_extreme_col(c0)) {
            StoreC(C + r0 * ldc + c0, (Accumulate ? LoadC(C + r0 * ldc + c0) : 0.0f) + acc[i][0]);
            StoreC(C + r1 * ldc + c0, (Accumulate ? LoadC(C + r1 * ldc + c0) : 0.0f) + acc[i][2]);
          }
          if (!is_extreme_col(c0 + 1)) {
            StoreC(C + r0 * ldc + c0 + 1,
                   (Accumulate ? LoadC(C + r0 * ldc + c0 + 1) : 0.0f) + acc[i][1]);
            StoreC(C + r1 * ldc + c0 + 1,
                   (Accumulate ? LoadC(C + r1 * ldc + c0 + 1) : 0.0f) + acc[i][3]);
          }
        }
      }
    }
  }

  if (any_extreme) {
    for (int idx = tid; idx < M * N; idx += kThreads) {
      const int m = idx / N, c = idx % N;
      if (is_extreme_col(c)) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
          const float a_val = ElemToFloat(TA ? A[k * lda + m] : A[m * lda + k]);
          sum += a_val * S[k * lds_f + c];
        }
        StoreC(C + m * ldc + c, (Accumulate ? LoadC(C + m * ldc + c) : 0.0f) + sum);
      }
    }
  }
}

// Fused 3-slice BF16 GEMM over S0[K][N] for both ks0 = A0[M][K] @ S0 and o_s0 = A1[M][K] @ S0,
// folding R = beta * (v - exp(gc) * ks0) into r_out (which may alias v_h after v_h is read).
template <int M, int N, int K, int kWarps = kChunkedWarps>
__device__ __forceinline__ void SmemGemmFp32StateDualS0Bf16(
    float* r_out, int ldr, float* o_s0, int ldo,
    const __nv_bfloat16* A0, int lda0, const __nv_bfloat16* A1, int lda1,
    const float* S, int lds_f, __nv_bfloat16* s_h, int lds_h,
    const __nv_bfloat16* v_h, int ldv, const float* gc, const float* beta,
    bool needs_retrieval, int warp_id, int lane, int tid) {
  constexpr int kMTiles = M / 16;
  constexpr int kNTiles = N / 8;
  constexpr int kWarpsPerM = kWarps / kMTiles;
  constexpr int kNPerWarp = (kNTiles + kWarpsPerM - 1) / kWarpsPerM;
  constexpr int kThreads = kWarps * 32;

  const int m_group = warp_id / kWarpsPerM;
  const int n_group = warp_id % kWarpsPerM;
  const int gid = lane >> 2, tig = lane & 3;
  const int m0 = m_group * 16;
  const int r0 = m0 + gid, r1 = m0 + gid + 8;

  float acc0[kNPerWarp][4];
  float acc1[kNPerWarp][4];
#pragma unroll
  for (int i = 0; i < kNPerWarp; ++i) {
    acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.0f;
    acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.0f;
  }

  bool local_extreme = false;
  bool any_extreme = false;
  auto slice_bf16 = [&](float sf, int slice) -> __nv_bfloat16 {
    const int abits = __float_as_int(fabsf(sf));
    const bool extreme = (abits != 0) && (abits < 0x08800000 || abits >= 0x7f000000);
    if (slice == 0 && extreme) local_extreme = true;
    if (extreme) return __float2bfloat16_rn(0.0f);
    const __nv_bfloat16 hi_bf = __float2bfloat16_rn(sf);
    if (slice == 0) return hi_bf;
    const float rem1 = sf - __bfloat162float(hi_bf);
    const __nv_bfloat16 mid_bf = __float2bfloat16_rn(rem1);
    if (slice == 1) return mid_bf;
    return __float2bfloat16_rn(rem1 - __bfloat162float(mid_bf));
  };

#pragma unroll
  for (int slice = 0; slice < 3; ++slice) {
    for (int pair_idx = tid; pair_idx < (K * N) / 2; pair_idx += kThreads) {
      const int r = pair_idx / (N / 2);
      const int c = (pair_idx % (N / 2)) * 2;
      const float2 sf2 = *reinterpret_cast<const float2*>(S + r * lds_f + c);
      *reinterpret_cast<uint32_t*>(s_h + r * lds_h + c) =
          PackHalf2(slice_bf16(sf2.x, slice), slice_bf16(sf2.y, slice));
    }
    if (slice == 0) {
      any_extreme = (__syncthreads_or(local_extreme ? 1 : 0) != 0);
      if (any_extreme) break;
    } else {
      __syncthreads();
    }

    if (m_group < kMTiles) {
      for (int k0 = 0; k0 < K; k0 += 16) {
        uint32_t a0[4], a1[4];
        LoadFragA<false>(a0, A0, lda0, m0, k0, lane);
        LoadFragA<false>(a1, A1, lda1, m0, k0, lane);
#pragma unroll
        for (int i = 0; i < kNPerWarp; ++i) {
          const int nt = n_group + i * kWarpsPerM;
          if (nt < kNTiles) {
            uint32_t b[2];
            LoadFragB<false>(b, s_h, lds_h, k0, nt * 8, lane);
            MmaM16N8K16<__nv_bfloat16>(acc0[i], a0, b);
            MmaM16N8K16<__nv_bfloat16>(acc1[i], a1, b);
          }
        }
      }
    }
    if (slice + 1 < 3) {
      __syncthreads();
    }
  }

  if (any_extreme) {
    __syncthreads();
    SmemGemmFp32State<M, N, K, false, kWarps, __nv_bfloat16>(
        o_s0, ldo, A0, lda0, S, lds_f, s_h, lds_h, warp_id, lane, tid);
    __syncthreads();
    for (int pair_idx = tid; pair_idx < (M * N) / 2; pair_idx += kThreads) {
      const int t = pair_idx / (N / 2);
      const int c = (pair_idx % (N / 2)) * 2;
      const uint32_t vv2 = *reinterpret_cast<const uint32_t*>(v_h + t * ldv + c);
      const auto* vv_e = reinterpret_cast<const __nv_bfloat16*>(&vv2);
      const float vv0 = __bfloat162float(vv_e[0]);
      const float vv1 = __bfloat162float(vv_e[1]);
      const float2 ks2 = *reinterpret_cast<const float2*>(o_s0 + t * ldo + c);
      const float exp_gc = needs_retrieval ? __expf(gc[t]) : 0.0f;
      const float bt = beta[t];
      *reinterpret_cast<float2*>(o_s0 + t * ldo + c) =
          make_float2(bt * (needs_retrieval ? vv0 - exp_gc * ks2.x : vv0),
                      bt * (needs_retrieval ? vv1 - exp_gc * ks2.y : vv1));
    }
    __syncthreads();
    for (int pair_idx = tid; pair_idx < (M * N) / 2; pair_idx += kThreads) {
      const int t = pair_idx / (N / 2);
      const int c = (pair_idx % (N / 2)) * 2;
      *reinterpret_cast<float2*>(r_out + t * ldr + c) = *reinterpret_cast<const float2*>(o_s0 + t * ldo + c);
    }
    __syncthreads();
    SmemGemmFp32State<M, N, K, false, kWarps, __nv_bfloat16>(
        o_s0, ldo, A1, lda1, S, lds_f, s_h, lds_h, warp_id, lane, tid);
    return;
  }

  float2 r_val0[kNPerWarp];
  float2 r_val1[kNPerWarp];
  if (m_group < kMTiles) {
    const float exp0 = needs_retrieval ? __expf(gc[r0]) : 0.0f;
    const float exp1 = needs_retrieval ? __expf(gc[r1]) : 0.0f;
    const float b0 = beta[r0];
    const float b1 = beta[r1];
#pragma unroll
    for (int i = 0; i < kNPerWarp; ++i) {
      const int nt = n_group + i * kWarpsPerM;
      if (nt < kNTiles) {
        const int c0 = nt * 8 + tig * 2;
        const uint32_t v2_0 = *reinterpret_cast<const uint32_t*>(v_h + r0 * ldv + c0);
        const uint32_t v2_1 = *reinterpret_cast<const uint32_t*>(v_h + r1 * ldv + c0);
        const auto* ve0 = reinterpret_cast<const __nv_bfloat16*>(&v2_0);
        const auto* ve1 = reinterpret_cast<const __nv_bfloat16*>(&v2_1);
        const float vv00 = __bfloat162float(ve0[0]);
        const float vv01 = __bfloat162float(ve0[1]);
        const float vv10 = __bfloat162float(ve1[0]);
        const float vv11 = __bfloat162float(ve1[1]);
        r_val0[i] = make_float2(b0 * (needs_retrieval ? vv00 - exp0 * acc0[i][0] : vv00),
                                b0 * (needs_retrieval ? vv01 - exp0 * acc0[i][1] : vv01));
        r_val1[i] = make_float2(b1 * (needs_retrieval ? vv10 - exp1 * acc0[i][2] : vv10),
                                b1 * (needs_retrieval ? vv11 - exp1 * acc0[i][3] : vv11));
      }
    }
  }
  __syncthreads();
  if (m_group < kMTiles) {
#pragma unroll
    for (int i = 0; i < kNPerWarp; ++i) {
      const int nt = n_group + i * kWarpsPerM;
      if (nt < kNTiles) {
        const int c0 = nt * 8 + tig * 2;
        StoreC2(r_out + r0 * ldr + c0, r_val0[i].x, r_val0[i].y);
        StoreC2(r_out + r1 * ldr + c0, r_val1[i].x, r_val1[i].y);
        StoreC2(o_s0 + r0 * ldo + c0, acc1[i][0], acc1[i][1]);
        StoreC2(o_s0 + r1 * ldo + c0, acc1[i][2], acc1[i][3]);
      }
    }
  }
}

// Fused 3-slice BF16 GEMM over U[BT][N] for both C0[BT][N] += P[BT][BT] @ U and C1[DK][N] += Kd^T[DK][BT] @ U.
template <int BT, int DK, int N, int kWarps = kChunkedWarps>
__device__ __forceinline__ void SmemGemmFp32StateDualUBf16(
    float* C0, int ldc0, float* C1, int ldc1,
    const __nv_bfloat16* P, int ldp, const __nv_bfloat16* Kd, int ldk,
    const float* U, int ldu_f, __nv_bfloat16* u_h, int ldu_h,
    int warp_id, int lane, int tid) {
  constexpr int kMTiles0 = BT / 16;
  constexpr int kMTiles1 = DK / 16;
  constexpr int kNTiles = N / 8;
  constexpr int kWarpsPerM0 = kWarps / kMTiles0;
  constexpr int kWarpsPerM1 = kWarps / kMTiles1;
  constexpr int kNPerWarp0 = (kNTiles + kWarpsPerM0 - 1) / kWarpsPerM0;
  constexpr int kNPerWarp1 = (kNTiles + kWarpsPerM1 - 1) / kWarpsPerM1;
  constexpr int kKSteps = BT / 16;
  constexpr int kThreads = kWarps * 32;

  const int mg0 = warp_id / kWarpsPerM0, ng0 = warp_id % kWarpsPerM0;
  const int mg1 = warp_id / kWarpsPerM1, ng1 = warp_id % kWarpsPerM1;
  const int gid = lane >> 2, tig = lane & 3;
  const int m0_0 = mg0 * 16, r0_0 = m0_0 + gid, r1_0 = m0_0 + gid + 8;
  const int m0_1 = mg1 * 16, r0_1 = m0_1 + gid, r1_1 = m0_1 + gid + 8;

  uint32_t a0_reg[kKSteps][4];
  uint32_t a1_reg[kKSteps][4];
  if (mg0 < kMTiles0) {
#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) LoadFragA<false>(a0_reg[ks], P, ldp, m0_0, ks * 16, lane);
  }
  if (mg1 < kMTiles1) {
#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) LoadFragA<true>(a1_reg[ks], Kd, ldk, m0_1, ks * 16, lane);
  }

  float acc0[kNPerWarp0][4];
  float acc1[kNPerWarp1][4];
#pragma unroll
  for (int i = 0; i < kNPerWarp0; ++i) acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.0f;
#pragma unroll
  for (int i = 0; i < kNPerWarp1; ++i) acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.0f;

  bool local_extreme = false;
  bool any_extreme = false;
  auto slice_bf16 = [&](float sf, int slice) -> __nv_bfloat16 {
    const int abits = __float_as_int(fabsf(sf));
    const bool extreme = (abits != 0) && (abits < 0x08800000 || abits >= 0x7f000000);
    if (slice == 0 && extreme) local_extreme = true;
    if (extreme) return __float2bfloat16_rn(0.0f);
    const __nv_bfloat16 hi_bf = __float2bfloat16_rn(sf);
    if (slice == 0) return hi_bf;
    const float rem1 = sf - __bfloat162float(hi_bf);
    const __nv_bfloat16 mid_bf = __float2bfloat16_rn(rem1);
    if (slice == 1) return mid_bf;
    return __float2bfloat16_rn(rem1 - __bfloat162float(mid_bf));
  };

#pragma unroll
  for (int slice = 0; slice < 3; ++slice) {
    for (int pair_idx = tid; pair_idx < (BT * N) / 2; pair_idx += kThreads) {
      const int r = pair_idx / (N / 2);
      const int c = (pair_idx % (N / 2)) * 2;
      const float2 sf2 = *reinterpret_cast<const float2*>(U + r * ldu_f + c);
      *reinterpret_cast<uint32_t*>(u_h + r * ldu_h + c) =
          PackHalf2(slice_bf16(sf2.x, slice), slice_bf16(sf2.y, slice));
    }
    if (slice == 0) {
      any_extreme = (__syncthreads_or(local_extreme ? 1 : 0) != 0);
      if (any_extreme) break;
    } else {
      __syncthreads();
    }

#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
      if (mg0 < kMTiles0) {
#pragma unroll
        for (int i = 0; i < kNPerWarp0; ++i) {
          const int nt = ng0 + i * kWarpsPerM0;
          if (nt < kNTiles) {
            uint32_t b[2];
            LoadFragB<false>(b, u_h, ldu_h, ks * 16, nt * 8, lane);
            MmaM16N8K16<__nv_bfloat16>(acc0[i], a0_reg[ks], b);
          }
        }
      }
      if (mg1 < kMTiles1) {
#pragma unroll
        for (int i = 0; i < kNPerWarp1; ++i) {
          const int nt = ng1 + i * kWarpsPerM1;
          if (nt < kNTiles) {
            uint32_t b[2];
            LoadFragB<false>(b, u_h, ldu_h, ks * 16, nt * 8, lane);
            MmaM16N8K16<__nv_bfloat16>(acc1[i], a1_reg[ks], b);
          }
        }
      }
    }
    if (slice + 1 < 3) {
      __syncthreads();
    }
  }

  if (any_extreme) {
    __syncthreads();
    SmemGemmFp32State<BT, N, BT, true, kWarps, __nv_bfloat16>(
        C0, ldc0, P, ldp, U, ldu_f, u_h, ldu_h, warp_id, lane, tid);
    __syncthreads();
    SmemGemmFp32State<DK, N, BT, true, kWarps, __nv_bfloat16, /*TA=*/true>(
        C1, ldc1, Kd, ldk, U, ldu_f, u_h, ldu_h, warp_id, lane, tid);
    return;
  }

  if (mg0 < kMTiles0) {
#pragma unroll
    for (int i = 0; i < kNPerWarp0; ++i) {
      const int nt = ng0 + i * kWarpsPerM0;
      if (nt < kNTiles) {
        const int c0 = nt * 8 + tig * 2;
        const float2 prev0 = *reinterpret_cast<const float2*>(C0 + r0_0 * ldc0 + c0);
        const float2 prev1 = *reinterpret_cast<const float2*>(C0 + r1_0 * ldc0 + c0);
        StoreC2(C0 + r0_0 * ldc0 + c0, prev0.x + acc0[i][0], prev0.y + acc0[i][1]);
        StoreC2(C0 + r1_0 * ldc0 + c0, prev1.x + acc0[i][2], prev1.y + acc0[i][3]);
      }
    }
  }
  if (mg1 < kMTiles1) {
#pragma unroll
    for (int i = 0; i < kNPerWarp1; ++i) {
      const int nt = ng1 + i * kWarpsPerM1;
      if (nt < kNTiles) {
        const int c0 = nt * 8 + tig * 2;
        const float2 prev0 = *reinterpret_cast<const float2*>(C1 + r0_1 * ldc1 + c0);
        const float2 prev1 = *reinterpret_cast<const float2*>(C1 + r1_1 * ldc1 + c0);
        StoreC2(C1 + r0_1 * ldc1 + c0, prev0.x + acc1[i][0], prev0.y + acc1[i][1]);
        StoreC2(C1 + r1_1 * ldc1 + c0, prev1.x + acc1[i][2], prev1.y + acc1[i][3]);
      }
    }
  }
}

// Returns true when any prefix entry is non-finite or loses more than 1e-5 of its step in FP32.
// Ends with __syncthreads_or, replacing the caller's barrier after the scan.
template <int BT>
__device__ __forceinline__ bool InclusiveScanBT(float* x, int tid) {
  static_assert(BT == 32 || BT == 64, "chunk length must be 32 or 64");
  bool inaccurate = false;
  if (tid < 32) {
    if constexpr (BT == 32) {
      const float step = x[tid];
      float a = step;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        float ta = __shfl_up_sync(0xffffffff, a, off);
        if (tid >= off) a += ta;
      }
      const float prev_raw = __shfl_up_sync(0xffffffff, a, 1);
      const float prev = tid > 0 ? prev_raw : 0.0f;
      inaccurate = !isfinite(a) || (tid > 0 && fabsf((a - prev) - step) > 1e-5f);
      x[tid] = a;
    } else {
      const float step_a = x[tid];
      const float step_b = x[tid + 32];
      float a = step_a, b = step_b;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        float ta = __shfl_up_sync(0xffffffff, a, off);
        float tb = __shfl_up_sync(0xffffffff, b, off);
        if (tid >= off) {
          a += ta;
          b += tb;
        }
      }
      const float total = __shfl_sync(0xffffffff, a, 31);
      b += total;
      const float prev_a_raw = __shfl_up_sync(0xffffffff, a, 1);
      const float prev_b_raw = __shfl_up_sync(0xffffffff, b, 1);
      const float prev_a = tid > 0 ? prev_a_raw : 0.0f;
      const float prev_b = tid > 0 ? prev_b_raw : total;
      inaccurate = !isfinite(a) || !isfinite(b) ||
                   (tid > 0 && fabsf((a - prev_a) - step_a) > 1e-5f) ||
                   fabsf((b - prev_b) - step_b) > 1e-5f;
      x[tid] = a;
      x[tid + 32] = b;
    }
  }
  return __syncthreads_or(inaccurate ? 1 : 0) != 0;
}

template <typename T>
__device__ __forceinline__ float LoadChunkRelativeDecay(
    const VariantPack<T>& pack, const KernelParams& p, int64_t tok_base, int chunk0,
    int len, int hv, bool needs_decay, int from_t, int to_t) {
  if (from_t >= to_t || !needs_decay) return 1.0f;
  float sum = 0.0f;
  const int limit = to_t < len ? to_t : len - 1;
  for (int u = from_t + 1; u <= limit; ++u) {
    const int64_t gi = (tok_base + chunk0 + u) * p.num_heads_v + hv;
    sum += EffectiveDecay(LoadGate<T>(pack.decay, gi, pack.gates_in_input_type),
                          pack.a_log, pack.dt_bias, hv, p.gate_activation, p.gate_lower_bound);
  }
  return __expf(sum);
}

// ti = (I + m)^-1 for the strictly lower BT x BT matrix in `m`. Exact.
//
// (I+M)^-1 has a closed form: with Dinv the block diagonal of the four 16x16 inverses and
// N = Dinv M (its own 16x16 diagonal blocks are exactly zero), N is strictly block lower
// over BT/16 levels, so N^(BT/16) = 0 and (I+M)^-1 = (I - N + N^2 - ...) Dinv exactly.
// Full BT^3 GEMMs replace the serial tiny ones. `db`, `nb` and `tf` are scratch.
template <int BT, typename T>
__device__ __forceinline__ void BuildTriInverse(const T* m, int ldm, T* db, T* nb,
                                                T* ti, int ldh, float* tf, int ldf,
                                                int warp_id, int lane, int tid) {
  for (int pair_idx = tid; pair_idx < (BT * BT) / 2; pair_idx += kChunkedThreads) {
    const int r = pair_idx / (BT / 2);
    const int c = (pair_idx % (BT / 2)) * 2;
    if ((r >> 4) != (c >> 4)) {
      *reinterpret_cast<uint32_t*>(db + r * ldh + c) = 0u;
    }
  }

  // Column `lane` of the inverse of diagonal block `warp_id`, by forward substitution.
  // Stage the FP32 column in `tf` (unused prior to the SmemGemm below) so `col` never spills
  // to local memory (`STACK:0`) and uses bank-conflict-free shared memory accesses across `lane`.
  if (warp_id < BT / 16 && lane < 16) {
    const int base = warp_id * 16;
    for (int i = 0; i < lane; ++i) {
      db[(base + i) * ldh + base + lane] = FloatToElem<T>(0.0f);
    }
    float* col_smem = tf + base * ldf + base + lane;
    col_smem[lane * ldf] = 1.0f;
    db[(base + lane) * ldh + base + lane] = FloatToElem<T>(1.0f);
    for (int i = lane + 1; i < 16; ++i) {
      float acc = 0.0f;
      for (int j = lane; j < i; ++j) {
        acc += ElemToFloat(m[(base + i) * ldm + base + j]) * col_smem[j * ldf];
      }
      const float val = -acc;
      col_smem[i * ldf] = val;
      db[(base + i) * ldh + base + lane] = FloatToElem<T>(val);
    }
  }
  __syncthreads();

  SmemGemm<BT, BT, BT, false, false, false>(tf, ldf, db, ldh, m, ldm, warp_id, lane);
  __syncthreads();
  for (int idx = tid; idx < BT * BT; idx += kChunkedThreads) {
    const int r = idx / BT, c = idx % BT;
    const bool same_block = (r >> 4) == (c >> 4);
    const float n = same_block ? 0.0f : tf[r * ldf + c];
    nb[r * ldh + c] = FloatToElem<T>(n);
    ti[r * ldh + c] = FloatToElem<T>((r == c ? 1.0f : 0.0f) - n);  // Z1 = I - N
  }
  __syncthreads();

  // Horner needs BT/16 - 2 steps after Z1 = I - N.
#pragma unroll
  for (int it = 0; it < BT / 16 - 2; ++it) {
    SmemGemm<BT, BT, BT, false, false, false, T, kChunkedWarps, T,
             /*SyncBeforeStore=*/true, /*IdentityMinus=*/true>(
        ti, ldh, nb, ldh, ti, ldh, warp_id, lane);
    __syncthreads();
  }

  SmemGemm<BT, BT, BT, false, false, false, T, kChunkedWarps, T,
           /*SyncBeforeStore=*/true, /*IdentityMinus=*/false>(
      ti, ldh, ti, ldh, db, ldh, warp_id, lane);
  __syncthreads();
}

struct DynamicSmemConfig {
  std::mutex mutex;
  std::unordered_set<int> configured_devices;
};

// Raise the opt-in shared-memory maximum once per (device, kernel) to the device limit.
template <typename KernelT>
Status SetMaxDynamicSmem(KernelT kernel, size_t device_max, DynamicSmemConfig& config) {
  int device_id = 0;
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetDevice(&device_id)));

  std::lock_guard<std::mutex> lock(config.mutex);
  if (config.configured_devices.count(device_id) != 0) {
    return Status::OK();
  }

  const cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(device_max));
  if (err != cudaSuccess) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "GatedDeltaNet: cudaFuncSetAttribute failed: ",
                           cudaGetErrorString(err));
  }
  config.configured_devices.insert(device_id);
  return Status::OK();
}

}  // namespace gated_delta_net
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
