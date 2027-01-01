// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// CK=16 register-resident-state split chunked engine for BF16 GatedDeltaNet prefill (DK=128, DV=128,
// Bf16Precision::kBf16, kGatedDelta, scalar per-head decay, Hq == Hk, Hv % Hk == 0).
//
// Compared to the BT=32 SMEM-state split engine:
//   * K1 (Prepare) runs once per (batch, key_head, 16-token chunk) and shares Q/K loads, L2 norm, and K*K^T / Q*K^T
//     Gram products across all G = Hv / Hk value heads, emitting only QkChunk (8 KB) + G * Control (2.3 KB each).
//     This reduces workspace traffic by ~3.4x so a 4096-token chunk fits in a single pass (< 52 MB) inside the existing
//     64 MB workspace cap (1 pass instead of 3).
//   * K2 (Scan) keeps each warp's [128 x 8] FP32 recurrent state entirely in MMA accumulator registers (32 regs/thread)
//     while a dedicated producer warp prefetches QkChunk, Control, and V stripes through a 4-stage cp.async + mbarrier
//     ring buffer, eliminating SMEM state staging and per-chunk __syncthreads() barriers.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "contrib_ops/cuda/bert/gated_delta_net_impl.h"
#include "contrib_ops/cuda/bert/gated_delta_net_mma.cuh"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace gated_delta_net {
namespace reg16 {

constexpr int kS = 128;
constexpr int kCK = 16;
constexpr int kPrepThreads = 256;
constexpr int kStages = 4;
constexpr float kLog2E = 1.44269504088896341f;

struct alignas(16) QkTile {
  __nv_bfloat16 q[kCK * kS];
  __nv_bfloat16 k[kCK * kS];
};

struct alignas(256) QkChunk {
  __nv_bfloat16 q[kCK * kS];
  __nv_bfloat16 k[kCK * kS];
};

// The scan multiplies the Q S and K S products, taken on a range-normalized BF16 copy of exp(G_0) * S, by the
// relative prefix exp(G_i - G_0) before restoring the normalization, so a large state that the chunk decays into range
// cannot overflow and a small decayed state does not round to zero in BF16.
struct alignas(256) Control {
  float solve[kCK * kCK];  // (I + L)^-1 diag(beta) in TF32 MMA A-fragment order; the zeros above the diagonal are exact
  float mqk[kCK * kCK];    // decayed inclusive lower Q K^T in TF32 MMA A-fragment order
  float prefix[kCK];       // exp(G_i - G_0), or NaN if row i of solve is not finite
  float suffix[kCK];       // exp(G_last - G_i)
  float head[4];           // [0] = exp(G_0), [1] = the sum of |solve| over all elements, never NaN; others zero
  uint32_t pad[28];
};

struct alignas(16) ControlTile {
  float solve[kCK * kCK];
  float mqk[kCK * kCK];
  float prefix[kCK];
  float suffix[kCK];
  float head[4];
};

static_assert(sizeof(QkChunk) == 8192, "QkChunk size");
static_assert(sizeof(Control) == 2304, "Control size");
static_assert(sizeof(ControlTile) == 2192, "ControlTile size");
static_assert(offsetof(Control, head) == offsetof(ControlTile, head), "ControlTile must be a prefix of Control");

// What the scan of one chunk reads, in shared memory.
template <int kDV>
struct alignas(16) ScanStage {
  QkTile qk;
  ControlTile control;
  __nv_bfloat16 value[kCK * kDV];
};

__host__ __device__ constexpr int VectorIndex(int row, int col) { return row * kS + (col ^ (row * 8)); }
__host__ __device__ constexpr int SquareIndex(int row, int col) {
  return row * kCK + (col ^ (((row >> 1) & 3) * 4));
}
// 16x16 matrix layout in TF32 MMA m16n8k8 A-fragment order.
__host__ __device__ constexpr int FragmentIndex(int row, int col) {
  return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
}

template <int kDV>
__device__ __forceinline__ int ValueIndex(int row, int col) {
  if constexpr (kDV >= 32) {
    return row * kDV + (col ^ ((row & 3) * 8));
  } else if constexpr (kDV == 16) {
    return row * kDV + (col ^ (((row >> 1) & 1) * 8));
  } else {
    return row * kDV + col;
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t SmemAddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ float FastEx2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// 2^n, which has to be a normal number.
__device__ __forceinline__ float Exp2(int n) { return __int_as_float((n + 127) << 23); }

// The smaller value, or NaN if one of them is NaN, where fminf returns the other one.
__device__ __forceinline__ float MinOrNan(float x, float y) {
  float r;
  asm("min.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y));
  return r;
}

__device__ __forceinline__ uint32_t PackBf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
  return out;
}

__device__ __forceinline__ void LdsmX2(uint32_t& r0, uint32_t& r1, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}

__device__ __forceinline__ void LdsmX4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}

__device__ __forceinline__ void LdsmX4Trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}

__device__ __forceinline__ void MmaBf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ToTf32(uint32_t fp32_bits) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(__uint_as_float(fp32_bits)));
  return r;
}

// Operands are raw FP32 bit patterns; round them to TF32 (cvt.rna) before the .tf32 MMA.
__device__ __forceinline__ void MmaTf32(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  a0 = ToTf32(a0);
  a1 = ToTf32(a1);
  a2 = ToTf32(a2);
  a3 = ToTf32(a3);
  b0 = ToTf32(b0);
  b1 = ToTf32(b1);
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void CpAsync16(void* dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(SmemAddr(dst)), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void MbarInit(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(SmemAddr(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void MbarWait(uint64_t* b, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred done;\n"
      "wait_%=:\n"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      "mbarrier.try_wait.parity.shared.b64 done, [%0], %1;\n"
#else
      "mbarrier.test_wait.parity.shared.b64 done, [%0], %1;\n"
#endif
      "@!done bra wait_%=;\n"
      "}" ::"r"(SmemAddr(b)),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void MbarArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(SmemAddr(b)) : "memory");
}

__device__ __forceinline__ void MbarArriveCpAsync(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(SmemAddr(b)) : "memory");
}

__device__ __forceinline__ uint32_t MovmatrixTrans(uint32_t pair) {
  uint32_t v;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
  return v;
}

__device__ __forceinline__ void TransposeFp32(float x, float y, float& lo, float& hi) {
  const uint32_t a = __float_as_uint(x);
  const uint32_t b = __float_as_uint(y);
  const uint32_t low = MovmatrixTrans(__byte_perm(a, b, 0x5410));
  const uint32_t high = MovmatrixTrans(__byte_perm(a, b, 0x7632));
  lo = __uint_as_float(__byte_perm(low, high, 0x5410));
  hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}

__device__ __forceinline__ void LoadBf16A(const __nv_bfloat16* p, int k, int lane, uint32_t (&a)[4]) {
  LdsmX4(a[0], a[1], a[2], a[3],
         SmemAddr(p + VectorIndex((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void LoadBf16ATrans(const __nv_bfloat16* p, int key, int lane, uint32_t (&a)[4]) {
  LdsmX4Trans(a[0], a[1], a[2], a[3],
              SmemAddr(p + VectorIndex((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}

__device__ __forceinline__ void MatrixX(float (&acc)[4], const float* m, const float (&x)[4], int lane) {
  float lo0, hi0, lo1, hi1;
  TransposeFp32(x[0], x[1], lo0, hi0);
  TransposeFp32(x[2], x[3], lo1, hi1);
  const uint4 a0 = *reinterpret_cast<const uint4*>(m + lane * 4);
  const uint4 a1 = *reinterpret_cast<const uint4*>(m + (32 + lane) * 4);
  MmaTf32(acc, a0.x, a0.y, a0.z, a0.w, __float_as_uint(lo0), __float_as_uint(hi0));
  MmaTf32(acc, a1.x, a1.y, a1.z, a1.w, __float_as_uint(lo1), __float_as_uint(hi1));
}

// The sums of |m| over the two rows of m that MatrixX(acc, m, x, lane) multiplies in this lane.
__device__ __forceinline__ void AbsRowSums(float (&sums)[2], const float* m, int lane) {
  const float4 a0 = *reinterpret_cast<const float4*>(m + lane * 4);
  const float4 a1 = *reinterpret_cast<const float4*>(m + (32 + lane) * 4);
  sums[0] = fabsf(a0.x) + fabsf(a0.z) + fabsf(a1.x) + fabsf(a1.z);
  sums[1] = fabsf(a0.y) + fabsf(a0.w) + fabsf(a1.y) + fabsf(a1.w);
#pragma unroll
  for (int o = 1; o < 4; o <<= 1) {
    sums[0] += __shfl_xor_sync(0xffffffffu, sums[0], o);
    sums[1] += __shfl_xor_sync(0xffffffffu, sums[1], o);
  }
}

// Sets the flags of all rows behind a flagged one in the same column. flag is in MMA accumulator layout, like d below.
__device__ __forceinline__ void FlagLaterRows(bool (&flag)[4], int lane) {
  const uint32_t column_lanes = 0x11111111u << (lane & 3);
  const uint32_t up_to_lane = 0xffffffffu >> (31 - lane);
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t rows0to7 = __ballot_sync(0xffffffffu, flag[c]) & column_lanes;
    const uint32_t rows8to15 = __ballot_sync(0xffffffffu, flag[c + 2]) & column_lanes;
    flag[c] = (rows0to7 & up_to_lane) != 0;
    flag[c + 2] = rows0to7 != 0 || (rows8to15 & up_to_lane) != 0;
  }
}

// One chunk of the scan for the warp that owns 8 value columns of the state st. ScanDeltas computes the unscaled outputs
// and the value deltas d of the transitions, and ScanUpdateState then advances the state. They are separate because the
// split scan is about 3% faster if it stores its outputs in between. out and d are in MMA accumulator layout: the rows
// (lane >> 2) and (lane >> 2) + 8 of the column pair at col, which is 8 * w + 2 * (lane & 3) for the w-th warp of the stage.
// With kSpecial = false, ScanDeltas returns false if the chunk needs FP64 or has a NaN or an infinity. The caller then
// starts it again with kSpecial = true. Such chunks are rare, and their code would take registers from the common path.
// Trace is void except in the kernel tests, where the warp calls Trace::Record(wide).
template <bool kSpecial, int kDV, typename Trace = void, typename State>
__device__ __forceinline__ bool ScanDeltas(const State& st, const ScanStage<kDV>& stage, int col, int lane,
                                           float (&out)[4], float (&d)[4]) {
  constexpr int kMT = kS / 16;  // 8 key tiles of 16
  const __nv_bfloat16* q_tile = stage.qk.q;
  const __nv_bfloat16* k_tile = stage.qk.k;
  const ControlTile& ctl = stage.control;
  const int g = lane >> 2;
  const int t = lane & 3;
  // The state products run on a BF16 copy of exp(G_0) * S (see Control). Pack it range-normalized, as
  // S'' = exp(G_0) * S * 2^-E with max |S''| <= 2^-8, so a decayed state does not round to zero in BF16 and
  // Q S'' / K S'' cannot overflow for BF16 Q and K. The FP32 results are scaled back by 2^E only after each row's
  // relative decay (prefix) is applied. Power-of-two scaling is exact, so normal-range results are unchanged.
  const float head_decay = ctl.head[0];
  float state_max = 0.0f;
#pragma unroll
  for (int m = 0; m < kMT; ++m) {
    state_max = fmaxf(state_max, fmaxf(fmaxf(fabsf(st[m][0]), fabsf(st[m][1])),
                                       fmaxf(fabsf(st[m][2]), fabsf(st[m][3]))));
  }
  state_max = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(state_max)));
  int state_exp = 0;
  int decay_exp = 0;
  (void)frexpf(state_max, &state_exp);
  const float decay_mantissa = frexpf(head_decay, &decay_exp);
  const int pack_shift = -state_exp - 8;
  const int pack_shift_a = pack_shift / 2;
  const float pack_a = Exp2(pack_shift_a);
  const float pack_b = decay_mantissa * Exp2(pack_shift - pack_shift_a);
  const int unpack_exp = decay_exp - pack_shift;
  const int unpack_a = unpack_exp / 3;
  const int unpack_b = (unpack_exp - unpack_a) / 2;
  const float unpack0 = Exp2(unpack_a);
  const float unpack1 = Exp2(unpack_b);
  const float unpack2 = Exp2(unpack_exp - unpack_a - unpack_b);
  const auto unpack = [&](float x) { return x * unpack0 * unpack1 * unpack2; };

  float hist[4] = {};
  float pred[4] = {};
  uint32_t smallest = UINT32_MAX;  // the bits of the smallest |st| that is not zero, minus one
#pragma unroll
  for (int m = 0; m < kMT; ++m) {
    uint32_t ka[4];
    uint32_t qa[4];
    LoadBf16A(k_tile, m * 16, lane, ka);
    LoadBf16A(q_tile, m * 16, lane, qa);
    float scaled[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float x = st[m][j];
      scaled[j] = x * pack_a * pack_b;
      smallest = min(smallest, __float_as_uint(fabsf(x)) - 1);
    }
    const uint32_t b0 = MovmatrixTrans(PackBf16x2(scaled[0], scaled[1]));
    const uint32_t b1 = MovmatrixTrans(PackBf16x2(scaled[2], scaled[3]));
    MmaBf16(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
    MmaBf16(hist, qa[0], qa[1], qa[2], qa[3], b0, b1);
  }
  const bool loses_range = smallest != UINT32_MAX && __uint_as_float(smallest + 1) * pack_a * pack_b < 0x1p-126f;

  const float2 v0p = __bfloat1622float2(
      *reinterpret_cast<const __nv_bfloat162*>(stage.value + ValueIndex<kDV>(g, col)));
  const float2 v1p = __bfloat1622float2(
      *reinterpret_cast<const __nv_bfloat162*>(stage.value + ValueIndex<kDV>(g + 8, col)));
  const float values[4] = {v0p.x, v0p.y, v1p.x, v1p.y};
  // From the first row on whose value or prediction is NaN or infinite, the deltas and outputs of a column are NaN, as
  // in the recurrence. The prefix is NaN where the key, decay or beta of the token make the solve NaN. A query affects
  // only the output of its token. A caller may keep the rows before that one, so they must be the same as without it:
  // they are computed as if the chunk ended there.
  bool lost[4] = {};
  if constexpr (kSpecial) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      lost[j] = !isfinite(values[j]) || !isfinite(pred[j]) || !isfinite(ctl.prefix[g + (j >= 2 ? 8 : 0)]);
    }
    FlagLaterRows(lost, lane);
  }
  float r[4];
  bool needs_wide = loses_range && head_decay != 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float prefix = ctl.prefix[g + (j >= 2 ? 8 : 0)];
    // A large restoration exponent can make a flushed MMA result significant.
    const bool flushes = prefix != 0.0f && head_decay != 0.0f && unpack_exp > 32;
    r[j] = lost[j] ? 0.0f : values[j] - unpack(prefix * pred[j]);
    out[j] = unpack(prefix * hist[j]);
    needs_wide |= !lost[j] && (!isfinite(r[j]) || (flushes && fabsf(pred[j]) < 0x1p-126f));
    if (!kSpecial || (!lost[j] && isfinite(hist[j]))) {
      needs_wide |= !isfinite(out[j]) || (flushes && fabsf(hist[j]) < 0x1p-126f);
    }
  }

  // Unscaled output = diag(prefix) * Q S + mqk * Delta.
  for (float& x : d) x = 0.0f;
  needs_wide = __any_sync(0xffffffffu, needs_wide);
  if (!needs_wide) {
    MatrixX(d, ctl.solve, r, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lost[j]) d[j] = 0.0f;
    }
    MatrixX(out, ctl.mqk, d, lane);

    // A product with the prefix that underflows changes its residual or output by less than e = 2^(unpack_exp - 126),
    // and row i of Delta by less than e * sum_j |solve[i][j]|. Next to a result that is at least 2^24 times larger this is
    // below the rounding error of FP32, the precision in which the wide path returns its results, too. The residuals do
    // not tell, because the solve can cancel larger ones. The products of fast-decaying heads underflow in most chunks
    // of a real prompt, next to values of ordinary size, so look for them only when a result is small.
    const float matters_below = unpack_exp > 0 ? __int_as_float(min(unpack_exp + 25, 255) << 23) : 0.0f;  // 2^24 e
    const float smallest_d = fminf(fminf(fabsf(d[0]), fabsf(d[1])), fminf(fabsf(d[2]), fabsf(d[3])));
    // A delta that overflows shows in it as a NaN.
    const float smallest_out = MinOrNan(MinOrNan(fabsf(out[0]), fabsf(out[1])),
                                        MinOrNan(fabsf(out[2]), fabsf(out[3])));
    if (__any_sync(0xffffffffu, smallest_d < matters_below * ctl.head[1] || !(smallest_out >= matters_below))) {
      bool prediction_underflows[4];
      bool history_underflows[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // Read it again instead of keeping the scaled products in registers for this check.
        const float prefix = *const_cast<const volatile float*>(&ctl.prefix[g + (j >= 2 ? 8 : 0)]);
        const bool has_decay = !lost[j] && prefix != 0.0f;
        prediction_underflows[j] = has_decay && pred[j] != 0.0f && fabsf(prefix * pred[j]) < 0x1p-126f;
        history_underflows[j] = has_decay && hist[j] != 0.0f && fabsf(prefix * hist[j]) < 0x1p-126f;
      }
      // The rows of a column of Delta depend on the residuals of all of its rows.
      const uint32_t column_lanes = 0x11111111u << t;
      const bool column_underflows[2] = {
          (__ballot_sync(0xffffffffu, prediction_underflows[0] || prediction_underflows[2]) & column_lanes) != 0,
          (__ballot_sync(0xffffffffu, prediction_underflows[1] || prediction_underflows[3]) & column_lanes) != 0};
      float solve_sums[2];
      AbsRowSums(solve_sums, ctl.solve, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        needs_wide |= !lost[j] && column_underflows[j & 1] && fabsf(d[j]) < matters_below * solve_sums[j >> 1];
        needs_wide |= history_underflows[j] && fabsf(out[j]) < matters_below;
        needs_wide |= !isfinite(d[j]);
      }
      needs_wide = __any_sync(0xffffffffu, needs_wide);
    }
  }
  if (!kSpecial && needs_wide) return false;
  if constexpr (!std::is_void_v<Trace>) {
    if (lane == 0) Trace::Record(needs_wide);
  }
  if (needs_wide) {
    // Restore Q*S in wide arithmetic, and keep the residual wide through the beta-weighted solve.
    double q_sum[4] = {};
    double k_sum[4] = {};
#pragma unroll
    for (int m = 0; m < kMT; ++m) {
#pragma unroll 1
      for (int r = 0; r < 16; ++r) {
        const int key = m * 16 + r;
        const int src_lane = (r & 7) * 4 + t;
        const double s0 = __shfl_sync(0xffffffffu, r < 8 ? st[m][0] : st[m][2], src_lane);
        const double s1 = __shfl_sync(0xffffffffu, r < 8 ? st[m][1] : st[m][3], src_lane);
        const int idx0 = VectorIndex(g, key);
        const int idx1 = VectorIndex(g + 8, key);
        const double q0 = __bfloat162float(q_tile[idx0]);
        const double q1 = __bfloat162float(q_tile[idx1]);
        const double k0 = __bfloat162float(k_tile[idx0]);
        const double k1 = __bfloat162float(k_tile[idx1]);
        q_sum[0] += q0 * s0;
        q_sum[1] += q0 * s1;
        q_sum[2] += q1 * s0;
        q_sum[3] += q1 * s1;
        k_sum[0] += k0 * s0;
        k_sum[1] += k0 * s1;
        k_sum[2] += k1 * s0;
        k_sum[3] += k1 * s1;
      }
    }
    double residual[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const double decay = static_cast<double>(head_decay) * ctl.prefix[g + (j >= 2 ? 8 : 0)];
      residual[j] = lost[j] ? 0.0 : values[j] - k_sum[j] * decay;
      out[j] = static_cast<float>(q_sum[j] * decay);
    }
    double delta[4] = {};
#pragma unroll 1
    for (int row = 0; row < kCK; ++row) {
      const int src_lane = (row & 7) * 4 + t;
      const double r0 = __shfl_sync(0xffffffffu, row < 8 ? residual[0] : residual[2], src_lane);
      const double r1 = __shfl_sync(0xffffffffu, row < 8 ? residual[1] : residual[3], src_lane);
      const double a0 = ctl.solve[FragmentIndex(g, row)];
      const double a1 = ctl.solve[FragmentIndex(g + 8, row)];
      delta[0] += a0 * r0;
      delta[1] += a0 * r1;
      delta[2] += a1 * r0;
      delta[3] += a1 * r1;
    }
    // A delta can still leave the range of FP32.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      d[j] = static_cast<float>(delta[j]);
      lost[j] = lost[j] || !isfinite(d[j]);
    }
    FlagLaterRows(lost, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lost[j]) d[j] = 0.0f;
    }
    MatrixX(out, ctl.mqk, d, lane);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (lost[j]) d[j] = out[j] = NAN;
  }
  return true;
}

// S = exp(G_last - G_0) * (exp(G_0) * S) + K^T * diag(suffix) * Delta (state stays FP32 in registers).
template <int kDV>
__device__ __forceinline__ void ScanUpdateState(float (&st)[kS / 16][4], const ScanStage<kDV>& stage,
                                                const float (&d)[4], int lane) {
  constexpr int kMT = kS / 16;
  const int g = lane >> 2;
  const ControlTile& ctl = stage.control;
  const uint32_t db0 = MovmatrixTrans(PackBf16x2(d[0] * ctl.suffix[g], d[1] * ctl.suffix[g]));
  const uint32_t db1 = MovmatrixTrans(PackBf16x2(d[2] * ctl.suffix[g + 8], d[3] * ctl.suffix[g + 8]));
  const float head_decay = ctl.head[0];
  const float decay = ctl.prefix[kCK - 1];
#pragma unroll
  for (int m = 0; m < kMT; ++m) {
#pragma unroll
    for (float& x : st[m]) x = x * head_decay * decay;
    uint32_t af[4];
    LoadBf16ATrans(stage.qk.k, m * 16, lane, af);
    MmaBf16(st[m], af[0], af[1], af[2], af[3], db0, db1);
  }
}
#endif

template <int kG>
struct PrepareShared {
  QkChunk qk;
  Control control[kG];
  float gram[2][kCK * kCK];
  float prefix[kG][kCK];
  float beta[kG][kCK];
  float lower[kG][kCK * kCK];
  float inv[kG][kCK * kCK];
  float sumsq[kPrepThreads / 32][kCK];
};

template <int kDV>
struct ScanShared {
  ScanStage<kDV> stage[kStages];
  uint64_t full[kStages];
  uint64_t empty[kStages];
};

template <int kG>
__global__ void __launch_bounds__(kPrepThreads, 2) GatedDeltaNetReg16PrepareKernel(
    VariantPack<__nv_bfloat16> pack, KernelParams p, QkChunk* __restrict__ qk_out,
    Control* __restrict__ ctl_out, int chunk_base, int chunks_per_pass) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ PrepareShared<kG> sm;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int b = blockIdx.x;
  const int qh = blockIdx.y;
  const int c_local = blockIdx.z;

  int64_t tok_base, seq_len64;
  SequenceRange(pack.cu_seqlens, b, p.total_tokens, p.uniform_len, &tok_base, &seq_len64);
  const int seq_len = static_cast<int>(seq_len64);
  if (p.state_update_tail_pass && pack.capture_count != nullptr && p.state_update_capacity > 0 &&
      max(0, min(min(pack.capture_count[b], p.state_update_capacity), seq_len)) > 0) {
    return;
  }
  if (p.short_row_tail_pass && seq_len < kChunkedMinTokens) {
    return;
  }

  const int chunk0 = (chunk_base + c_local) * kCK;
  if (chunk0 >= seq_len) return;
  const int len = min(kCK, seq_len - chunk0);

  const int64_t packed_stride = static_cast<int64_t>(p.num_heads_q) * kS +
                                static_cast<int64_t>(p.num_heads_k) * kS +
                                static_cast<int64_t>(p.num_heads_v) * kS;
  const int64_t q_stride = pack.packed_qkv ? packed_stride : static_cast<int64_t>(p.num_heads_q) * kS;
  const int64_t k_stride = pack.packed_qkv ? packed_stride : static_cast<int64_t>(p.num_heads_k) * kS;

  const bool is_q = tid < kS;
  const int col = tid & (kS - 1);
  const __nv_bfloat16* src_base = (is_q ? pack.query : pack.key) + static_cast<int64_t>(qh) * kS + col;
  const int64_t src_stride = is_q ? q_stride : k_stride;

  float v[kCK];
#pragma unroll
  for (int r = 0; r < kCK; ++r) {
    v[r] = (r < len) ? __bfloat162float(src_base[(tok_base + chunk0 + r) * src_stride]) : 0.0f;
  }

  __nv_bfloat16* dst_qk = is_q ? sm.qk.q : sm.qk.k;
  if (p.qk_l2_norm) {
#pragma unroll
    for (int r = 0; r < kCK; ++r) {
      float sq = v[r] * v[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
      if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    const int w0 = is_q ? 0 : 4;
    const float l2_eps = (p.gate_activation == GateActivation::kSigmoidDecay) ? 1e-6f : 1e-12f;
#pragma unroll
    for (int r = 0; r < kCK; ++r) {
      const float inv =
          rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] + sm.sumsq[w0 + 3][r] + l2_eps);
      dst_qk[VectorIndex(r, col)] = __float2bfloat16_rn(v[r] * inv);
    }
  } else {
#pragma unroll
    for (int r = 0; r < kCK; ++r) {
      dst_qk[VectorIndex(r, col)] = __float2bfloat16_rn(v[r]);
    }
  }

  if (tid < 28) {
#pragma unroll
    for (int j = 0; j < kG; ++j) sm.control[j].pad[tid] = 0;
  }

  // Contiguous GQA pairing matching ORT: value heads owned by key head qh are hv = qh * kG + j.
  if (tid < kCK * kG) {
    const int j = tid / kCK;
    const int i = tid % kCK;
    const int hv = qh * kG + j;
    const int live = min(32, kCK * kG - 32 * warp);
    const uint32_t mask = live == 32 ? 0xffffffffu : ((1u << live) - 1u);
    float g = 0.0f;
    float bval = 0.0f;
    if (i < len) {
      const int64_t gi = (tok_base + chunk0 + i) * p.num_heads_v + hv;
      g = pack.decay != nullptr
              ? EffectiveDecay(LoadGate<__nv_bfloat16>(pack.decay, gi, pack.gates_in_input_type),
                               pack.a_log, pack.dt_bias, hv, p.gate_activation, p.gate_lower_bound)
              : 0.0f;
      bval = pack.beta != nullptr
                 ? EffectiveBeta(LoadGate<__nv_bfloat16>(pack.beta, gi, pack.gates_in_input_type),
                                 p.beta_activation)
                 : 1.0f;
    }
    sm.beta[j][i] = bval;
#pragma unroll
    for (int o = 1; o < kCK; o <<= 1) {
      const float prev = __shfl_up_sync(mask, g, o, kCK);
      if (i >= o) g += prev;
    }
    sm.prefix[j][i] = g;
    const float first = __shfl_sync(mask, g, 0, kCK);
    sm.control[j].prefix[i] = FastEx2((g - first) * kLog2E);
    const float last = __shfl_sync(mask, g, kCK - 1, kCK);
    sm.control[j].suffix[i] = FastEx2((last - g) * kLog2E);
    if (i < 4) sm.control[j].head[i] = i == 0 ? FastEx2(first * kLog2E) : 0.0f;
  }
  __syncthreads();

  // K K^T (warp 0) and Q K^T (warp 1) on the normalized BF16 Q/K tiles.
  if (tid < 64) {
    const __nv_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
    float acc[2][4] = {};
#pragma unroll
    for (int off = 0; off < kS; off += 16) {
      uint32_t af[4];
      LdsmX4(af[0], af[1], af[2], af[3],
             SmemAddr(a + VectorIndex((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        uint32_t bf[2];
        LdsmX2(bf[0], bf[1],
               SmemAddr(sm.qk.k + VectorIndex(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
        MmaBf16(acc[n], af[0], af[1], af[2], af[3], bf[0], bf[1]);
      }
    }
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = (lane >> 2) + (i >> 1) * 8;
        const int c = n * 8 + (lane & 3) * 2 + (i & 1);
        sm.gram[warp][r * kCK + c] = acc[n][i];
      }
    }
  }
  __syncthreads();

  for (int e = tid; e < kG * kCK * kCK; e += kPrepThreads) {
    const int j = e / (kCK * kCK);
    const int r = (e / kCK) % kCK;
    const int c = e % kCK;
    const float decay = r >= c ? FastEx2((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
    const float kk = r >= c ? sm.gram[0][r * kCK + c] * decay : 0.0f;
    sm.lower[j][r * kCK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
    sm.control[j].mqk[FragmentIndex(r, c)] = r >= c ? sm.gram[1][r * kCK + c] * decay : 0.0f;
  }
  __syncthreads();

  // Exact forward substitution for (I + L)^-1: warp j owns value head j, lane c (0..15) owns column c.
  if (warp < kG) {
    const int c = lane & 15;
    const float* lower = sm.lower[warp];
    float* solve = sm.inv[warp];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < kCK; ++r) {
      float val = (r == c) ? 1.0f : 0.0f;
#pragma unroll
      for (int j = 0; j < r; ++j) {
        val = fmaf(-lower[r * kCK + j], solve[SquareIndex(j, c)], val);
      }
      if (lane < kCK) solve[SquareIndex(r, c)] = val;
      sum += fabsf(val);
      __syncwarp();
    }
    sum = lane < kCK ? sum * fabsf(sm.beta[warp][c]) : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) sm.control[warp].head[1] = isfinite(sum) ? sum : INFINITY;
  }
  __syncthreads();

  static_assert(kPrepThreads == kCK * kCK && kCK == 16,
                "Each iteration covers one value head, with each half-warp on one row.");
  const int r = tid / kCK;
  const int c = tid % kCK;
  const uint32_t row_mask = 0xffffu << (lane & 16);
  for (int j = 0; j < kG; ++j) {
    const float value = r >= c ? sm.inv[j][SquareIndex(r, c)] * sm.beta[j][c] : 0.0f;
    sm.control[j].solve[FragmentIndex(r, c)] = value;
    const uint32_t bad = __ballot_sync(0xffffffffu, !isfinite(value));
    if (c == 0 && (bad & row_mask) != 0u) {
      sm.control[j].prefix[r] = NAN;
    }
  }
  __syncthreads();

  constexpr int kCW = static_cast<int>(sizeof(Control) / 16);
  for (int e = tid; e < kG * kCW; e += kPrepThreads) {
    const int j = e / kCW;
    const int hv = qh * kG + j;
    const int64_t ctl_idx = (static_cast<int64_t>(b) * p.num_heads_v + hv) * chunks_per_pass + c_local;
    reinterpret_cast<uint4*>(ctl_out + ctl_idx)[e % kCW] =
        reinterpret_cast<const uint4*>(&sm.control[j])[e % kCW];
  }
  const int64_t qk_idx = (static_cast<int64_t>(b) * p.num_heads_k + qh) * chunks_per_pass + c_local;
  uint4* qd = reinterpret_cast<uint4*>(qk_out + qk_idx);
  const uint4* qs = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
  for (int i = tid; i < static_cast<int>(sizeof(QkChunk) / 16); i += kPrepThreads) {
    qd[i] = qs[i];
  }
#else
  (void)pack;
  (void)p;
  (void)qk_out;
  (void)ctl_out;
  (void)chunk_base;
  (void)chunks_per_pass;
#endif
}

// The scan blocks that share an SM, which bounds the registers of the scan. The shared memory of SM 9.x and 10.x holds five,
// but five would leave the scan too few registers. That of SM 8.x and 12.x holds at most three.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1100
constexpr int kScanBlocksPerSm = 4;
#else
constexpr int kScanBlocksPerSm = 3;
#endif

template <int kDV, typename Trace = void>
__global__ void __launch_bounds__((kDV / 8 + 1) * 32, kScanBlocksPerSm) GatedDeltaNetReg16ScanKernel(
    VariantPack<__nv_bfloat16> pack, KernelParams p, const QkChunk* __restrict__ qk_in,
    const Control* __restrict__ ctl_in, float* __restrict__ carry,
    int chunk_base, int chunks_per_pass, int n_chunks, bool first_pass, bool last_pass) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kNC = kDV / 8;  // consumer warps
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<ScanShared<kDV>*>(smem_raw);

  const int b = blockIdx.x;
  const int hv = blockIdx.y;
  const int v0 = blockIdx.z * kDV;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  int64_t tok_base, seq_len64;
  SequenceRange(pack.cu_seqlens, b, p.total_tokens, p.uniform_len, &tok_base, &seq_len64);
  const int seq_len = static_cast<int>(seq_len64);
  if (p.state_update_tail_pass && pack.capture_count != nullptr && p.state_update_capacity > 0 &&
      max(0, min(min(pack.capture_count[b], p.state_update_capacity), seq_len)) > 0) {
    return;
  }
  if (p.short_row_tail_pass && seq_len < kChunkedMinTokens) {
    return;
  }

  const int total_seq_chunks = (seq_len + kCK - 1) / kCK;
  const int run_chunks = max(0, min(n_chunks, total_seq_chunks - chunk_base));

  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < kStages; ++i) {
      MbarInit(&sm.full[i], 32);
      MbarInit(&sm.empty[i], kNC);
    }
  }
  __syncthreads();

  const int64_t packed_stride = static_cast<int64_t>(p.num_heads_q) * kS +
                                static_cast<int64_t>(p.num_heads_k) * kS +
                                static_cast<int64_t>(p.num_heads_v) * kS;
  const int64_t v_in_stride = pack.packed_qkv ? packed_stride : static_cast<int64_t>(p.num_heads_v) * kS;
  const int64_t v_out_stride = static_cast<int64_t>(p.num_heads_v) * kS;
  const int qh = hv * p.num_heads_k / p.num_heads_v;

  if (warp == kNC) {
    // Producer warp: streams QkChunk, ControlTile, and V stripe via cp.async into the 4-stage ring.
    constexpr int kPerRow = kDV * static_cast<int>(sizeof(__nv_bfloat16)) / 16;  // 16B transfers per V row
    constexpr int kElPerXfer = 16 / static_cast<int>(sizeof(__nv_bfloat16));     // 8 bf16 per transfer
    const QkChunk* qsrc = qk_in + (static_cast<int64_t>(b) * p.num_heads_k + qh) * chunks_per_pass;
    const Control* csrc = ctl_in + (static_cast<int64_t>(b) * p.num_heads_v + hv) * chunks_per_pass;
    const __nv_bfloat16* vsrc = pack.value + static_cast<int64_t>(hv) * kS + v0;

    for (int c_local = 0; c_local < run_chunks; ++c_local) {
      const int slot = c_local % kStages;
      if (c_local >= kStages) {
        MbarWait(&sm.empty[slot], ((c_local / kStages) - 1) & 1);
      }
      ScanStage<kDV>& st = sm.stage[slot];
      const uint4* qs = reinterpret_cast<const uint4*>(qsrc + c_local);
      uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
      for (int i = lane; i < static_cast<int>(sizeof(QkChunk) / 16); i += 32) {
        CpAsync16(qd + i, qs + i, 16);
      }
      const uint4* cs = reinterpret_cast<const uint4*>(csrc + c_local);
      uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
      for (int i = lane; i < static_cast<int>(sizeof(ControlTile) / 16); i += 32) {
        CpAsync16(cd + i, cs + i, 16);
      }
      const int chunk0 = (chunk_base + c_local) * kCK;
#pragma unroll
      for (int i = lane; i < kCK * kPerRow; i += 32) {
        const int row = i / kPerRow;
        const int col = (i % kPerRow) * kElPerXfer;
        const int t = chunk0 + row;
        CpAsync16(st.value + ValueIndex<kDV>(row, col),
                  vsrc + (tok_base + (t < seq_len ? t : 0)) * v_in_stride + col,
                  t < seq_len ? 16 : 0);
      }
      MbarArriveCpAsync(&sm.full[slot]);
    }
    return;
  }

  // Consumer warps (0 .. kNC - 1): warp owns 8 value columns and all 128 key rows of FP32 state in registers.
  constexpr int kMT = kS / 16;  // 8 key tiles of 16
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col = warp * 8 + t * 2;
  const int64_t st_off = (static_cast<int64_t>(b) * p.num_heads_v + hv) * kS * kS;
  const float* seed = first_pass ? pack.initial_state : carry;

  // ORT state is V-major: [B, Hv, V, K], element (key = r, value = v0 + c) is at st_off + (v0 + c) * 128 + r.
  float st[kMT][4];
  if (seed != nullptr) {
    const float* s0 = seed + st_off + static_cast<int64_t>(v0 + col) * kS;
    const float* s1 = s0 + kS;
#pragma unroll
    for (int m = 0; m < kMT; ++m) {
      const int key = m * 16 + g;
      st[m][0] = s0[key];
      st[m][1] = s1[key];
      st[m][2] = s0[key + 8];
      st[m][3] = s1[key + 8];
    }
  } else {
#pragma unroll
    for (int m = 0; m < kMT; ++m) {
      st[m][0] = st[m][1] = st[m][2] = st[m][3] = 0.0f;
    }
  }

  for (int c_local = 0; c_local < run_chunks; ++c_local) {
    const int slot = c_local % kStages;
    MbarWait(&sm.full[slot], (c_local / kStages) & 1);
    float out[4];
    float d[4];
    if (!ScanDeltas<false, kDV, Trace>(st, sm.stage[slot], col, lane, out, d)) {
      ScanDeltas<true, kDV, Trace>(st, sm.stage[slot], col, lane, out, d);
    }

    const int t0 = (chunk_base + c_local) * kCK + g;
    if (t0 < seq_len) {
      __nv_bfloat16* o0 = pack.output + (tok_base + t0) * v_out_stride + static_cast<int64_t>(hv) * kS + v0 + col;
      *reinterpret_cast<__nv_bfloat162*>(o0) = __floats2bfloat162_rn(out[0] * p.scale, out[1] * p.scale);
    }
    if (t0 + 8 < seq_len) {
      __nv_bfloat16* o1 =
          pack.output + (tok_base + t0 + 8) * v_out_stride + static_cast<int64_t>(hv) * kS + v0 + col;
      *reinterpret_cast<__nv_bfloat162*>(o1) = __floats2bfloat162_rn(out[2] * p.scale, out[3] * p.scale);
    }

    ScanUpdateState(st, sm.stage[slot], d, lane);
    __syncwarp();
    if (lane == 0) MbarArrive(&sm.empty[slot]);
  }

  // Write final / carry state back to V-major [B, Hv, V, K].
  if (carry != nullptr) {
    float* d0 = carry + st_off + static_cast<int64_t>(v0 + col) * kS;
    float* d1 = d0 + kS;
#pragma unroll
    for (int m = 0; m < kMT; ++m) {
      const int key = m * 16 + g;
      d0[key] = st[m][0];
      d1[key] = st[m][1];
      d0[key + 8] = st[m][2];
      d1[key + 8] = st[m][3];
    }
  }
  if (last_pass && pack.final_state != nullptr) {
    float* d0 = pack.final_state + st_off + static_cast<int64_t>(v0 + col) * kS;
    float* d1 = d0 + kS;
#pragma unroll
    for (int m = 0; m < kMT; ++m) {
      const int key = m * 16 + g;
      d0[key] = st[m][0];
      d1[key] = st[m][1];
      d0[key + 8] = st[m][2];
      d1[key + 8] = st[m][3];
    }
  }
#else
  (void)pack;
  (void)p;
  (void)qk_in;
  (void)ctl_in;
  (void)carry;
  (void)chunk_base;
  (void)chunks_per_pass;
  (void)n_chunks;
  (void)first_pass;
  (void)last_pass;
#endif
}

// Whether the image loaded on the current device has the SM80+ implementation (m16n8k16 bf16, m16n8k8 tf32,
// mbarrier) of the Reg16 kernels. Probed once per device.
inline bool Reg16KernelImageReady() {
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  return sm80_image.Get([](int /*device*/) {
    return onnxruntime::cuda::KernelImagesAtLeast(80, GatedDeltaNetReg16PrepareKernel<2>,
                                                  GatedDeltaNetReg16ScanKernel<32>);
  });
}

inline bool CanUseReg16Split(const Descriptor& desc, const Plan& plan, const VariantPack<__nv_bfloat16>& pack) {
  static const bool enabled = onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_GDN_REG16_PREFILL", 1) != 0;
  if (!enabled) return false;
  if (desc.bf16_precision != Bf16Precision::kBf16) return false;
  if (desc.update_rule != UpdateRule::kGatedDelta || desc.decay_per_key_dim) return false;
  if (desc.head_size_qk != kS || desc.head_size_v != kS) return false;
  if (desc.num_heads_q != desc.num_heads_k || desc.num_heads_k <= 0 || desc.num_heads_v <= 0) return false;
  if (desc.num_heads_v % desc.num_heads_k != 0) return false;
  const int g = desc.num_heads_v / desc.num_heads_k;
  if (g < 1 || g > 4) return false;
  if (desc.sm_major < 8 || pack.workspace == nullptr) return false;
  if ((reinterpret_cast<uintptr_t>(pack.value) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(pack.workspace) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(pack.output) & 3u) != 0) {
    return false;
  }
  if (!Reg16KernelImageReady()) return false;
  // Require enough workspace for at least 1 chunk + optional carry.
  const size_t per_chunk =
      static_cast<size_t>(desc.batch) * (static_cast<size_t>(desc.num_heads_k) * sizeof(QkChunk) +
                                         static_cast<size_t>(desc.num_heads_v) * sizeof(Control));
  const size_t carry_bytes =
      sizeof(float) * static_cast<size_t>(desc.batch) * desc.num_heads_v * kS * kS;
  return plan.workspace_bytes >= per_chunk + carry_bytes + 512;
}

template <typename Trace = void>
Status LaunchGatedDeltaNetReg16Split(const Descriptor& desc, const Plan& plan, const VariantPack<__nv_bfloat16>& pack,
                                     float scale, cudaStream_t stream) {
  KernelParams p{};
  p.total_tokens = desc.total_tokens;
  p.uniform_len = desc.batch > 0 ? desc.total_tokens / desc.batch : 0;
  p.num_heads_q = desc.num_heads_q;
  p.num_heads_k = desc.num_heads_k;
  p.num_heads_v = desc.num_heads_v;
  p.scale = scale;
  p.gate_lower_bound = desc.gate_lower_bound;
  p.gate_activation = desc.gate_activation;
  p.beta_activation = desc.beta_activation;
  p.update_rule = desc.update_rule;
  p.qk_l2_norm = desc.qk_l2_norm;
  p.state_update_capacity = desc.state_update_capacity;
  p.decay_per_key_dim_flag = 0;
  p.bf16_precision = desc.bf16_precision;
  p.state_update_tail_pass = plan.state_update_tail_pass;
  p.short_row_tail_pass = plan.short_row_tail_pass;

  const int64_t longest =
      desc.ragged ? desc.total_tokens
                  : (desc.batch > 0 ? (desc.total_tokens + desc.batch - 1) / desc.batch : 0);
  const int total_chunks = static_cast<int>((longest + kCK - 1) / kCK);
  if (total_chunks <= 0) return Status::OK();

  auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t{255u}; };
  const size_t per_chunk =
      static_cast<size_t>(desc.batch) * (static_cast<size_t>(desc.num_heads_k) * sizeof(QkChunk) +
                                         static_cast<size_t>(desc.num_heads_v) * sizeof(Control));
  const size_t carry_bytes =
      sizeof(float) * static_cast<size_t>(desc.batch) * desc.num_heads_v * kS * kS;
  const size_t usable = plan.workspace_bytes > 512 ? (plan.workspace_bytes - 512) : 0;
  const bool multi_pass = static_cast<size_t>(total_chunks) * per_chunk > usable;
  const size_t tile_budget = multi_pass ? (usable - carry_bytes) : usable;
  int chunks_per_pass = static_cast<int>(tile_budget / per_chunk);
  chunks_per_pass = std::max(1, std::min(chunks_per_pass, total_chunks));

  uintptr_t ws_base = reinterpret_cast<uintptr_t>(pack.workspace);
  ws_base = align256(ws_base);
  auto* qk_buf = reinterpret_cast<QkChunk*>(ws_base);
  const size_t qk_bytes =
      align256(static_cast<size_t>(desc.batch) * desc.num_heads_k * chunks_per_pass * sizeof(QkChunk));
  auto* ctl_buf = reinterpret_cast<Control*>(ws_base + qk_bytes);
  const size_t ctl_bytes =
      align256(static_cast<size_t>(desc.batch) * desc.num_heads_v * chunks_per_pass * sizeof(Control));
  float* carry = (chunks_per_pass < total_chunks) ? reinterpret_cast<float*>(ws_base + qk_bytes + ctl_bytes) : nullptr;

  constexpr int kDV = 32;
  constexpr size_t kScanSmem = sizeof(ScanShared<kDV>);
  // The attribute is per device, so set it on every launch rather than caching it process-wide.
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaFuncSetAttribute(GatedDeltaNetReg16ScanKernel<kDV, Trace>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     static_cast<int>(kScanSmem))));

  const int g = desc.num_heads_v / desc.num_heads_k;
  const dim3 scan_grid(desc.batch, desc.num_heads_v, kS / kDV);
  constexpr int kScanThreads = (kDV / 8 + 1) * 32;

  for (int base = 0; base < total_chunks; base += chunks_per_pass) {
    const int n = std::min(chunks_per_pass, total_chunks - base);
    const bool first = base == 0;
    const bool last = base + n >= total_chunks;
    const dim3 prep_grid(desc.batch, desc.num_heads_k, n);
    switch (g) {
      case 1:
        GatedDeltaNetReg16PrepareKernel<1><<<prep_grid, kPrepThreads, 0, stream>>>(
            pack, p, qk_buf, ctl_buf, base, chunks_per_pass);
        break;
      case 2:
        GatedDeltaNetReg16PrepareKernel<2><<<prep_grid, kPrepThreads, 0, stream>>>(
            pack, p, qk_buf, ctl_buf, base, chunks_per_pass);
        break;
      case 3:
        GatedDeltaNetReg16PrepareKernel<3><<<prep_grid, kPrepThreads, 0, stream>>>(
            pack, p, qk_buf, ctl_buf, base, chunks_per_pass);
        break;
      case 4:
        GatedDeltaNetReg16PrepareKernel<4><<<prep_grid, kPrepThreads, 0, stream>>>(
            pack, p, qk_buf, ctl_buf, base, chunks_per_pass);
        break;
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "GatedDeltaNetReg16: unsupported GQA ratio ", g);
    }
    GatedDeltaNetReg16ScanKernel<kDV, Trace><<<scan_grid, kScanThreads, kScanSmem, stream>>>(
        pack, p, qk_buf, ctl_buf, carry, base, chunks_per_pass, n, first, last);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  }
  return Status::OK();
}

}  // namespace reg16
}  // namespace gated_delta_net
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
