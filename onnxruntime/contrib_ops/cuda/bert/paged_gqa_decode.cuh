// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Device helpers shared by the split-KV GQA kernels: paged_gqa_decode.cu (mma.sync, SM80+) and
// paged_gqa_verify_sm90.cu (wgmma, SM90).

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "contrib_ops/cuda/bert/paged_gqa_decode.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace paged_gqa {

constexpr int kHead = 128;
constexpr int kRows = 16;  // query heads of one KV head: the MMA M dimension
constexpr float kLog2E = 1.4426950408889634f;
constexpr int kCodeSumBits = 14;  // |sum of a key's codes| <= 2^14: kHead dimensions of at most 2^7

// Four INT8 values -> two FP16 pairs, exact: the biased byte b + 128 becomes the half 1024 + (b + 128), from which
// 1152 is subtracted.
__device__ __forceinline__ void Int8x4ToHalf2x2(uint32_t v, uint32_t& lo, uint32_t& hi) {
  const uint32_t u = v ^ 0x80808080u;
  uint32_t h01 = __byte_perm(u, 0x64646464u, 0x7150);
  uint32_t h23 = __byte_perm(u, 0x64646464u, 0x7352);
  const half2 bias = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
  const half2 r01 = __hsub2(*reinterpret_cast<half2*>(&h01), bias);
  const half2 r23 = __hsub2(*reinterpret_cast<half2*>(&h23), bias);
  lo = *reinterpret_cast<const uint32_t*>(&r01);
  hi = *reinterpret_cast<const uint32_t*>(&r23);
}

// Four INT4 codes q + 8, one per byte of u -> two FP16 pairs of q, exact like Int8x4ToHalf2x2 (1032 = 1024 + 8).
__device__ __forceinline__ void Int4x4ToHalf2x2(uint32_t u, uint32_t& lo, uint32_t& hi) {
  uint32_t h01 = __byte_perm(u, 0x64646464u, 0x7150);
  uint32_t h23 = __byte_perm(u, 0x64646464u, 0x7352);
  const half2 bias = __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));
  const half2 r01 = __hsub2(*reinterpret_cast<half2*>(&h01), bias);
  const half2 r23 = __hsub2(*reinterpret_cast<half2*>(&h23), bias);
  lo = *reinterpret_cast<const uint32_t*>(&r01);
  hi = *reinterpret_cast<const uint32_t*>(&r23);
}

// The 8 packed INT4 channels of one 32-bit word (channel 2j in the low nibble of byte j) -> FP16 pairs of channels
// (0, 1), (2, 3), (4, 5), (6, 7).
__device__ __forceinline__ void Int4x8ToHalf2x4(uint32_t w, uint32_t& c01, uint32_t& c23, uint32_t& c45,
                                                uint32_t& c67) {
  const uint32_t even = w & 0x0F0F0F0Fu;        // channels 0, 2, 4, 6
  const uint32_t odd = (w >> 4) & 0x0F0F0F0Fu;  // channels 1, 3, 5, 7
  Int4x4ToHalf2x2(__byte_perm(even, odd, 0x5140), c01, c23);
  Int4x4ToHalf2x2(__byte_perm(even, odd, 0x7362), c45, c67);
}

__device__ __forceinline__ uint32_t Word(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

__device__ __forceinline__ uint32_t SubBf16x2(uint32_t a, uint32_t b) {
  const __nv_bfloat162 r =
      __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t MulBf16x2(uint32_t a, uint32_t b) {
  const __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// The MMAs sum Q times the raw K codes in FP32, and only then does the scalar scale apply. A small scale can make a
// finite score of a sum beyond FP32's range: Q = 2^126 times code 8 at a K scale of 2^-125 is 16. So the part of the
// scale that is a power of two (at most one) multiplies Q first, leaving kCodeSumBits of it to the sum: no partial sum
// can then overflow unless the scaled one would. Powers of two keep every bit, except of Q values so small that they
// change a score by less than 2^-90.
struct ScoreScale {
  uint32_t query;  // a BF16 pair
  float sum;
};

__device__ __forceinline__ ScoreScale SplitScoreScale(float scale, float mult) {
  int scale_exp = 0;
  int mult_exp = 0;
  const float mantissa = frexpf(scale, &scale_exp) * frexpf(mult, &mult_exp) * kLog2E;
  const int exponent = scale_exp + mult_exp;
  const int query_exp = max(min(exponent - kCodeSumBits, 0), -126);
  ScoreScale r;
  r.query = static_cast<uint32_t>(query_exp + 127) * 0x00800080u;
  r.sum = ldexpf(mantissa, exponent - query_exp);
  return r;
}

// Four INT8 values -> two BF16 pairs, exact. With the byte b in the low half of 0x43xx, whose BF16 value is
// 128 + (b & 0x7F) once the sign bit is cleared, b = (128 + (b & 0x7F)) - (128 + (b & 0x80)).
__device__ __forceinline__ void Int8x4ToBf16x2x2(uint32_t v, uint32_t& lo, uint32_t& hi) {
  const uint32_t h01 = __byte_perm(v, 0x43434343u, 0x7150);
  const uint32_t h23 = __byte_perm(v, 0x43434343u, 0x7352);
  lo = SubBf16x2(h01 & 0xFF7FFF7Fu, h01 & 0xFF80FF80u);
  hi = SubBf16x2(h23 & 0xFF7FFF7Fu, h23 & 0xFF80FF80u);
}

// Four INT4 codes q + 8, one per byte of u -> two BF16 pairs of q, exact: 0x4300 + code is 128 + code, less 136.
__device__ __forceinline__ void Int4x4ToBf16x2x2(uint32_t u, uint32_t& lo, uint32_t& hi) {
  lo = SubBf16x2(__byte_perm(u, 0x43434343u, 0x7150), 0x43084308u);
  hi = SubBf16x2(__byte_perm(u, 0x43434343u, 0x7352), 0x43084308u);
}

__device__ __forceinline__ uint32_t FloatsToHalf2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void MmaF16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void MmaBf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void LdMatrixX4Trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                const half* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#endif
}

__device__ __forceinline__ float Exp2(float x) {
#if defined(__CUDA_ARCH__)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

struct RequestRange {
  int token;  // query / output row
  int lo;
  int hi;
  int batch_index;
  int step_begin;      // cache position of the step's first token (past_seqlens)
  uint32_t step_mask;  // bit j: the token may attend to the step's token j (all ones unless a tree)
};

// Query token q belongs to the request whose cumulative range contains it; token w of a request of q_len tokens sees
// the cache before the step and tokens 0..w of the step (causal), bounded below by the sliding window. A tree token
// sees only its ancestors among tokens 0..w, and its window ends at its logical position past + depth.
// The loads bypass L1, since they may run before griddepcontrol.wait.
__device__ __forceinline__ RequestRange GetRange(const PagedGqaDecodeParams& p, int q) {
  int lo_b = 0, hi_b = p.batch;
  while (lo_b < hi_b) {
    const int mid = (lo_b + hi_b) >> 1;
    if (q < __ldcg(p.cumulative_seqlens_q + mid + 1)) {
      hi_b = mid;
    } else {
      lo_b = mid + 1;
    }
  }
  const int b = lo_b;
  RequestRange r;
  r.token = q;
  const int seq_begin = __ldcg(p.cumulative_seqlens_q + b);
  const int local = q - seq_begin;
  r.step_begin = __ldcg(p.past_seqlens + b);
  r.step_mask = ~0u;
  r.hi = r.step_begin + local + 1;
  int window_end = r.hi;  // one past the token's logical position
  if (p.tree_parent_ids != nullptr) {
    // Every lane loads one parent of the request's first 32 tokens, and the ancestor walk then shuffles instead of
    // chaining global loads. The whole warp calls this with the same q, so cur is warp-uniform. Ancestors have smaller
    // indices (tree_parent_ids[t] < t), so hi stays past + local + 1.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q_len = __ldcg(p.cumulative_seqlens_q + b + 1) - seq_begin;
    const int my_parent = lane < q_len ? __ldcg(p.tree_parent_ids + seq_begin + lane) : -1;
    if (__shfl_sync(0xffffffffu, my_parent, 0) != -2 && local < 32) {
      uint32_t mask = 0u;
      int depth = -1;
      for (int cur = local, step = 0; step < 32 && cur >= 0; ++step) {
        // A sliding window keeps the token and its nearest local_window - 1 ancestors. The slot range [lo, hi) alone
        // cannot tell: an ancestor is stored at its row's slot, which can lie past its depth.
        if (p.local_window <= 0 || step < p.local_window) {
          mask |= 1u << cur;
        }
        ++depth;
        const int parent = __shfl_sync(0xffffffffu, my_parent, cur);
        cur = (parent >= 0 && parent < cur) ? parent : -1;
      }
      r.step_mask = mask;
      window_end = r.step_begin + depth + 1;
    }
  }
  r.lo = p.local_window > 0 ? max(0, window_end - p.local_window) : 0;
  r.batch_index = b;
  return r;
}

// out = T(T(T(o) * vs) * T(sigmoid(gate))), the rounding of the separate V-scale + gate epilogue.
__device__ __forceinline__ __nv_bfloat16 Epilogue(float o, float vs, bool has_v_scale, const __nv_bfloat16* gate) {
  float x = __bfloat162float(__float2bfloat16_rn(o));
  if (has_v_scale) {
    x = __bfloat162float(__float2bfloat16_rn(x * vs));
  }
  if (gate != nullptr) {
    const float s = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-__bfloat162float(*gate)))));
    x *= s;
  }
  return __float2bfloat16_rn(x);
}

}  // namespace paged_gqa
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
