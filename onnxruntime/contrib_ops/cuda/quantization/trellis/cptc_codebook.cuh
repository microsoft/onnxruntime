// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// INT8-table CPTC (arXiv:2611.22019, L=16 unified pair, Q=6 mirrored 64-byte INT8 table, scale 32)
// CUDA device codebook primitives for 16x16 tail-biting trellis tiles.

#pragma once

#include "contrib_ops/cuda/quantization/trellis/trellis_common.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace trellis {

// Shifting a0/a1 left by 16 lets uint32(s * (a << 16)) >> 26 compute ((s * a) & 0xFFFF) >> 10 without masking.
inline constexpr uint32_t kCptcA0Shift16 = 0x92820000u;
inline constexpr uint32_t kCptcA1Shift16 = 0xA9810000u;
inline constexpr float kCptcInvScale = 0.03125f;  // 1 / 32

__device__ __forceinline__ void PackCptcImmaActivationRow(const float (&v)[4], bool valid_row, int lane, int g,
                                                          int8_t* group_dst, float* scale_dst) {
  const bool row_non_finite =
      valid_row && __any_sync(0xffffffffu, !isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2]) || !isfinite(v[3]));
  const float max_abs =
      (valid_row && !row_non_finite)
          ? WarpMax(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))))
          : 0.0f;
  const bool valid_scale = !row_non_finite && max_abs > 0.0f;
  const float inv_scale = valid_scale ? 127.0f / max_abs : 0.0f;
  if (lane == 0) {
    *scale_dst = row_non_finite ? __int_as_float(0x7fffffff) : (valid_scale ? max_abs * (1.0f / 127.0f) : 0.0f);
  }
  // For tiny BF16 activations, the normalized values are finite even when the reciprocal scale overflows.
  const bool reciprocal_overflows = valid_scale && !isfinite(inv_scale);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = lane + 32 * i;
    const int p = col >> 5;
    const int half_idx = (col >> 4) & 1;
    const int bf = BFragmentHalfIndex(col & 15);
    const int q = bf >> 2;
    const int b_in = bf & 3;
    int qi = 0;
    if (valid_scale) {
      const float scaled = reciprocal_overflows ? __fdiv_rn(v[i], max_abs) * 127.0f : v[i] * inv_scale;
      qi = __float2int_rn(scaled);
    }
    group_dst[((p * 32 + g * 4 + q) * 8) + half_idx * 4 + b_in] = static_cast<int8_t>(min(127, max(-127, qi)));
  }
}

__device__ __forceinline__ int8_t CptcTableValueDev(int idx) {
  static constexpr int8_t kDown[64] = {
      -124,
      -110,
      -100,
      -94,
      -89,
      -85,
      -81,
      -78,
      -75,
      -73,
      -70,
      -68,
      -66,
      -64,
      -62,
      -60,
      -58,
      -57,
      -55,
      -53,
      -52,
      -50,
      -49,
      -47,
      -46,
      -45,
      -43,
      -42,
      -41,
      -39,
      -38,
      -37,
      -36,
      -35,
      -33,
      -32,
      -31,
      -30,
      -29,
      -28,
      -26,
      -25,
      -24,
      -23,
      -22,
      -21,
      -20,
      -19,
      -17,
      -16,
      -15,
      -14,
      -13,
      -12,
      -11,
      -10,
      -8,
      -7,
      -6,
      -5,
      -4,
      -2,
      -1,
      0,
  };
  return idx < 64 ? kDown[idx] : (idx <= 126 ? static_cast<int8_t>(-kDown[126 - idx]) : int8_t{0});
}

// Populate 128-entry unfolded CPTC LUT in shared memory: exact FP16 bits of 4x-scaled weights (T[i] / 8.0),
// matching EXL3's 4x epilogue convention (0.25f folded in epilogue).
__device__ __forceinline__ void InitCptcHalf4xLut(uint32_t (&lut)[128]) {
  for (int i = static_cast<int>(threadIdx.x); i < 128; i += static_cast<int>(blockDim.x)) {
    const int8_t q = CptcTableValueDev(i);
    const __half h = __float2half_rn(static_cast<float>(q) * 0.125f);
    lut[i] = static_cast<uint32_t>(__half_as_ushort(h));
  }
}

// Populate 128-entry unfolded CPTC LUT in shared memory: raw two's-complement uint8 byte in low 8 bits (for IMMA).
__device__ __forceinline__ void InitCptcInt8Lut(uint32_t (&lut)[128]) {
  for (int i = static_cast<int>(threadIdx.x); i < 128; i += static_cast<int>(blockDim.x)) {
    lut[i] = static_cast<uint32_t>(static_cast<uint8_t>(CptcTableValueDev(i)));
  }
}

// Compact 128-byte uint8_t LUT: packs 4 consecutive entries per SMEM bank, reducing bank conflicts vs uint32_t[128].
__device__ __forceinline__ void InitCptcInt8LutU8(uint8_t (&lut)[128]) {
  for (int i = static_cast<int>(threadIdx.x); i < 128; i += static_cast<int>(blockDim.x)) {
    lut[i] = static_cast<uint8_t>(CptcTableValueDev(i));
  }
}

__device__ __forceinline__ uint32_t CptcIndex(uint32_t state) {
  return ((state * kCptcA0Shift16) >> 26) + ((state * kCptcA1Shift16) >> 26);
}

__device__ __forceinline__ uint32_t DecodeCptcHalf4xPair(uint32_t s_lo, uint32_t s_hi, const uint32_t* lut) {
  const uint32_t h_lo = lut[CptcIndex(s_lo)];
  const uint32_t h_hi = lut[CptcIndex(s_hi)];
  return __byte_perm(h_lo, h_hi, 0x5410u);
}

__device__ __forceinline__ uint32_t PackCptcInt8Quad(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
                                                     const uint32_t* lut_u8) {
  const uint32_t b0 = lut_u8[CptcIndex(s0)];
  const uint32_t b1 = lut_u8[CptcIndex(s1)];
  const uint32_t b2 = lut_u8[CptcIndex(s2)];
  const uint32_t b3 = lut_u8[CptcIndex(s3)];
  const uint32_t p01 = __byte_perm(b0, b1, 0x0040u);
  const uint32_t p23 = __byte_perm(b2, b3, 0x0040u);
  return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ uint32_t PackCptcInt8QuadU8(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
                                                       const uint8_t* lut_u8) {
  const uint32_t b0 = lut_u8[CptcIndex(s0)];
  const uint32_t b1 = lut_u8[CptcIndex(s1)];
  const uint32_t b2 = lut_u8[CptcIndex(s2)];
  const uint32_t b3 = lut_u8[CptcIndex(s3)];
  const uint32_t p01 = __byte_perm(b0, b1, 0x0040u);
  const uint32_t p23 = __byte_perm(b2, b3, 0x0040u);
  return __byte_perm(p01, p23, 0x5410u);
}

// Decodes pre-loaded tile words into an m16n8k16 A fragment holding 4x-scaled INT8-table CPTC FP16 values (T[i]/8).
template <int kRateCode>
__device__ __forceinline__ void DecodeCptcHalf4xFromWords(const uint32_t (&words)[LaneBitMeta<kRateCode>::kLoadWords],
                                                          const LaneBitMeta<kRateCode>& meta,
                                                          const uint32_t* lut_h4x, uint32_t (&frag_a)[4]) {
  uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
  ExtractTileStates<kRateCode>(words, meta, s0, s1, s2, s3, s4, s5, s6, s7);
  frag_a[0] = DecodeCptcHalf4xPair(s0, s1, lut_h4x);
  frag_a[1] = DecodeCptcHalf4xPair(s4, s5, lut_h4x);
  frag_a[2] = DecodeCptcHalf4xPair(s2, s3, lut_h4x);
  frag_a[3] = DecodeCptcHalf4xPair(s6, s7, lut_h4x);
}

template <int kRateCode>
__device__ __forceinline__ void DecodeCptcHalf4xAligned(const uint32_t* tile_words, const LaneBitMeta<kRateCode>& meta,
                                                        const uint32_t* lut_h4x, uint32_t (&frag_a)[4]) {
  uint32_t words[LaneBitMeta<kRateCode>::kLoadWords];
  LoadLaneWordsAligned<kRateCode>(tile_words, meta, words);
  DecodeCptcHalf4xFromWords<kRateCode>(words, meta, lut_h4x, frag_a);
}

// Decodes one 16x16 CPTC tile into two int8x4 registers (row g and row g+8 in BFragmentHalfIndex order:
// p0, p1, p2, p3 -> a_lo; p4, p5, p6, p7 -> a_hi) for m16n8k32.row.col.s32.s8.s8.s32.
template <int kRateCode>
__device__ __forceinline__ void DecodeCptcInt8HalfFromWords(const uint32_t (&words)[LaneBitMeta<kRateCode>::kLoadWords],
                                                            const LaneBitMeta<kRateCode>& meta,
                                                            const uint32_t* lut_u8, uint32_t& a_lo, uint32_t& a_hi) {
  uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
  ExtractTileStates<kRateCode>(words, meta, s0, s1, s2, s3, s4, s5, s6, s7);
  a_lo = PackCptcInt8Quad(s0, s1, s2, s3, lut_u8);
  a_hi = PackCptcInt8Quad(s4, s5, s6, s7, lut_u8);
}

template <int kRateCode>
__device__ __forceinline__ void DecodeCptcInt8HalfFromWordsU8(
    const uint32_t (&words)[LaneBitMeta<kRateCode>::kLoadWords], const LaneBitMeta<kRateCode>& meta,
    const uint8_t* lut_u8, uint32_t& a_lo, uint32_t& a_hi) {
  uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
  ExtractTileStates<kRateCode>(words, meta, s0, s1, s2, s3, s4, s5, s6, s7);
  a_lo = PackCptcInt8QuadU8(s0, s1, s2, s3, lut_u8);
  a_hi = PackCptcInt8QuadU8(s4, s5, s6, s7, lut_u8);
}

template <int kRateCode>
__device__ __forceinline__ void DecodeCptcInt8PairAligned(const uint32_t* tile0_words, const uint32_t* tile1_words,
                                                          const LaneBitMeta<kRateCode>& meta, const uint32_t* lut_u8,
                                                          uint32_t (&frag_a)[4]) {
  uint32_t w0[LaneBitMeta<kRateCode>::kLoadWords];
  uint32_t w1[LaneBitMeta<kRateCode>::kLoadWords];
  LoadLaneWordsAligned<kRateCode>(tile0_words, meta, w0);
  DecodeCptcInt8HalfFromWords<kRateCode>(w0, meta, lut_u8, frag_a[0], frag_a[1]);
  LoadLaneWordsAligned<kRateCode>(tile1_words, meta, w1);
  DecodeCptcInt8HalfFromWords<kRateCode>(w1, meta, lut_u8, frag_a[2], frag_a[3]);
}

template <int kRateCode>
__device__ __forceinline__ void DecodeCptcInt8PairUnaligned(const uint8_t* tile0_bytes, const uint8_t* tile1_bytes,
                                                            const LaneBitMeta<kRateCode>& meta, const uint32_t* lut_u8,
                                                            uint32_t (&frag_a)[4]) {
  uint32_t w0[LaneBitMeta<kRateCode>::kLoadWords];
  uint32_t w1[LaneBitMeta<kRateCode>::kLoadWords];
  LoadLaneWordsUnaligned<kRateCode>(tile0_bytes, meta, w0);
  DecodeCptcInt8HalfFromWords<kRateCode>(w0, meta, lut_u8, frag_a[0], frag_a[1]);
  LoadLaneWordsUnaligned<kRateCode>(tile1_bytes, meta, w1);
  DecodeCptcInt8HalfFromWords<kRateCode>(w1, meta, lut_u8, frag_a[2], frag_a[3]);
}

}  // namespace trellis
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
