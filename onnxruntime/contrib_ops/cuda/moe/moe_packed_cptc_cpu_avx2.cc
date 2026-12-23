// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// AVX2 + FMA + F16C (+ optional AVX-VNNI) body of the INT8-table CPTC cold-expert MatBlock
// (see moe_packed_trellis_cpu.cc). Callers dispatch here only after a runtime CPU check; the instruction set is
// enabled per function (GCC/Clang) or for this file (/arch:AVX2 on MSVC).

#include "contrib_ops/cuda/moe/moe_packed_trellis_cpu.h"

#if (defined(_M_AMD64) && !defined(_M_ARM64EC)) || defined(__x86_64__)

#include <cstdint>
#include <cstring>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#define MOE_PACKED_CPTC_POP_GCC_TARGET 1
#endif

#include <immintrin.h>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#define MOE_PACKED_CPTC_POP_CLANG_TARGET 1
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_trellis_cpu {

namespace {

constexpr int kMaxRows = 16;

alignas(32) constexpr int8_t kCptcDownAvx2[64] = {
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

inline __m256i ExtractStates8Cptc(const uint32_t* wext, const TilePositions& pos, int v) {
  const __m256i win = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(wext + pos.base[v])));
  const __m256i windows = _mm256_shuffle_epi8(
      win, _mm256_load_si256(reinterpret_cast<const __m256i*>(pos.byte_idx + 32 * v)));
  return _mm256_srlv_epi32(
      windows, _mm256_load_si256(reinterpret_cast<const __m256i*>(pos.shift + 8 * v)));
}

// Decode 32 16-bit CPTC states (two YMMs of 16 x u16) -> 32 signed int8 weights in one YMM via 16-bit vpmullw
// and an in-register 64-byte mirrored table lookup (4 x vpshufb + 3 x vpblendvb + vpsignb).
inline __m256i DecodeCptc32SignedAvx2(__m256i s_lo, __m256i s_hi, __m256i a0, __m256i a1,
                                      __m256i t0, __m256i t1, __m256i t2, __m256i t3,
                                      __m256i c63, __m256i c126, __m256i c1) {
  const __m256i i_lo = _mm256_add_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(s_lo, a0), 10),
                                        _mm256_srli_epi16(_mm256_mullo_epi16(s_lo, a1), 10));
  const __m256i i_hi = _mm256_add_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(s_hi, a0), 10),
                                        _mm256_srli_epi16(_mm256_mullo_epi16(s_hi, a1), 10));
  const __m256i idx8 = _mm256_packus_epi16(i_lo, i_hi);
  const __m256i gt63 = _mm256_cmpgt_epi8(idx8, c63);
  const __m256i folded = _mm256_blendv_epi8(idx8, _mm256_sub_epi8(c126, idx8), gt63);
  const __m256i r0 = _mm256_shuffle_epi8(t0, folded);
  const __m256i r1 = _mm256_shuffle_epi8(t1, folded);
  const __m256i r2 = _mm256_shuffle_epi8(t2, folded);
  const __m256i r3 = _mm256_shuffle_epi8(t3, folded);
  // folded in [0, 63]: bits 4 and 5 move cleanly to bit 7 of each byte with zero cross-byte interference at bit 7.
  const __m256i m4 = _mm256_slli_epi16(folded, 3);
  const __m256i m5 = _mm256_slli_epi16(folded, 2);
  const __m256i val = _mm256_blendv_epi8(_mm256_blendv_epi8(r0, r1, m4), _mm256_blendv_epi8(r2, r3, m4), m5);
  return _mm256_sign_epi8(val, _mm256_or_si256(gt63, c1));
}

inline int PackInput4I8Cptc(const int8_t* x, int c) {
  const uint32_t b0 = static_cast<uint8_t>(x[2 * c]);
  const uint32_t b1 = static_cast<uint8_t>(x[2 * c + 1]);
  const uint32_t b2 = static_cast<uint8_t>(x[2 * c + 8]);
  const uint32_t b3 = static_cast<uint8_t>(x[2 * c + 9]);
  return static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

}  // namespace

void CptcBlockAvx2(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob,
                   const int8_t* xq, const float* xscale, int rows, float* y) {
  const int nw = pos.nw;
  const int kblocks = k / 128;
  const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
  const __m256i a0 = _mm256_set1_epi16(static_cast<short>(0x9282u));
  const __m256i a1 = _mm256_set1_epi16(static_cast<short>(0xA981u));
  const __m256i t0 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kCptcDownAvx2 + 0)));
  const __m256i t1 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kCptcDownAvx2 + 16)));
  const __m256i t2 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kCptcDownAvx2 + 32)));
  const __m256i t3 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kCptcDownAvx2 + 48)));
  const __m256i c63 = _mm256_set1_epi8(63);
  const __m256i c126 = _mm256_set1_epi8(126);
  const __m256i c1 = _mm256_set1_epi8(1);
  const __m256i ones16 = _mm256_set1_epi16(1);

  // Each tile uses 2 YMM accumulators (no horizontal reduction needed):
  //   acc[r][t8][0] = [out 0..3, out 8..11], acc[r][t8][1] = [out 4..7, out 12..15].
  alignas(32) __m256 accf[kMaxRows][8][2];
  alignas(32) __m256i acci[kMaxRows][8][2];
  alignas(32) __m256i xc[kMaxRows][4];
  uint32_t wext[64 + 8];
  std::memset(accf, 0, sizeof(__m256) * 16 * static_cast<size_t>(rows));

  for (int kb = 0; kb < kblocks; ++kb) {
    std::memset(acci, 0, sizeof(__m256i) * 16 * static_cast<size_t>(rows));
    for (int kt = kb * 8; kt < kb * 8 + 8; ++kt) {
      for (int r = 0; r < rows; ++r) {
        const int8_t* x = xq + static_cast<size_t>(r) * k + kt * 16;
        for (int c = 0; c < 4; ++c) xc[r][c] = _mm256_set1_epi32(PackInput4I8Cptc(x, c));
      }
      for (int t8 = 0; t8 < 8; ++t8) {
        const uint8_t* w = codes + (static_cast<int64_t>(kt) * n_tiles + ob * 8 + t8) * nw * sizeof(uint32_t);
        std::memcpy(wext, w, sizeof(uint32_t) * nw);
        std::memcpy(wext + nw, w, sizeof(uint32_t) * 8);
        for (int c = 0; c < 4; ++c) {
          const __m256i s0 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 0 + c), mask16);
          const __m256i s1 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 4 + c), mask16);
          const __m256i s2 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 8 + c), mask16);
          const __m256i s3 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 12 + c), mask16);
          const __m256i w03 = DecodeCptc32SignedAvx2(_mm256_packus_epi32(s0, s1), _mm256_packus_epi32(s2, s3), a0, a1,
                                                     t0, t1, t2, t3, c63, c126, c1);
          const __m256i aw03 = _mm256_abs_epi8(w03);

          const __m256i s4 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 16 + c), mask16);
          const __m256i s5 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 20 + c), mask16);
          const __m256i s6 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 24 + c), mask16);
          const __m256i s7 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 28 + c), mask16);
          const __m256i w47 = DecodeCptc32SignedAvx2(_mm256_packus_epi32(s4, s5), _mm256_packus_epi32(s6, s7), a0, a1,
                                                     t0, t1, t2, t3, c63, c126, c1);
          const __m256i aw47 = _mm256_abs_epi8(w47);

          for (int r = 0; r < rows; ++r) {
            const __m256i xv = xc[r][c];
            // |w| <= 124 and |x| <= 127 => 2 * 124 * 127 = 31496 <= 32767 (exact, zero int16 saturation).
            const __m256i p03 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw03, _mm256_sign_epi8(xv, w03)), ones16);
            const __m256i p47 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw47, _mm256_sign_epi8(xv, w47)), ones16);
            acci[r][t8][0] = _mm256_add_epi32(acci[r][t8][0], p03);
            acci[r][t8][1] = _mm256_add_epi32(acci[r][t8][1], p47);
          }
        }
      }
    }
    for (int r = 0; r < rows; ++r) {
      const __m256 sc = _mm256_set1_ps(xscale[r * kblocks + kb] * 0.03125f);
      __m256* af = &accf[r][0][0];
      const __m256i* ai = &acci[r][0][0];
      for (int i = 0; i < 16; ++i) af[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[i]), sc, af[i]);
    }
  }

  for (int r = 0; r < rows; ++r) {
    for (int t8 = 0; t8 < 8; ++t8) {
      float* out = y + static_cast<size_t>(r) * 128 + t8 * 16;
      _mm_storeu_ps(out + 0, _mm256_castps256_ps128(accf[r][t8][0]));
      _mm_storeu_ps(out + 8, _mm256_extractf128_ps(accf[r][t8][0], 1));
      _mm_storeu_ps(out + 4, _mm256_castps256_ps128(accf[r][t8][1]));
      _mm_storeu_ps(out + 12, _mm256_extractf128_ps(accf[r][t8][1], 1));
    }
  }
}

}  // namespace moe_packed_trellis_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#if defined(MOE_PACKED_CPTC_POP_CLANG_TARGET)
#pragma clang attribute pop
#undef MOE_PACKED_CPTC_POP_CLANG_TARGET
#endif

#if defined(MOE_PACKED_CPTC_POP_GCC_TARGET)
#pragma GCC pop_options
#undef MOE_PACKED_CPTC_POP_GCC_TARGET
#endif

#if defined(ORT_MOE_PACKED_EXL3_AVXVNNI)
#if defined(__GNUC__) || defined(__clang__)
#define MOE_PACKED_CPTC_VNNI_TARGET __attribute__((target("avx2,fma,f16c,avxvnni")))
#else
#define MOE_PACKED_CPTC_VNNI_TARGET
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_trellis_cpu {

// 32-MAC AVX-VNNI CPTC block kernel: 16-bit vpmullw + in-register 64-byte mirrored table + vpdpbusd (4 weights/lane).
MOE_PACKED_CPTC_VNNI_TARGET void CptcBlockAvxVnni(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles,
                                                  int ob, const int8_t* xq, const float* xscale, const int32_t* xisum,
                                                  int rows, float* y) {
  const int nw = pos.nw;
  const int kblocks = k / 128;
  const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
  const __m256i a0 = _mm256_set1_epi16(static_cast<short>(0x9282u));
  const __m256i a1 = _mm256_set1_epi16(static_cast<short>(0xA981u));
  const __m256i t0 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kCptcDownAvx2 + 0)));
  const __m256i t1 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kCptcDownAvx2 + 16)));
  const __m256i t2 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kCptcDownAvx2 + 32)));
  const __m256i t3 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kCptcDownAvx2 + 48)));
  const __m256i c63 = _mm256_set1_epi8(63);
  const __m256i c126 = _mm256_set1_epi8(126);
  const __m256i c1 = _mm256_set1_epi8(1);
  const __m256i c80 = _mm256_set1_epi8(static_cast<char>(0x80u));

  alignas(32) __m256 accf[kMaxRows][8][2];
  alignas(32) __m256i acci[kMaxRows][8][2];
  alignas(32) __m256i xc[kMaxRows][4];
  uint32_t wext[64 + 8];
  std::memset(accf, 0, sizeof(__m256) * 16 * static_cast<size_t>(rows));

  for (int kb = 0; kb < kblocks; ++kb) {
    std::memset(acci, 0, sizeof(__m256i) * 16 * static_cast<size_t>(rows));
    for (int kt = kb * 8; kt < kb * 8 + 8; ++kt) {
      for (int r = 0; r < rows; ++r) {
        const int8_t* x = xq + static_cast<size_t>(r) * k + kt * 16;
        for (int c = 0; c < 4; ++c) xc[r][c] = _mm256_set1_epi32(PackInput4I8Cptc(x, c));
      }
      for (int t8 = 0; t8 < 8; ++t8) {
        const uint8_t* w = codes + (static_cast<int64_t>(kt) * n_tiles + ob * 8 + t8) * nw * sizeof(uint32_t);
        std::memcpy(wext, w, sizeof(uint32_t) * nw);
        std::memcpy(wext + nw, w, sizeof(uint32_t) * 8);
        for (int c = 0; c < 4; ++c) {
          const __m256i s0 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 0 + c), mask16);
          const __m256i s1 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 4 + c), mask16);
          const __m256i s2 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 8 + c), mask16);
          const __m256i s3 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 12 + c), mask16);
          const __m256i w03_u8 = _mm256_xor_si256(
              DecodeCptc32SignedAvx2(_mm256_packus_epi32(s0, s1), _mm256_packus_epi32(s2, s3), a0, a1, t0, t1, t2, t3,
                                     c63, c126, c1),
              c80);

          const __m256i s4 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 16 + c), mask16);
          const __m256i s5 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 20 + c), mask16);
          const __m256i s6 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 24 + c), mask16);
          const __m256i s7 = _mm256_and_si256(ExtractStates8Cptc(wext, pos, 28 + c), mask16);
          const __m256i w47_u8 = _mm256_xor_si256(
              DecodeCptc32SignedAvx2(_mm256_packus_epi32(s4, s5), _mm256_packus_epi32(s6, s7), a0, a1, t0, t1, t2, t3,
                                     c63, c126, c1),
              c80);

          for (int r = 0; r < rows; ++r) {
            const __m256i xv = xc[r][c];
            acci[r][t8][0] = _mm256_dpbusd_avx_epi32(acci[r][t8][0], w03_u8, xv);
            acci[r][t8][1] = _mm256_dpbusd_avx_epi32(acci[r][t8][1], w47_u8, xv);
          }
        }
      }
    }
    for (int r = 0; r < rows; ++r) {
      const __m256i off = _mm256_set1_epi32(xisum[r * kblocks + kb] * 128);
      const __m256 sc = _mm256_set1_ps(xscale[r * kblocks + kb] * 0.03125f);
      __m256* af = &accf[r][0][0];
      const __m256i* ai = &acci[r][0][0];
      for (int i = 0; i < 16; ++i) {
        af[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai[i], off)), sc, af[i]);
      }
    }
  }

  for (int r = 0; r < rows; ++r) {
    for (int t8 = 0; t8 < 8; ++t8) {
      float* out = y + static_cast<size_t>(r) * 128 + t8 * 16;
      _mm_storeu_ps(out + 0, _mm256_castps256_ps128(accf[r][t8][0]));
      _mm_storeu_ps(out + 8, _mm256_extractf128_ps(accf[r][t8][0], 1));
      _mm_storeu_ps(out + 4, _mm256_castps256_ps128(accf[r][t8][1]));
      _mm_storeu_ps(out + 12, _mm256_extractf128_ps(accf[r][t8][1], 1));
    }
  }
}

}  // namespace moe_packed_trellis_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#undef MOE_PACKED_CPTC_VNNI_TARGET
#endif  // ORT_MOE_PACKED_EXL3_AVXVNNI

#endif  // x86-64
