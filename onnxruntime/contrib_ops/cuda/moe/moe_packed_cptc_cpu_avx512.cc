// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// AVX-512F + BW + VL + DQ + VNNI body of the INT8-table CPTC cold-expert MatBlock (see moe_packed_trellis_cpu.cc).
// Uses 512-bit ZMMs (32 x 16-bit vpmullw, 64-byte in-register mirrored lookup, 64-MAC _mm512_dpbusd_epi32) with
// contiguous t8 tile order and a register-resident single-row fast path.
// Compiled in a dedicated translation unit (/arch:AVX512 on MSVC, target pragma on GCC/Clang). Callers dispatch here
// only after CpuHasAvx512Vnni() returns true.

#include "contrib_ops/cuda/moe/moe_packed_trellis_cpu.h"

#if (defined(_M_AMD64) && !defined(_M_ARM64EC)) || defined(__x86_64__)

#include <cstdint>
#include <cstring>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,bmi2,fma,f16c")
#define MOE_PACKED_CPTC_POP_AVX512_GCC_TARGET 1
#endif

#include <immintrin.h>

#if defined(__clang__)
#pragma clang attribute push( \
    __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,bmi2,fma,f16c"))), apply_to = function)
#define MOE_PACKED_CPTC_POP_AVX512_CLANG_TARGET 1
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_trellis_cpu {

namespace {

constexpr int kMaxRows = 16;

alignas(64) constexpr int8_t kCptcDownAvx512[64] = {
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

inline __m256i ExtractStates16Avx512(const uint32_t* wext, const TilePositions& pos, int g) {
  const __m128i wa = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wext + pos.base512_a[g]));
  const __m128i wb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wext + pos.base512_b[g]));
  const __m256i wab = _mm256_inserti128_si256(_mm256_castsi128_si256(wa), wb, 1);
  const __m512i win = _mm512_broadcast_i64x4(wab);
  const __m512i windows = _mm512_shuffle_epi8(
      win, _mm512_load_si512(reinterpret_cast<const void*>(pos.byte_idx512 + 64 * g)));
  const __m512i shifted = _mm512_srlv_epi32(
      windows, _mm512_load_si512(reinterpret_cast<const void*>(pos.shift512 + 16 * g)));
  return _mm512_cvtepi32_epi16(shifted);
}

inline __m512i Combine256To512(__m256i lo, __m256i hi) {
  return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

inline __m512i Broadcast128To512(const int8_t* ptr) {
  return _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(ptr)));
}

inline int PackInput4I8Avx512(const int8_t* x, int c) {
  const uint32_t b0 = static_cast<uint8_t>(x[2 * c]);
  const uint32_t b1 = static_cast<uint8_t>(x[2 * c + 1]);
  const uint32_t b2 = static_cast<uint8_t>(x[2 * c + 8]);
  const uint32_t b3 = static_cast<uint8_t>(x[2 * c + 9]);
  return static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Decode 64 16-bit CPTC states (two ZMMs of 32 x u16) -> 64 unsigned (w_i8 + 128) bytes in one ZMM for _mm512_dpbusd_epi32.
inline __m512i DecodeCptc64U8Avx512(__m512i s_lo, __m512i s_hi, __m512i a0, __m512i a1,
                                    __m512i t0, __m512i t1, __m512i t2, __m512i t3,
                                    __m512i c16, __m512i c32, __m512i c63, __m512i c126,
                                    __m512i c80, __m512i zero) {
  const __m512i i_lo = _mm512_add_epi16(_mm512_srli_epi16(_mm512_mullo_epi16(s_lo, a0), 10),
                                        _mm512_srli_epi16(_mm512_mullo_epi16(s_lo, a1), 10));
  const __m512i i_hi = _mm512_add_epi16(_mm512_srli_epi16(_mm512_mullo_epi16(s_hi, a0), 10),
                                        _mm512_srli_epi16(_mm512_mullo_epi16(s_hi, a1), 10));
  const __m512i idx8 = _mm512_packus_epi16(i_lo, i_hi);
  const __mmask64 gt63 = _mm512_cmpgt_epi8_mask(idx8, c63);
  const __m512i folded = _mm512_mask_sub_epi8(idx8, gt63, c126, idx8);
  const __m512i r0 = _mm512_shuffle_epi8(t0, folded);
  const __m512i r1 = _mm512_shuffle_epi8(t1, folded);
  const __m512i r2 = _mm512_shuffle_epi8(t2, folded);
  const __m512i r3 = _mm512_shuffle_epi8(t3, folded);
  const __mmask64 m4 = _mm512_test_epi8_mask(folded, c16);
  const __mmask64 m5 = _mm512_test_epi8_mask(folded, c32);
  const __m512i lo32 = _mm512_mask_mov_epi8(r0, m4, r1);
  const __m512i hi32 = _mm512_mask_mov_epi8(r2, m4, r3);
  const __m512i val = _mm512_mask_mov_epi8(lo32, m5, hi32);
  const __m512i w_i8 = _mm512_mask_sub_epi8(val, gt63, zero, val);
  return _mm512_xor_si512(w_i8, c80);
}

// Specialized zero-memcpy 4-bit (nw == 32) tile extractor: loads the entire 128-byte tile into 2 ZMMs once,
// computes Lo = (w[v-1] << 16) | (w[v] >> 16) and Hi = w[v], then extracts all 64 states per c with 4 vpermt2d +
// 4 constant-shift vpsrlvd + 4 vpmovdw (4.4x fewer extraction instructions than generic 256-bit extraction).
struct K4TileWordsAvx512 {
  __m512i lo0, hi0, lo1, hi1;
};

inline K4TileWordsAvx512 LoadK4TileAvx512(const uint8_t* w) {
  const __m512i hi0 = _mm512_loadu_si512(reinterpret_cast<const void*>(w));
  const __m512i hi1 = _mm512_loadu_si512(reinterpret_cast<const void*>(w + 64));
  const __m512i prev0 = _mm512_alignr_epi32(hi0, hi1, 15);
  const __m512i prev1 = _mm512_alignr_epi32(hi1, hi0, 15);
  const __m512i lo0 = _mm512_or_si512(_mm512_slli_epi32(prev0, 16), _mm512_srli_epi32(hi0, 16));
  const __m512i lo1 = _mm512_or_si512(_mm512_slli_epi32(prev1, 16), _mm512_srli_epi32(hi1, 16));
  return K4TileWordsAvx512{lo0, hi0, lo1, hi1};
}

// Precomputed 512-bit permutation index tables for K=4 extraction (zero runtime vector construction).
alignas(64) constexpr int32_t kK4Idx01[4][16] = {
    {0, 0, 0, 0, 4, 4, 4, 4, 16, 16, 16, 16, 20, 20, 20, 20},
    {1, 1, 1, 1, 5, 5, 5, 5, 17, 17, 17, 17, 21, 21, 21, 21},
    {2, 2, 2, 2, 6, 6, 6, 6, 18, 18, 18, 18, 22, 22, 22, 22},
    {3, 3, 3, 3, 7, 7, 7, 7, 19, 19, 19, 19, 23, 23, 23, 23},
};
alignas(64) constexpr int32_t kK4Idx23[4][16] = {
    {8, 8, 8, 8, 12, 12, 12, 12, 24, 24, 24, 24, 28, 28, 28, 28},
    {9, 9, 9, 9, 13, 13, 13, 13, 25, 25, 25, 25, 29, 29, 29, 29},
    {10, 10, 10, 10, 14, 14, 14, 14, 26, 26, 26, 26, 30, 30, 30, 30},
    {11, 11, 11, 11, 15, 15, 15, 15, 27, 27, 27, 27, 31, 31, 31, 31},
};

inline void ExtractK4States64Avx512(const K4TileWordsAvx512& tw, int c, __m512i sh, __m512i& s_lo, __m512i& s_hi) {
  const __m512i idx01 = _mm512_load_si512(reinterpret_cast<const void*>(kK4Idx01[c]));
  const __m512i idx23 = _mm512_load_si512(reinterpret_cast<const void*>(kK4Idx23[c]));
  const __m256i y01 = _mm512_cvtepi32_epi16(_mm512_srlv_epi32(_mm512_permutex2var_epi32(tw.lo0, idx01, tw.hi0), sh));
  const __m256i y45 = _mm512_cvtepi32_epi16(_mm512_srlv_epi32(_mm512_permutex2var_epi32(tw.lo1, idx01, tw.hi1), sh));
  const __m256i y23 = _mm512_cvtepi32_epi16(_mm512_srlv_epi32(_mm512_permutex2var_epi32(tw.lo0, idx23, tw.hi0), sh));
  const __m256i y67 = _mm512_cvtepi32_epi16(_mm512_srlv_epi32(_mm512_permutex2var_epi32(tw.lo1, idx23, tw.hi1), sh));
  s_lo = Combine256To512(y01, y45);
  s_hi = Combine256To512(y23, y67);
}

// Zero-memcpy 512-bit tile loader & extractor for all rates with nw <= 32 (K = 1, 2, 2.5, 3, 3.5, 4):
// W0/W1 hold w[0..nw-1], C0/C1 hold (w[i] << 16) | (w[(i+1)%nw] >> 16).
struct SmallTileWordsAvx512 {
  __m512i w0, w1, c0, c1;
};

inline SmallTileWordsAvx512 LoadSmallTileAvx512(const uint8_t* w, const TilePositions& pos) {
  const int nw = pos.nw;
  const __m512i nidx0 = _mm512_load_si512(reinterpret_cast<const void*>(pos.next_idx0));
  if (nw <= 16) {
    const __mmask16 m0 = (nw == 16) ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << nw) - 1u);
    const __m512i w0 = _mm512_maskz_loadu_epi32(m0, reinterpret_cast<const void*>(w));
    const __m512i wn0 = _mm512_permutexvar_epi32(nidx0, w0);
    const __m512i c0 = _mm512_or_si512(_mm512_slli_epi32(w0, 16), _mm512_srli_epi32(wn0, 16));
    return SmallTileWordsAvx512{w0, _mm512_setzero_si512(), c0, _mm512_setzero_si512()};
  }
  const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const void*>(w));
  const __mmask16 m1 = (nw == 32) ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << (nw - 16)) - 1u);
  const __m512i w1 = _mm512_maskz_loadu_epi32(m1, reinterpret_cast<const void*>(w + 64));
  const __m512i nidx1 = _mm512_load_si512(reinterpret_cast<const void*>(pos.next_idx1));
  const __m512i wn0 = _mm512_permutex2var_epi32(w0, nidx0, w1);
  const __m512i wn1 = _mm512_permutex2var_epi32(w0, nidx1, w1);
  const __m512i c0 = _mm512_or_si512(_mm512_slli_epi32(w0, 16), _mm512_srli_epi32(wn0, 16));
  const __m512i c1 = _mm512_or_si512(_mm512_slli_epi32(w1, 16), _mm512_srli_epi32(wn1, 16));
  return SmallTileWordsAvx512{w0, w1, c0, c1};
}

inline __m256i ExtractSmallTile16Avx512(const SmallTileWordsAvx512& tw, const TilePositions& pos, int g, bool nw_le_16) {
  const __m512i idx = _mm512_load_si512(reinterpret_cast<const void*>(pos.widx512 + 16 * g));
  const __m512i sh = _mm512_load_si512(reinterpret_cast<const void*>(pos.wshift512 + 16 * g));
  __m512i words;
  if (nw_le_16) {
    words = _mm512_permutex2var_epi32(tw.w0, idx, tw.c0);
  } else {
    const __m512i hw = _mm512_permutex2var_epi32(tw.w0, idx, tw.w1);
    const __mmask16 cm = static_cast<__mmask16>(pos.cross_mask512[g]);
    words = (cm == 0) ? hw : _mm512_mask_mov_epi32(hw, cm, _mm512_permutex2var_epi32(tw.c0, idx, tw.c1));
  }
  return _mm512_cvtepi32_epi16(_mm512_srlv_epi32(words, sh));
}

}  // namespace

void CptcBlockAvx512Vnni(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob,
                         const int8_t* xq, const float* xscale, const int32_t* xisum, int rows, float* y) {
  const int nw = pos.nw;
  const bool is_k4 = (nw == 32);
  const bool is_small = (!is_k4 && nw <= 32);
  const bool nw_le_16 = (nw <= 16);
  const int kblocks = k / 128;
  const __m512i a0 = _mm512_set1_epi16(static_cast<short>(0x9282u));
  const __m512i a1 = _mm512_set1_epi16(static_cast<short>(0xA981u));
  const __m512i t0 = Broadcast128To512(kCptcDownAvx512 + 0);
  const __m512i t1 = Broadcast128To512(kCptcDownAvx512 + 16);
  const __m512i t2 = Broadcast128To512(kCptcDownAvx512 + 32);
  const __m512i t3 = Broadcast128To512(kCptcDownAvx512 + 48);
  const __m512i c16 = _mm512_set1_epi8(16);
  const __m512i c32 = _mm512_set1_epi8(32);
  const __m512i c63 = _mm512_set1_epi8(63);
  const __m512i c126 = _mm512_set1_epi8(126);
  const __m512i c80 = _mm512_set1_epi8(static_cast<char>(0x80u));
  const __m512i zero = _mm512_setzero_si512();
  const __m512i sh_k4 = _mm512_setr_epi32(12, 8, 4, 0, 12, 8, 4, 0, 12, 8, 4, 0, 12, 8, 4, 0);

  uint32_t wext[64 + 8];

  // Single-row fast path: keeps contiguous t8 tile scan and holds all 8 ZMM tile accumulators directly.
  if (rows == 1) {
    __m512 accf[8];
    for (int t8 = 0; t8 < 8; ++t8) accf[t8] = _mm512_setzero_ps();
    for (int kb = 0; kb < kblocks; ++kb) {
      __m512i acci[8];
      for (int t8 = 0; t8 < 8; ++t8) acci[t8] = _mm512_setzero_si512();
      for (int kt = kb * 8; kt < kb * 8 + 8; ++kt) {
        const int8_t* x = xq + kt * 16;
        const __m512i xcs[4] = {
            _mm512_set1_epi32(PackInput4I8Avx512(x, 0)),
            _mm512_set1_epi32(PackInput4I8Avx512(x, 1)),
            _mm512_set1_epi32(PackInput4I8Avx512(x, 2)),
            _mm512_set1_epi32(PackInput4I8Avx512(x, 3)),
        };
        const uint8_t* row_base = codes + (static_cast<int64_t>(kt) * n_tiles + ob * 8) * nw * sizeof(uint32_t);
        if (is_k4) {
          for (int t8 = 0; t8 < 8; ++t8) {
            const K4TileWordsAvx512 tw = LoadK4TileAvx512(row_base + static_cast<size_t>(t8) * 128);
            __m512i a = acci[t8];
            for (int c = 0; c < 4; ++c) {
              __m512i s_lo, s_hi;
              ExtractK4States64Avx512(tw, c, sh_k4, s_lo, s_hi);
              const __m512i w_u8 = DecodeCptc64U8Avx512(s_lo, s_hi, a0, a1, t0, t1, t2, t3, c16, c32, c63, c126, c80, zero);
              a = _mm512_dpbusd_epi32(a, w_u8, xcs[c]);
            }
            acci[t8] = a;
          }
        } else if (is_small) {
          for (int t8 = 0; t8 < 8; ++t8) {
            const SmallTileWordsAvx512 tw =
                LoadSmallTileAvx512(row_base + static_cast<size_t>(t8) * nw * sizeof(uint32_t), pos);
            __m512i a = acci[t8];
            for (int c = 0; c < 4; ++c) {
              const __m512i s_lo = Combine256To512(ExtractSmallTile16Avx512(tw, pos, 4 * c + 0, nw_le_16),
                                                   ExtractSmallTile16Avx512(tw, pos, 4 * c + 1, nw_le_16));
              const __m512i s_hi = Combine256To512(ExtractSmallTile16Avx512(tw, pos, 4 * c + 2, nw_le_16),
                                                   ExtractSmallTile16Avx512(tw, pos, 4 * c + 3, nw_le_16));
              const __m512i w_u8 = DecodeCptc64U8Avx512(s_lo, s_hi, a0, a1, t0, t1, t2, t3, c16, c32, c63, c126, c80, zero);
              a = _mm512_dpbusd_epi32(a, w_u8, xcs[c]);
            }
            acci[t8] = a;
          }
        } else {
          for (int t8 = 0; t8 < 8; ++t8) {
            const uint8_t* w = row_base + static_cast<size_t>(t8) * nw * sizeof(uint32_t);
            std::memcpy(wext, w, sizeof(uint32_t) * nw);
            std::memcpy(wext + nw, w, sizeof(uint32_t) * 8);
            __m512i a = acci[t8];
            for (int c = 0; c < 4; ++c) {
              const __m512i s_lo = Combine256To512(ExtractStates16Avx512(wext, pos, 4 * c + 0),
                                                   ExtractStates16Avx512(wext, pos, 4 * c + 1));
              const __m512i s_hi = Combine256To512(ExtractStates16Avx512(wext, pos, 4 * c + 2),
                                                   ExtractStates16Avx512(wext, pos, 4 * c + 3));
              const __m512i w_u8 = DecodeCptc64U8Avx512(s_lo, s_hi, a0, a1, t0, t1, t2, t3, c16, c32, c63, c126, c80, zero);
              a = _mm512_dpbusd_epi32(a, w_u8, xcs[c]);
            }
            acci[t8] = a;
          }
        }
      }
      const __m512i off = _mm512_set1_epi32(xisum[kb] * 128);
      const __m512 sc = _mm512_set1_ps(xscale[kb] * 0.03125f);
      for (int t8 = 0; t8 < 8; ++t8) {
        accf[t8] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acci[t8], off)), sc, accf[t8]);
      }
    }
    for (int t8 = 0; t8 < 8; ++t8) {
      float* out = y + t8 * 16;
      const __m512 a = accf[t8];
      _mm_storeu_ps(out + 0, _mm512_castps512_ps128(a));
      _mm_storeu_ps(out + 8, _mm512_extractf32x4_ps(a, 1));
      _mm_storeu_ps(out + 4, _mm512_extractf32x4_ps(a, 2));
      _mm_storeu_ps(out + 12, _mm512_extractf32x4_ps(a, 3));
    }
    return;
  }

  alignas(64) __m512 accf[kMaxRows][8];
  alignas(64) __m512i acci[kMaxRows][8];
  alignas(64) __m512i xc[kMaxRows][4];
  std::memset(accf, 0, sizeof(__m512) * 8 * static_cast<size_t>(rows));

  for (int kb = 0; kb < kblocks; ++kb) {
    std::memset(acci, 0, sizeof(__m512i) * 8 * static_cast<size_t>(rows));
    for (int kt = kb * 8; kt < kb * 8 + 8; ++kt) {
      for (int r = 0; r < rows; ++r) {
        const int8_t* x = xq + static_cast<size_t>(r) * k + kt * 16;
        for (int c = 0; c < 4; ++c) xc[r][c] = _mm512_set1_epi32(PackInput4I8Avx512(x, c));
      }
      const uint8_t* row_base = codes + (static_cast<int64_t>(kt) * n_tiles + ob * 8) * nw * sizeof(uint32_t);
      if (is_k4) {
        for (int t8 = 0; t8 < 8; ++t8) {
          const K4TileWordsAvx512 tw = LoadK4TileAvx512(row_base + static_cast<size_t>(t8) * 128);
          for (int c = 0; c < 4; ++c) {
            __m512i s_lo, s_hi;
            ExtractK4States64Avx512(tw, c, sh_k4, s_lo, s_hi);
            const __m512i w_u8 = DecodeCptc64U8Avx512(s_lo, s_hi, a0, a1, t0, t1, t2, t3, c16, c32, c63, c126, c80, zero);
            for (int r = 0; r < rows; ++r) {
              acci[r][t8] = _mm512_dpbusd_epi32(acci[r][t8], w_u8, xc[r][c]);
            }
          }
        }
      } else if (is_small) {
        for (int t8 = 0; t8 < 8; ++t8) {
          const SmallTileWordsAvx512 tw =
              LoadSmallTileAvx512(row_base + static_cast<size_t>(t8) * nw * sizeof(uint32_t), pos);
          for (int c = 0; c < 4; ++c) {
            const __m512i s_lo = Combine256To512(ExtractSmallTile16Avx512(tw, pos, 4 * c + 0, nw_le_16),
                                                 ExtractSmallTile16Avx512(tw, pos, 4 * c + 1, nw_le_16));
            const __m512i s_hi = Combine256To512(ExtractSmallTile16Avx512(tw, pos, 4 * c + 2, nw_le_16),
                                                 ExtractSmallTile16Avx512(tw, pos, 4 * c + 3, nw_le_16));
            const __m512i w_u8 = DecodeCptc64U8Avx512(s_lo, s_hi, a0, a1, t0, t1, t2, t3, c16, c32, c63, c126, c80, zero);
            for (int r = 0; r < rows; ++r) {
              acci[r][t8] = _mm512_dpbusd_epi32(acci[r][t8], w_u8, xc[r][c]);
            }
          }
        }
      } else {
        for (int t8 = 0; t8 < 8; ++t8) {
          const uint8_t* w = row_base + static_cast<size_t>(t8) * nw * sizeof(uint32_t);
          std::memcpy(wext, w, sizeof(uint32_t) * nw);
          std::memcpy(wext + nw, w, sizeof(uint32_t) * 8);
          for (int c = 0; c < 4; ++c) {
            const __m512i s_lo = Combine256To512(ExtractStates16Avx512(wext, pos, 4 * c + 0),
                                                 ExtractStates16Avx512(wext, pos, 4 * c + 1));
            const __m512i s_hi = Combine256To512(ExtractStates16Avx512(wext, pos, 4 * c + 2),
                                                 ExtractStates16Avx512(wext, pos, 4 * c + 3));
            const __m512i w_u8 = DecodeCptc64U8Avx512(s_lo, s_hi, a0, a1, t0, t1, t2, t3, c16, c32, c63, c126, c80, zero);
            for (int r = 0; r < rows; ++r) {
              acci[r][t8] = _mm512_dpbusd_epi32(acci[r][t8], w_u8, xc[r][c]);
            }
          }
        }
      }
    }
    for (int r = 0; r < rows; ++r) {
      const __m512i off = _mm512_set1_epi32(xisum[r * kblocks + kb] * 128);
      const __m512 sc = _mm512_set1_ps(xscale[r * kblocks + kb] * 0.03125f);
      for (int t8 = 0; t8 < 8; ++t8) {
        accf[r][t8] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acci[r][t8], off)), sc, accf[r][t8]);
      }
    }
  }

  for (int r = 0; r < rows; ++r) {
    for (int t8 = 0; t8 < 8; ++t8) {
      float* out = y + static_cast<size_t>(r) * 128 + t8 * 16;
      const __m512 a = accf[r][t8];
      _mm_storeu_ps(out + 0, _mm512_castps512_ps128(a));
      _mm_storeu_ps(out + 8, _mm512_extractf32x4_ps(a, 1));
      _mm_storeu_ps(out + 4, _mm512_extractf32x4_ps(a, 2));
      _mm_storeu_ps(out + 12, _mm512_extractf32x4_ps(a, 3));
    }
  }
}

}  // namespace moe_packed_trellis_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#if defined(MOE_PACKED_CPTC_POP_AVX512_CLANG_TARGET)
#pragma clang attribute pop
#undef MOE_PACKED_CPTC_POP_AVX512_CLANG_TARGET
#endif

#if defined(MOE_PACKED_CPTC_POP_AVX512_GCC_TARGET)
#pragma GCC pop_options
#undef MOE_PACKED_CPTC_POP_AVX512_GCC_TARGET
#endif

#endif  // x86-64
