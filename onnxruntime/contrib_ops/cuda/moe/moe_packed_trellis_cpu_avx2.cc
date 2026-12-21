// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// AVX2 + FMA + F16C body of the shared trellis helpers and EXL3 cold-expert MatBlock (see moe_packed_trellis_cpu.cc).
// Callers dispatch here only after a runtime CPU check; the instruction set is enabled per function (GCC/Clang) or for
// this file (/arch:AVX2 on MSVC), and the file includes no shared inline code.

#include "contrib_ops/cuda/moe/moe_packed_trellis_cpu.h"

#if (defined(_M_AMD64) && !defined(_M_ARM64EC)) || defined(__x86_64__)

#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#define MOE_PACKED_EXL3_POP_GCC_TARGET 1
#endif

#include <immintrin.h>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#define MOE_PACKED_EXL3_POP_CLANG_TARGET 1
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_trellis_cpu {

namespace {

constexpr int kMaxRows = 16;

inline __m256i ExtractStates8(const uint32_t* wext, const TilePositions& pos, int v) {
  const __m256i win = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(wext + pos.base[v])));
  const __m256i windows = _mm256_shuffle_epi8(
      win, _mm256_load_si256(reinterpret_cast<const __m256i*>(pos.byte_idx + 32 * v)));
  return _mm256_srlv_epi32(
      windows, _mm256_load_si256(reinterpret_cast<const __m256i*>(pos.shift + 8 * v)));
}

// mul1 values of 8 trellis states: fp16((1024 + bytesum(s * 0x83DCD12D)) * inv + bias). The product is an 11-bit by
// 11-bit integer multiple of 2^-18 and the bias a multiple of 2^-7, so the FMA is exact below 2^4 and cvtps_ph gives
// the same round-to-nearest-even fp16 as the scalar table.
inline __m256 Mul1(__m256i s, __m256i mult, __m256i ones8, __m256i ones16, __m256i c1024, __m256 inv, __m256 bias) {
  const __m256i p = _mm256_mullo_epi32(s, mult);
  const __m256i sum = _mm256_madd_epi16(_mm256_maddubs_epi16(p, ones8), ones16);
  const __m256 v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(sum, c1024)), inv, bias);
  return _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}

inline void Fwht128Avx2(__m256 (&v)[16]) {
  for (int i = 0; i < 16; ++i) {
    __m256 t = _mm256_permute_ps(v[i], 0xB1);
    v[i] = _mm256_blend_ps(_mm256_add_ps(v[i], t), _mm256_sub_ps(t, v[i]), 0xAA);
    t = _mm256_permute_ps(v[i], 0x4E);
    v[i] = _mm256_blend_ps(_mm256_add_ps(v[i], t), _mm256_sub_ps(t, v[i]), 0xCC);
    t = _mm256_permute2f128_ps(v[i], v[i], 0x01);
    v[i] = _mm256_blend_ps(_mm256_add_ps(v[i], t), _mm256_sub_ps(t, v[i]), 0xF0);
  }
  for (int h = 1; h < 16; h <<= 1) {
    for (int i = 0; i < 16; i += 2 * h) {
      for (int j = i; j < i + h; ++j) {
        const __m256 a = v[j], b = v[j + h];
        v[j] = _mm256_add_ps(a, b);
        v[j + h] = _mm256_sub_ps(a, b);
      }
    }
  }
}

}  // namespace

void TrellisBlockAvx2(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob, const float* xr,
                      int rows, float* y) {
  const int nw = pos.nw;
  const __m256i mult = _mm256_set1_epi32(static_cast<int>(0x83DCD12Du));
  const __m256i ones8 = _mm256_set1_epi8(1);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i c1024 = _mm256_set1_epi32(1024);
  const __m256 inv = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(0x1EEE))));
  const __m256 bias = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(0xC931))));

  // Position p = 8 * lane + j of a tile multiplies input 2 (lane % 4) + (j & 1) + 8 ((j >> 1) & 1) and adds to output
  // lane / 4 + 8 ((j >> 2) & 1). So vector `lane` of the decoded tile multiplies xc[lane % 4] and accumulates into
  // acc[t8][lane / 4], whose low and high halves are outputs lane / 4 and lane / 4 + 8 of the tile.
  alignas(32) __m256 acc[kMaxRows][8][8];
  alignas(32) __m256 xc[kMaxRows][4];
  alignas(32) __m256 vals[32];
  uint32_t wext[64 + 8];
  const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
  std::memset(acc, 0, sizeof(__m256) * 64 * static_cast<size_t>(rows));

  for (int kt = 0; kt < k / 16; ++kt) {
    for (int r = 0; r < rows; ++r) {
      const float* x = xr + static_cast<size_t>(r) * k + kt * 16;
      for (int c = 0; c < 4; ++c) {
        xc[r][c] = _mm256_setr_ps(x[2 * c], x[2 * c + 1], x[2 * c + 8], x[2 * c + 9], x[2 * c], x[2 * c + 1],
                                  x[2 * c + 8], x[2 * c + 9]);
      }
    }
    for (int t8 = 0; t8 < 8; ++t8) {
      const uint8_t* w = codes + (static_cast<int64_t>(kt) * n_tiles + ob * 8 + t8) * nw * sizeof(uint32_t);
      std::memcpy(wext, w, sizeof(uint32_t) * nw);
      std::memcpy(wext + nw, w, sizeof(uint32_t) * 8);
      for (int v = 0; v < 32; ++v) {
        const __m256i s = ExtractStates8(wext, pos, v);
        vals[v] = Mul1(_mm256_and_si256(s, mask16), mult, ones8, ones16, c1024, inv, bias);
      }
      for (int r = 0; r < rows; ++r) {
        __m256* a = acc[r][t8];
        for (int q = 0; q < 8; ++q) {
          __m256 aq = a[q];
          aq = _mm256_fmadd_ps(vals[4 * q + 0], xc[r][0], aq);
          aq = _mm256_fmadd_ps(vals[4 * q + 1], xc[r][1], aq);
          aq = _mm256_fmadd_ps(vals[4 * q + 2], xc[r][2], aq);
          aq = _mm256_fmadd_ps(vals[4 * q + 3], xc[r][3], aq);
          a[q] = aq;
        }
      }
    }
  }

  for (int r = 0; r < rows; ++r) {
    for (int t8 = 0; t8 < 8; ++t8) {
      float* out = y + static_cast<size_t>(r) * 128 + t8 * 16;
      for (int q = 0; q < 8; ++q) {
        alignas(32) float h[8];
        _mm256_store_ps(h, acc[r][t8][q]);
        out[q] = (h[0] + h[1]) + (h[2] + h[3]);
        out[q + 8] = (h[4] + h[5]) + (h[6] + h[7]);
      }
    }
  }
}

void RotateBlock128Avx2(const float* x, const uint8_t* suh, float scale, float* out) {
  __m256 v[16];
  for (int i = 0; i < 16; ++i) {
    const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(suh + 16 * i)));
    v[i] = _mm256_mul_ps(_mm256_loadu_ps(x + 8 * i), s);
  }
  Fwht128Avx2(v);
  const __m256 sc = _mm256_set1_ps(scale);
  for (int i = 0; i < 16; ++i) _mm256_storeu_ps(out + 8 * i, _mm256_mul_ps(v[i], sc));
}

void FinishBlock128Avx2(float* y, const uint8_t* svh, float scale) {
  __m256 v[16];
  for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(y + 8 * i);
  Fwht128Avx2(v);
  const __m256 sc = _mm256_set1_ps(scale);
  for (int i = 0; i < 16; ++i) {
    const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(svh + 16 * i)));
    _mm256_storeu_ps(y + 8 * i, _mm256_mul_ps(v[i], _mm256_mul_ps(sc, s)));
  }
}

float QuantizeBlock128Avx2(const float* x, int8_t* q, int* isum) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  __m256 m = _mm256_setzero_ps();
  __m256 nonfinite = _mm256_setzero_ps();
  for (int i = 0; i < 128; i += 8) {
    const __m256 ax = _mm256_and_ps(_mm256_loadu_ps(x + i), abs_mask);
    // max_ps drops a NaN in its first operand, so track non-finite inputs separately (NaN compares unordered).
    nonfinite = _mm256_or_ps(nonfinite, _mm256_cmp_ps(ax, inf, _CMP_NLT_UQ));
    m = _mm256_max_ps(m, ax);
  }
  if (_mm256_movemask_ps(nonfinite) != 0) {
    // As on CUDA: the block's codes are zero and its scale is NaN, so the non-finite value reaches the output.
    std::memset(q, 0, 128);
    *isum = 0;
    return std::numeric_limits<float>::quiet_NaN();
  }
  __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
  m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
  const float amax = _mm_cvtss_f32(m4);
  const float inv_scale = amax > 0.0f ? 127.0f / amax : 0.0f;
  const bool reciprocal_overflows = amax > 0.0f && !(inv_scale <= 3.402823466e+38f);
  const __m256 id = _mm256_set1_ps(inv_scale);
  const __m256 vamax = _mm256_set1_ps(amax);
  const __m256 v127 = _mm256_set1_ps(127.0f);
  const __m256i v127i = _mm256_set1_epi32(127);
  const __m256i vm128i = _mm256_set1_epi32(-128);
  auto quant8 = [&](const float* ptr) -> __m256i {
    const __m256 vx = _mm256_loadu_ps(ptr);
    const __m256 scaled =
        reciprocal_overflows ? _mm256_mul_ps(_mm256_div_ps(vx, vamax), v127) : _mm256_mul_ps(vx, id);
    return _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(scaled), v127i), vm128i);
  };
  __m256i s = _mm256_setzero_si256();
  for (int i = 0; i < 128; i += 32) {
    // cvtps rounds to nearest even under the default MXCSR, as std::nearbyint does.
    const __m256i a = quant8(x + i);
    const __m256i b = quant8(x + i + 8);
    const __m256i c = quant8(x + i + 16);
    const __m256i d = quant8(x + i + 24);
    s = _mm256_add_epi32(s, _mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d)));
    const __m256i ab = _mm256_packs_epi32(a, b);
    const __m256i cd = _mm256_packs_epi32(c, d);
    const __m256i p = _mm256_packs_epi16(ab, cd);
    // The dwords of p hold a0..3 b0..3 c0..3 d0..3 a4..7 b4..7 c4..7 d4..7 (packs works per 128-bit lane).
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + i),
                        _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
  }
  __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
  s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
  *isum = _mm_cvtsi128_si32(s4);
  return amax;
}

}  // namespace moe_packed_trellis_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#if defined(MOE_PACKED_EXL3_POP_CLANG_TARGET)
#pragma clang attribute pop
#undef MOE_PACKED_EXL3_POP_CLANG_TARGET
#endif

#if defined(MOE_PACKED_EXL3_POP_GCC_TARGET)
#pragma GCC pop_options
#undef MOE_PACKED_EXL3_POP_GCC_TARGET
#endif

#if defined(ORT_MOE_PACKED_EXL3_AVXVNNI)
#if defined(__GNUC__) || defined(__clang__)
#define MOE_PACKED_EXL3_VNNI_TARGET __attribute__((target("avx2,fma,f16c,avxvnni")))
#else
#define MOE_PACKED_EXL3_VNNI_TARGET
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_trellis_cpu {

// The states and accumulator lanes are those of TrellisBlockAvx2. vpdpbusd adds the 4 unsigned bytes of each state
// product times the input, replicated into the 4 signed bytes of its lane. The int32 sums of one 128-input block stay
// below 8 * 4 * 4 * 255 * 128 < 2^23, and each block's sums go to the fp32 accumulators with the block's scale.
MOE_PACKED_EXL3_VNNI_TARGET void TrellisBlockAvxVnni(const uint8_t* codes, const TilePositions& pos, int k,
                                                     int n_tiles, int ob, const int8_t* xq, const float* xscale,
                                                     const float* xsum, int rows, float* y) {
  const int nw = pos.nw;
  const int kblocks = k / 128;
  const __m256i mult = _mm256_set1_epi32(static_cast<int>(0x83DCD12Du));
  const float inv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(0x1EEE)));
  const float bias = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(0xC931)));
  alignas(32) __m256 accf[kMaxRows][8][8];
  alignas(32) __m256i acci[kMaxRows][8][8];
  alignas(32) __m256i xc[kMaxRows][4];
  alignas(32) __m256i vals[32];
  uint32_t wext[64 + 8];
  const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
  std::memset(accf, 0, sizeof(__m256) * 64 * static_cast<size_t>(rows));

  for (int kb = 0; kb < kblocks; ++kb) {
    std::memset(acci, 0, sizeof(__m256i) * 64 * static_cast<size_t>(rows));
    for (int kt = kb * 8; kt < kb * 8 + 8; ++kt) {
      for (int r = 0; r < rows; ++r) {
        const int8_t* x = xq + static_cast<size_t>(r) * k + kt * 16;
        int rep[16];
        for (int i = 0; i < 16; ++i) rep[i] = static_cast<int>(static_cast<uint8_t>(x[i]) * 0x01010101u);
        for (int c = 0; c < 4; ++c) {
          xc[r][c] = _mm256_setr_epi32(rep[2 * c], rep[2 * c + 1], rep[2 * c + 8], rep[2 * c + 9], rep[2 * c],
                                       rep[2 * c + 1], rep[2 * c + 8], rep[2 * c + 9]);
        }
      }
      for (int t8 = 0; t8 < 8; ++t8) {
        const uint8_t* w = codes + (static_cast<int64_t>(kt) * n_tiles + ob * 8 + t8) * nw * sizeof(uint32_t);
        std::memcpy(wext, w, sizeof(uint32_t) * nw);
        std::memcpy(wext + nw, w, sizeof(uint32_t) * 8);
        for (int v = 0; v < 32; ++v) {
          const __m256i s = ExtractStates8(wext, pos, v);
          vals[v] = _mm256_mullo_epi32(_mm256_and_si256(s, mask16), mult);
        }
        for (int r = 0; r < rows; ++r) {
          __m256i* a = acci[r][t8];
          for (int q = 0; q < 8; ++q) {
            __m256i aq = a[q];
            aq = _mm256_dpbusd_avx_epi32(aq, vals[4 * q + 0], xc[r][0]);
            aq = _mm256_dpbusd_avx_epi32(aq, vals[4 * q + 1], xc[r][1]);
            aq = _mm256_dpbusd_avx_epi32(aq, vals[4 * q + 2], xc[r][2]);
            aq = _mm256_dpbusd_avx_epi32(aq, vals[4 * q + 3], xc[r][3]);
            a[q] = aq;
          }
        }
      }
    }
    for (int r = 0; r < rows; ++r) {
      const __m256 sc = _mm256_set1_ps(inv * xscale[r * kblocks + kb]);
      __m256* af = &accf[r][0][0];
      const __m256i* ai = &acci[r][0][0];
      for (int i = 0; i < 64; ++i) af[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[i]), sc, af[i]);
    }
  }

  const float c = 1024.0f * inv + bias;
  for (int r = 0; r < rows; ++r) {
    const float off = c * xsum[r];
    for (int t8 = 0; t8 < 8; ++t8) {
      float* out = y + static_cast<size_t>(r) * 128 + t8 * 16;
      for (int q = 0; q < 8; ++q) {
        alignas(32) float h[8];
        _mm256_store_ps(h, accf[r][t8][q]);
        out[q] = (h[0] + h[1]) + (h[2] + h[3]) + off;
        out[q + 8] = (h[4] + h[5]) + (h[6] + h[7]) + off;
      }
    }
  }
}

}  // namespace moe_packed_trellis_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#undef MOE_PACKED_EXL3_VNNI_TARGET
#endif  // ORT_MOE_PACKED_EXL3_AVXVNNI

#endif  // x86-64
