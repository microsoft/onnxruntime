// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// AVX2 + FMA + F16C GGUF cold-expert kernels for the MoEPacked CPU/GPU offload decode path.
//
// Callers dispatch here only after a runtime CPU check. The instruction set is enabled per function (GCC/Clang target
// pragmas, or /arch:AVX2 on MSVC for this file only), and everything except the entry points has internal linkage, so
// no AVX-encoded copy of a shared inline function can be chosen by the linker for baseline code.

#include "contrib_ops/cuda/moe/moe_packed_cpu.h"

#if ORT_MOE_PACKED_CPU_X86_64

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#define MOE_PACKED_POP_AVX2_GCC_TARGET 1
#endif

#include <immintrin.h>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#define MOE_PACKED_POP_AVX2_CLANG_TARGET 1
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define MOE_PACKED_AVX2_LAMBDA_INLINE [[msvc::forceinline]]
#elif defined(__GNUC__) || defined(__clang__)
#define MOE_PACKED_AVX2_LAMBDA_INLINE __attribute__((always_inline))
#else
#define MOE_PACKED_AVX2_LAMBDA_INLINE
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_cpu {
namespace {

using namespace onnxruntime::contrib::gguf_quant;

inline uint16_t LoadU16Le(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t LoadU32Le(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline float Fp16ToFloatFast(uint16_t bits) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(bits))));
}

inline float HorizontalSumAvx2(__m256 v) {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

struct SignXorLutAvx2 {
  alignas(32) uint32_t table[256][8];
  constexpr SignXorLutAvx2() : table{} {
    for (int s = 0; s < 256; ++s) {
      for (int j = 0; j < 8; ++j) {
        table[s][j] = (s & (1 << j)) ? 0x80000000u : 0u;
      }
    }
  }
};
static constexpr SignXorLutAvx2 kSignXorLutAvx2{};

inline __m256 SignXorAvx2(uint8_t signs) {
  return _mm256_load_ps(reinterpret_cast<const float*>(kSignXorLutAvx2.table[signs]));
}

inline __m256 FastExpAvx2(__m256 x) {
  x = _mm256_max_ps(_mm256_set1_ps(-87.33654475f), _mm256_min_ps(_mm256_set1_ps(88.72283905f), x));
  const __m256 inv_ln2 = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
  const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 r = _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, x));
  __m256 p = _mm256_set1_ps(1.38888889e-3f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0f * 1e-1f));
  p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  const __m256i ki = _mm256_cvtps_epi32(kf);
  const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
  return _mm256_mul_ps(p, pow2k);
}

inline __m256 FastSigmoidAvx2(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
  return _mm256_div_ps(one, _mm256_add_ps(one, FastExpAvx2(neg_x)));
}

inline __m256 FastTanhAvx2(__m256 x) {
  const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256 sign = _mm256_and_ps(x, sign_mask);
  const __m256 ax = _mm256_andnot_ps(sign_mask, x);
  // For |x| < 0.0625, x * (1 - x^2 / 3) avoids 1 - exp(-2 * |x|) catastrophic cancellation.
  const __m256 x2 = _mm256_mul_ps(x, x);
  const __m256 small_approx =
      _mm256_fnmadd_ps(_mm256_mul_ps(x, x2), _mm256_set1_ps(1.0f / 3.0f), x);
  const __m256 clamped_neg2ax =
      _mm256_max_ps(_mm256_set1_ps(-20.0f), _mm256_mul_ps(_mm256_set1_ps(-2.0f), ax));
  const __m256 e = FastExpAvx2(clamped_neg2ax);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 large_t = _mm256_or_ps(_mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e)), sign);
  const __m256 use_small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0625f), _CMP_LT_OQ);
  const __m256 res = _mm256_blendv_ps(large_t, small_approx, use_small);
  return _mm256_blendv_ps(res, x, is_nan);
}

inline __m256 RoundBf16Avx2(__m256 x) {
  const __m256i u = _mm256_castps_si256(x);
  const __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFFFF));
  const __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7F800000));
  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
  const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
  const __m256i rounded = _mm256_and_si256(_mm256_add_epi32(u, bias), _mm256_set1_epi32(static_cast<int>(0xFFFF0000u)));
  const __m256i qnan = _mm256_or_si256(_mm256_and_si256(u, _mm256_set1_epi32(static_cast<int>(0xFFFF0000u))),
                                       _mm256_set1_epi32(0x00400000));
  return _mm256_castsi256_ps(_mm256_blendv_epi8(rounded, qnan, is_nan));
}

struct Nvfp4HalfScaleLut {
  alignas(32) float values[256];
  constexpr Nvfp4HalfScaleLut() : values{} {
    for (int u = 0; u < 256; ++u) {
      if (u == 0 || u == 0x7F || (u & 0x7F) == 0x7F) {
        values[u] = 0.0f;
      } else {
        const int exp = (u >> 3) & 0xF;
        const int man = u & 0x7;
        float val = 0.0f;
        if (exp == 0) {
          val = static_cast<float>(man) * (1.0f / 512.0f);
        } else {
          float p2 = 1.0f;
          if (exp >= 7) {
            for (int e = 7; e < exp; ++e) p2 *= 2.0f;
          } else {
            for (int e = exp; e < 7; ++e) p2 *= 0.5f;
          }
          val = (1.0f + static_cast<float>(man) * 0.125f) * p2;
        }
        values[u] = ((u & 0x80) ? -val : val) * 0.5f;
      }
    }
  }
};
static constexpr Nvfp4HalfScaleLut kNvfp4HalfScaleLut{};

template <int RT>
bool GgufDotRowExtraAvx2Tpl(
    const uint8_t* down_row,
    int down_type,
    int K,
    const float* const* inter_rows,
    float* down_dots) {
  using namespace onnxruntime::contrib::gguf_quant;
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  const float* xr0 = inter_rows[0];
  const float* xr1 = (RT >= 2) ? inter_rows[1] : nullptr;

  auto fma8 = [&](__m256 w, int k_off) MOE_PACKED_AVX2_LAMBDA_INLINE {
    acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr0 + k_off), acc0);
    if constexpr (RT >= 2) {
      acc1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr1 + k_off), acc1);
    }
  };

  if (down_type == kGgmlTypeNVFP4) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_fp4)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const int nb = K / 64;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 36;
      const __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 4));
      const __m256i lo32 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw32, mask0f));
      const __m256i hi32 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask0f));
      const __m128i lo01 = _mm256_castsi256_si128(lo32);
      const __m128i hi01 = _mm256_castsi256_si128(hi32);
      const __m128i lo23 = _mm256_extracti128_si256(lo32, 1);
      const __m128i hi23 = _mm256_extracti128_si256(hi32, 1);
      auto step16 = [&](__m128i vlo8, __m128i vhi8, uint8_t sc_u8, int k_off) MOE_PACKED_AVX2_LAMBDA_INLINE {
        const __m256 vd = _mm256_set1_ps(kNvfp4HalfScaleLut.values[sc_u8]);
        const __m256 wlo = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo8)));
        const __m256 whi = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi8)));
        fma8(wlo, k_off + 0);
        fma8(whi, k_off + 8);
      };
      const int base = i * 64;
      step16(lo01, hi01, blk[0], base + 0);
      step16(_mm_srli_si128(lo01, 8), _mm_srli_si128(hi01, 8), blk[1], base + 16);
      step16(lo23, hi23, blk[2], base + 32);
      step16(_mm_srli_si128(lo23, 8), _mm_srli_si128(hi23, 8), blk[3], base + 48);
    }
  } else if (down_type == kGgmlTypeQ8_0) {
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 34;
      const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
      const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
      const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
      const int k_off = i * 32;
      fma8(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo))), k_off + 0);
      fma8(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)))), k_off + 8);
      fma8(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi))), k_off + 16);
      fma8(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)))), k_off + 24);
    }
  } else if (down_type == kGgmlTypeQ4_0) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i off8 = _mm_set1_epi8(8);
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 18;
      const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
      const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
      const __m128i v_lo = _mm_sub_epi8(_mm_and_si128(raw16, mask0f), off8);
      const __m128i v_hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f), off8);
      const int k_off = i * 32;
      fma8(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo))), k_off + 0);
      fma8(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8)))), k_off + 8);
      fma8(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi))), k_off + 16);
      fma8(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8)))), k_off + 24);
    }
  } else if (down_type == kGgmlTypeQ4_K) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 144;
      const float d = Fp16ToFloatFast(LoadU16Le(blk));
      const float min_v = Fp16ToFloatFast(LoadU16Le(blk + 2));
      const uint8_t* scales = blk + 4;
      const uint8_t* q = blk + 16;
      for (int j64 = 0; j64 < 4; ++j64) {
        uint8_t sc1, m1, sc2, m2;
        GetScaleMinK4Cpu(2 * j64 + 0, scales, sc1, m1);
        GetScaleMinK4Cpu(2 * j64 + 1, scales, sc2, m2);
        const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc1));
        const __m256 vm1 = _mm256_set1_ps(-min_v * static_cast<float>(m1));
        const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc2));
        const __m256 vm2 = _mm256_set1_ps(-min_v * static_cast<float>(m2));
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + j64 * 32 + 0));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + j64 * 32 + 16));
        const __m128i lo0 = _mm_and_si128(q0, mask0f);
        const __m128i lo1 = _mm_and_si128(q1, mask0f);
        const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(q0, 4), mask0f);
        const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(q1, 4), mask0f);
        const int k_off = i * 256 + j64 * 64;
        fma8(_mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), vm1), k_off + 0);
        fma8(_mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), vm1), k_off + 8);
        fma8(_mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), vm1), k_off + 16);
        fma8(_mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), vm1), k_off + 24);
        fma8(_mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), vm2), k_off + 32);
        fma8(_mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), vm2), k_off + 40);
        fma8(_mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), vm2), k_off + 48);
        fma8(_mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), vm2), k_off + 56);
      }
    }
  } else if (down_type == kGgmlTypeQ5_K) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i mask01 = _mm_set1_epi8(0x01);
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 176;
      const float d = Fp16ToFloatFast(LoadU16Le(blk));
      const float min_v = Fp16ToFloatFast(LoadU16Le(blk + 2));
      const uint8_t* scales = blk + 4;
      const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16));
      const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 32));
      const uint8_t* ql = blk + 48;
      for (int j64 = 0; j64 < 4; ++j64) {
        uint8_t sc1, m1, sc2, m2;
        GetScaleMinK4Cpu(2 * j64 + 0, scales, sc1, m1);
        GetScaleMinK4Cpu(2 * j64 + 1, scales, sc2, m2);
        const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc1));
        const __m256 vm1 = _mm256_set1_ps(-min_v * static_cast<float>(m1));
        const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(sc2));
        const __m256 vm2 = _mm256_set1_ps(-min_v * static_cast<float>(m2));
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + j64 * 32 + 0));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + j64 * 32 + 16));
        const int sh0 = 2 * j64;
        const int sh1 = 2 * j64 + 1;
        const __m128i lo0 = _mm_or_si128(_mm_and_si128(q0, mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, sh0), mask01), 4));
        const __m128i lo1 = _mm_or_si128(_mm_and_si128(q1, mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh1, sh0), mask01), 4));
        const __m128i hi0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q0, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, sh1), mask01), 4));
        const __m128i hi1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q1, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh1, sh1), mask01), 4));
        const int k_off = i * 256 + j64 * 64;
        fma8(_mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), vm1), k_off + 0);
        fma8(_mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), vm1), k_off + 8);
        fma8(_mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), vm1), k_off + 16);
        fma8(_mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), vm1), k_off + 24);
        fma8(_mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), vm2), k_off + 32);
        fma8(_mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), vm2), k_off + 40);
        fma8(_mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), vm2), k_off + 48);
        fma8(_mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), vm2), k_off + 56);
      }
    }
  } else if (down_type == kGgmlTypeQ3_K) {
    const __m128i mask03 = _mm_set1_epi8(0x03);
    const __m128i mask01 = _mm_set1_epi8(0x01);
    const __m128i off4 = _mm_set1_epi8(4);
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 110;
      const __m128i hm0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 0));
      const __m128i hm1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16));
      const uint8_t* q = blk + 32;
      const uint8_t* sc12 = blk + 96;
      const float d_all = Fp16ToFloatFast(LoadU16Le(blk + 108));
      for (int ib = 0; ib < 8; ++ib) {
        const int half128 = ib >> 2;
        const int shift = 2 * (ib & 3);
        const int is0 = 2 * ib + 0;
        const int is1 = 2 * ib + 1;
        const int us0 = ((is0 < 8) ? (sc12[is0] & 0xF) : (sc12[is0 - 8] >> 4)) |
                        (((sc12[8 + (is0 & 3)] >> (2 * (is0 >> 2))) & 3) << 4);
        const int us1 = ((is1 < 8) ? (sc12[is1] & 0xF) : (sc12[is1 - 8] >> 4)) |
                        (((sc12[8 + (is1 & 3)] >> (2 * (is1 >> 2))) & 3) << 4);
        const __m256 vdl0 = _mm256_set1_ps(d_all * static_cast<float>(us0 - 32));
        const __m256 vdl1 = _mm256_set1_ps(d_all * static_cast<float>(us1 - 32));
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + half128 * 32 + 0));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + half128 * 32 + 16));
        const __m128i s0 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(q0, shift), mask03),
                                                     _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hm0, ib), mask01), 2)),
                                        off4);
        const __m128i s1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(q1, shift), mask03),
                                                     _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hm1, ib), mask01), 2)),
                                        off4);
        const int k_off = i * 256 + ib * 32;
        fma8(_mm256_mul_ps(vdl0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s0))), k_off + 0);
        fma8(_mm256_mul_ps(vdl0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s0, 8)))), k_off + 8);
        fma8(_mm256_mul_ps(vdl1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s1))), k_off + 16);
        fma8(_mm256_mul_ps(vdl1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s1, 8)))), k_off + 24);
      }
    }
  } else if (down_type == kGgmlTypeQ6_K) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i mask03 = _mm_set1_epi8(0x03);
    const __m128i off32 = _mm_set1_epi8(32);
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 210;
      const float d = Fp16ToFloatFast(LoadU16Le(blk + 208));
      const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
      for (int h = 0; h < 2; ++h) {
        const uint8_t* ql = blk + h * 64;
        const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 128 + h * 32 + 0));
        const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 128 + h * 32 + 16));
        for (int g = 0; g < 4; ++g) {
          const int ql_off = (g & 1) * 32;
          const int ql_sh = (g >> 1) * 4;
          const int qh_sh = g * 2;
          const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + ql_off + 0));
          const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + ql_off + 16));
          const __m128i v0 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, ql_sh), mask0f),
                                                       _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, qh_sh), mask03), 4)),
                                          off32);
          const __m128i v1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, ql_sh), mask0f),
                                                       _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh1, qh_sh), mask03), 4)),
                                          off32);
          const __m256 vdl0 = _mm256_set1_ps(d * static_cast<float>(sc[h * 8 + 2 * g + 0]));
          const __m256 vdl1 = _mm256_set1_ps(d * static_cast<float>(sc[h * 8 + 2 * g + 1]));
          const int k_off = i * 256 + h * 128 + g * 32;
          fma8(_mm256_mul_ps(vdl0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0))), k_off + 0);
          fma8(_mm256_mul_ps(vdl0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8)))), k_off + 8);
          fma8(_mm256_mul_ps(vdl1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1))), k_off + 16);
          fma8(_mm256_mul_ps(vdl1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8)))), k_off + 24);
        }
      }
    }
  } else if (down_type == kGgmlTypeIQ3_S) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 110;
      const float d = Fp16ToFloatFast(LoadU16Le(blk));
      const uint8_t* qs = blk + 2;
      const uint8_t* qh = blk + 66;
      const uint8_t* signs = blk + 74;
      const uint8_t* sc4 = blk + 106;
      for (int ib = 0; ib < 8; ++ib) {
        const int sc_nib = (sc4[ib >> 1] >> (4 * (ib & 1))) & 0xF;
        const __m256 v_db = _mm256_set1_ps(d * static_cast<float>(1 + 2 * sc_nib));
        const int qh_b = static_cast<int>(qh[ib]);
        for (int l = 0; l < 4; ++l) {
          const uint64_t g64 =
              static_cast<uint64_t>(iq3s_grid[qs[8 * ib + 2 * l + 0] | ((qh_b << (8 - 2 * l)) & 256)]) |
              (static_cast<uint64_t>(iq3s_grid[qs[8 * ib + 2 * l + 1] | ((qh_b << (7 - 2 * l)) & 256)]) << 32);
          const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<int64_t>(g64))));
          const __m256 w = _mm256_mul_ps(v_db, _mm256_xor_ps(vf, SignXorAvx2(signs[4 * ib + l])));
          fma8(w, i * 256 + ib * 32 + l * 8);
        }
      }
    }
  } else if (down_type == kGgmlTypeIQ1_S) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 50;
      const float d = Fp16ToFloatFast(LoadU16Le(blk));
      const uint8_t* qs = blk + 2;
      const uint8_t* qh_bytes = blk + 34;
      for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh_ib = LoadU16Le(qh_bytes + 2 * ib);
        const __m256 v_dl = _mm256_set1_ps(d * static_cast<float>(2 * ((qh_ib >> 12) & 7) + 1));
        const __m256 v_delta = _mm256_set1_ps((qh_ib & 0x8000u) ? -1.125f : -0.875f);
        for (int l = 0; l < 4; ++l) {
          const uint32_t g32 = iq1s_grid_gpu[qs[4 * ib + l] | (((qh_ib >> (3 * l)) & 7) << 8)];
          const uint64_t g64 = static_cast<uint64_t>(g32 & 0x0f0f0f0fu) |
                               (static_cast<uint64_t>((g32 >> 4) & 0x0f0f0f0fu) << 32);
          const __m256 vf = _mm256_add_ps(
              _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<int64_t>(g64)))), v_delta);
          fma8(_mm256_mul_ps(v_dl, vf), i * 256 + ib * 32 + l * 8);
        }
      }
    }
  } else {
    return false;
  }
  down_dots[0] = HorizontalSumAvx2(acc0);
  if constexpr (RT >= 2) {
    down_dots[1] = HorizontalSumAvx2(acc1);
  }
  return true;
}

template <int RT>
ORT_MOE_PACKED_CPU_KERNEL void GgufDotRowAvx2Tpl(
    const uint8_t* down_row,
    int down_type,
    int K,
    const float* const* inter_rows,
    float* down_dots) {
  using namespace onnxruntime::contrib::gguf_quant;
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  const float* xr0 = inter_rows[0];
  const float* xr1 = (RT >= 2) ? inter_rows[1] : nullptr;

  if (down_type == kGgmlTypeIQ4_NL) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 18;
      const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
      const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
      const __m128i v_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw16, mask0f));
      const __m128i v_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f));
      const __m256 w0 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo)));
      const __m256 w1 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8))));
      const __m256 w2 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi)));
      const __m256 w3 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8))));
      const int k_off = i * 32;
      acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xr0 + k_off + 0), acc0);
      acc0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr0 + k_off + 8), acc0);
      acc0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr0 + k_off + 16), acc0);
      acc0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr0 + k_off + 24), acc0);
      if constexpr (RT >= 2) {
        acc1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xr1 + k_off + 0), acc1);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr1 + k_off + 8), acc1);
        acc1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr1 + k_off + 16), acc1);
        acc1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr1 + k_off + 24), acc1);
      }
    }
  } else if (down_type == kGgmlTypeQ2_0) {
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i mask3 = _mm256_set1_epi32(3);
    const __m256i ones = _mm256_set1_epi32(1);
    const int nb = K / 64;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 18;
      const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
      for (int w = 0; w < 8; ++w) {
        const uint16_t q16 = LoadU16Le(blk + 2 + w * 2);
        const __m256i qv = _mm256_sub_epi32(
            _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(q16), shifts), mask3), ones);
        const __m256 w_vec = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(qv));
        const int k_off = i * 64 + w * 8;
        acc0 = _mm256_fmadd_ps(w_vec, _mm256_loadu_ps(xr0 + k_off), acc0);
        if constexpr (RT >= 2) {
          acc1 = _mm256_fmadd_ps(w_vec, _mm256_loadu_ps(xr1 + k_off), acc1);
        }
      }
    }
  } else if (down_type == kGgmlTypeIQ2_S) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 82;
      const float d = Fp16ToFloatFast(LoadU16Le(blk)) * 0.25f;
      const uint8_t* qs = blk + 2;
      const uint8_t* signs = qs + 32;
      const uint8_t* qh = blk + 66;
      const uint8_t* scales = blk + 74;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0xF));
        const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4));
        const uint8_t qh_byte = qh[ib32];
        for (int l = 0; l < 4; ++l) {
          const __m256 v_dl = _mm256_set1_ps((l < 2) ? db0 : db1);
          const int idx = qs[l] | ((static_cast<int>(qh_byte) << (8 - 2 * l)) & 0x300);
          const __m128i g8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2s_grid + idx));
          const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
          const __m256 w = _mm256_mul_ps(v_dl, _mm256_xor_ps(vf, SignXorAvx2(signs[l])));
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr0 + k_off), acc0);
          if constexpr (RT >= 2) {
            acc1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr1 + k_off), acc1);
          }
        }
        qs += 4;
        signs += 4;
      }
    }
  } else if (down_type == kGgmlTypeIQ2_XXS) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 66;
      const float d = Fp16ToFloatFast(LoadU16Le(blk)) * 0.25f;
      const uint8_t* qs = blk + 2;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* aux8 = qs + 8 * ib32;
        const uint32_t aux32 = LoadU32Le(aux8 + 4);
        const __m256 v_db = _mm256_set1_ps(d * (0.5f + static_cast<float>(aux32 >> 28)));
        for (int l = 0; l < 4; ++l) {
          const __m128i g8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2xxs_grid + aux8[l]));
          const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
          const uint8_t s = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
          const __m256 w = _mm256_mul_ps(v_db, _mm256_xor_ps(vf, SignXorAvx2(s)));
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr0 + k_off), acc0);
          if constexpr (RT >= 2) {
            acc1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr1 + k_off), acc1);
          }
        }
      }
    }
  } else if (down_type == kGgmlTypeIQ2_XS) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 74;
      const float d = Fp16ToFloatFast(LoadU16Le(blk)) * 0.25f;
      const uint8_t* qs = blk + 2;
      const uint8_t* scales = blk + 66;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0xF));
        const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4));
        for (int l = 0; l < 4; ++l) {
          const uint16_t qval = LoadU16Le(qs + (4 * ib32 + l) * 2);
          const __m128i g8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2xs_grid + (qval & 511)));
          const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
          const __m256 v_dl = _mm256_set1_ps((l < 2) ? db0 : db1);
          const __m256 w = _mm256_mul_ps(v_dl, _mm256_xor_ps(vf, SignXorAvx2(ksigns_iq2xs[qval >> 9])));
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr0 + k_off), acc0);
          if constexpr (RT >= 2) {
            acc1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr1 + k_off), acc1);
          }
        }
      }
    }
  } else if (down_type == kGgmlTypeIQ3_XXS) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 98;
      const float d = Fp16ToFloatFast(LoadU16Le(blk)) * 0.5f;
      const uint8_t* qs = blk + 2;
      const uint8_t* scales_and_signs = qs + 64;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux32 = LoadU32Le(scales_and_signs + 4 * ib32);
        const __m256 v_db = _mm256_set1_ps(d * (0.5f + static_cast<float>(aux32 >> 28)));
        for (int l = 0; l < 4; ++l) {
          const uint64_t g64 = static_cast<uint64_t>(iq3xxs_grid[qs[2 * l + 0]]) |
                               (static_cast<uint64_t>(iq3xxs_grid[qs[2 * l + 1]]) << 32);
          const __m128i g8 = _mm_cvtsi64_si128(static_cast<int64_t>(g64));
          const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
          const uint8_t s = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
          const __m256 w = _mm256_mul_ps(v_db, _mm256_xor_ps(vf, SignXorAvx2(s)));
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr0 + k_off), acc0);
          if constexpr (RT >= 2) {
            acc1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xr1 + k_off), acc1);
          }
        }
        qs += 8;
      }
    }
  } else if (down_type == kGgmlTypeIQ4_XS) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 136;
      const float d = Fp16ToFloatFast(LoadU16Le(blk));
      const uint16_t scales_h = LoadU16Le(blk + 2);
      const uint8_t* scales_l = blk + 4;
      const uint8_t* qs = blk + 8;
      for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
        const __m256 vd = _mm256_set1_ps(d * static_cast<float>(ls - 32));
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + ib * 16));
        const __m128i v_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw16, mask0f));
        const __m128i v_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f));
        const __m256 w0 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo)));
        const __m256 w1 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8))));
        const __m256 w2 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi)));
        const __m256 w3 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8))));
        const int k_off = i * 256 + ib * 32;
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xr0 + k_off + 0), acc0);
        acc0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr0 + k_off + 8), acc0);
        acc0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr0 + k_off + 16), acc0);
        acc0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr0 + k_off + 24), acc0);
        if constexpr (RT >= 2) {
          acc1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xr1 + k_off + 0), acc1);
          acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr1 + k_off + 8), acc1);
          acc1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr1 + k_off + 16), acc1);
          acc1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr1 + k_off + 24), acc1);
        }
      }
    }
  } else if (down_type == kGgmlTypeQ5_0) {
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = down_row + i * 22;
      const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
      const uint32_t qh = LoadU32Le(blk + 2);
      const uint8_t* qs = blk + 6;
      alignas(32) float w32[32];
      for (int j = 0; j < 16; ++j) {
        const uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
        const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;
        w32[j] = static_cast<float>(((qs[j] & 0x0F) | xh_0) - 16);
        w32[j + 16] = static_cast<float>(((qs[j] >> 4) | xh_1) - 16);
      }
      const int k_off = i * 32;
      for (int s = 0; s < 32; s += 8) {
        const __m256 w_vec = _mm256_mul_ps(vd, _mm256_load_ps(w32 + s));
        acc0 = _mm256_fmadd_ps(w_vec, _mm256_loadu_ps(xr0 + k_off + s), acc0);
        if constexpr (RT >= 2) {
          acc1 = _mm256_fmadd_ps(w_vec, _mm256_loadu_ps(xr1 + k_off + s), acc1);
        }
      }
    }
  }
  down_dots[0] = HorizontalSumAvx2(acc0);
  if constexpr (RT >= 2) {
    down_dots[1] = HorizontalSumAvx2(acc1);
  }
}

template <int RT>
ORT_MOE_PACKED_CPU_KERNEL void GgufDualDotRowAvx2Tpl(
    const uint8_t* gate_row,
    const uint8_t* up_row,
    int gate_type,
    int K,
    const float* const* x_rows,
    float* gate_dots,
    float* up_dots) {
  using namespace onnxruntime::contrib::gguf_quant;
  __m256 ag0 = _mm256_setzero_ps();
  __m256 au0 = _mm256_setzero_ps();
  __m256 ag1 = _mm256_setzero_ps();
  __m256 au1 = _mm256_setzero_ps();
  const float* xr0 = x_rows[0];
  const float* xr1 = (RT >= 2) ? x_rows[1] : nullptr;
  const int nb = K / 256;

  if (gate_type == kGgmlTypeIQ2_S) {
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk_g = gate_row + i * 82;
      const uint8_t* blk_u = up_row + i * 82;
      const float d_g = Fp16ToFloatFast(LoadU16Le(blk_g)) * 0.25f;
      const float d_u = Fp16ToFloatFast(LoadU16Le(blk_u)) * 0.25f;
      const uint8_t* qs_g = blk_g + 2;
      const uint8_t* signs_g = qs_g + 32;
      const uint8_t* qh_g = blk_g + 66;
      const uint8_t* scales_g = blk_g + 74;
      const uint8_t* qs_u = blk_u + 2;
      const uint8_t* signs_u = qs_u + 32;
      const uint8_t* qh_u = blk_u + 66;
      const uint8_t* scales_u = blk_u + 74;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0_g = d_g * (0.5f + static_cast<float>(scales_g[ib32] & 0xF));
        const float db1_g = d_g * (0.5f + static_cast<float>(scales_g[ib32] >> 4));
        const float db0_u = d_u * (0.5f + static_cast<float>(scales_u[ib32] & 0xF));
        const float db1_u = d_u * (0.5f + static_cast<float>(scales_u[ib32] >> 4));
        const uint8_t qh_byte_g = qh_g[ib32];
        const uint8_t qh_byte_u = qh_u[ib32];
        for (int l = 0; l < 4; ++l) {
          const __m256 v_dl_g = _mm256_set1_ps((l < 2) ? db0_g : db1_g);
          const __m256 v_dl_u = _mm256_set1_ps((l < 2) ? db0_u : db1_u);
          const int idx_g = qs_g[l] | ((static_cast<int>(qh_byte_g) << (8 - 2 * l)) & 0x300);
          const int idx_u = qs_u[l] | ((static_cast<int>(qh_byte_u) << (8 - 2 * l)) & 0x300);
          const __m128i g8_g = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2s_grid + idx_g));
          const __m128i g8_u = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2s_grid + idx_u));
          const __m256 vf_g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8_g));
          const __m256 vf_u = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8_u));
          const __m256 wg = _mm256_mul_ps(v_dl_g, _mm256_xor_ps(vf_g, SignXorAvx2(signs_g[l])));
          const __m256 wu = _mm256_mul_ps(v_dl_u, _mm256_xor_ps(vf_u, SignXorAvx2(signs_u[l])));
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          const __m256 xv0 = _mm256_loadu_ps(xr0 + k_off);
          ag0 = _mm256_fmadd_ps(wg, xv0, ag0);
          au0 = _mm256_fmadd_ps(wu, xv0, au0);
          if constexpr (RT >= 2) {
            const __m256 xv1 = _mm256_loadu_ps(xr1 + k_off);
            ag1 = _mm256_fmadd_ps(wg, xv1, ag1);
            au1 = _mm256_fmadd_ps(wu, xv1, au1);
          }
        }
        qs_g += 4;
        signs_g += 4;
        qs_u += 4;
        signs_u += 4;
      }
    }
  } else if (gate_type == kGgmlTypeIQ2_XXS) {
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk_g = gate_row + i * 66;
      const uint8_t* blk_u = up_row + i * 66;
      const float d_g = Fp16ToFloatFast(LoadU16Le(blk_g)) * 0.25f;
      const float d_u = Fp16ToFloatFast(LoadU16Le(blk_u)) * 0.25f;
      const uint8_t* qs_g = blk_g + 2;
      const uint8_t* qs_u = blk_u + 2;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* aux8_g = qs_g + 8 * ib32;
        const uint8_t* aux8_u = qs_u + 8 * ib32;
        const uint32_t aux32_g = LoadU32Le(aux8_g + 4);
        const uint32_t aux32_u = LoadU32Le(aux8_u + 4);
        const __m256 v_db_g = _mm256_set1_ps(d_g * (0.5f + static_cast<float>(aux32_g >> 28)));
        const __m256 v_db_u = _mm256_set1_ps(d_u * (0.5f + static_cast<float>(aux32_u >> 28)));
        for (int l = 0; l < 4; ++l) {
          const __m128i g8_g = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2xxs_grid + aux8_g[l]));
          const __m128i g8_u = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2xxs_grid + aux8_u[l]));
          const __m256 vf_g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8_g));
          const __m256 vf_u = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8_u));
          const uint8_t sg = ksigns_iq2xs[(aux32_g >> (7 * l)) & 127];
          const uint8_t su = ksigns_iq2xs[(aux32_u >> (7 * l)) & 127];
          const __m256 wg = _mm256_mul_ps(v_db_g, _mm256_xor_ps(vf_g, SignXorAvx2(sg)));
          const __m256 wu = _mm256_mul_ps(v_db_u, _mm256_xor_ps(vf_u, SignXorAvx2(su)));
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          const __m256 xv0 = _mm256_loadu_ps(xr0 + k_off);
          ag0 = _mm256_fmadd_ps(wg, xv0, ag0);
          au0 = _mm256_fmadd_ps(wu, xv0, au0);
          if constexpr (RT >= 2) {
            const __m256 xv1 = _mm256_loadu_ps(xr1 + k_off);
            ag1 = _mm256_fmadd_ps(wg, xv1, ag1);
            au1 = _mm256_fmadd_ps(wu, xv1, au1);
          }
        }
      }
    }
  } else if (gate_type == kGgmlTypeIQ3_XXS) {
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk_g = gate_row + i * 98;
      const uint8_t* blk_u = up_row + i * 98;
      const float d_g = Fp16ToFloatFast(LoadU16Le(blk_g)) * 0.5f;
      const float d_u = Fp16ToFloatFast(LoadU16Le(blk_u)) * 0.5f;
      const uint8_t* qs_g = blk_g + 2;
      const uint8_t* sas_g = qs_g + 64;
      const uint8_t* qs_u = blk_u + 2;
      const uint8_t* sas_u = qs_u + 64;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux32_g = LoadU32Le(sas_g + 4 * ib32);
        const uint32_t aux32_u = LoadU32Le(sas_u + 4 * ib32);
        const __m256 v_db_g = _mm256_set1_ps(d_g * (0.5f + static_cast<float>(aux32_g >> 28)));
        const __m256 v_db_u = _mm256_set1_ps(d_u * (0.5f + static_cast<float>(aux32_u >> 28)));
        for (int l = 0; l < 4; ++l) {
          const uint64_t g64_g = static_cast<uint64_t>(iq3xxs_grid[qs_g[2 * l + 0]]) |
                                 (static_cast<uint64_t>(iq3xxs_grid[qs_g[2 * l + 1]]) << 32);
          const uint64_t g64_u = static_cast<uint64_t>(iq3xxs_grid[qs_u[2 * l + 0]]) |
                                 (static_cast<uint64_t>(iq3xxs_grid[qs_u[2 * l + 1]]) << 32);
          const __m128i g8_g = _mm_cvtsi64_si128(static_cast<int64_t>(g64_g));
          const __m128i g8_u = _mm_cvtsi64_si128(static_cast<int64_t>(g64_u));
          const __m256 vf_g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8_g));
          const __m256 vf_u = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8_u));
          const uint8_t sg = ksigns_iq2xs[(aux32_g >> (7 * l)) & 127];
          const uint8_t su = ksigns_iq2xs[(aux32_u >> (7 * l)) & 127];
          const __m256 wg = _mm256_mul_ps(v_db_g, _mm256_xor_ps(vf_g, SignXorAvx2(sg)));
          const __m256 wu = _mm256_mul_ps(v_db_u, _mm256_xor_ps(vf_u, SignXorAvx2(su)));
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          const __m256 xv0 = _mm256_loadu_ps(xr0 + k_off);
          ag0 = _mm256_fmadd_ps(wg, xv0, ag0);
          au0 = _mm256_fmadd_ps(wu, xv0, au0);
          if constexpr (RT >= 2) {
            const __m256 xv1 = _mm256_loadu_ps(xr1 + k_off);
            ag1 = _mm256_fmadd_ps(wg, xv1, ag1);
            au1 = _mm256_fmadd_ps(wu, xv1, au1);
          }
        }
        qs_g += 8;
        qs_u += 8;
      }
    }
  } else if (gate_type == kGgmlTypeIQ4_XS) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk_g = gate_row + i * 136;
      const uint8_t* blk_u = up_row + i * 136;
      const float d_g = Fp16ToFloatFast(LoadU16Le(blk_g));
      const float d_u = Fp16ToFloatFast(LoadU16Le(blk_u));
      const uint16_t scales_h_g = LoadU16Le(blk_g + 2);
      const uint16_t scales_h_u = LoadU16Le(blk_u + 2);
      const uint8_t* scales_l_g = blk_g + 4;
      const uint8_t* scales_l_u = blk_u + 4;
      const uint8_t* qs_g = blk_g + 8;
      const uint8_t* qs_u = blk_u + 8;
      for (int ib = 0; ib < 8; ++ib) {
        const int ls_g = ((scales_l_g[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h_g >> (2 * ib)) & 3) << 4);
        const int ls_u = ((scales_l_u[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h_u >> (2 * ib)) & 3) << 4);
        const __m256 vd_g = _mm256_set1_ps(d_g * static_cast<float>(ls_g - 32));
        const __m256 vd_u = _mm256_set1_ps(d_u * static_cast<float>(ls_u - 32));
        const __m128i raw16_g = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_g + ib * 16));
        const __m128i raw16_u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_u + ib * 16));
        const __m128i v_lo_g = _mm_shuffle_epi8(lut, _mm_and_si128(raw16_g, mask0f));
        const __m128i v_hi_g = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw16_g, 4), mask0f));
        const __m128i v_lo_u = _mm_shuffle_epi8(lut, _mm_and_si128(raw16_u, mask0f));
        const __m128i v_hi_u = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw16_u, 4), mask0f));
        const __m256 wg0 = _mm256_mul_ps(vd_g, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo_g)));
        const __m256 wg1 = _mm256_mul_ps(vd_g, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo_g, 8))));
        const __m256 wg2 = _mm256_mul_ps(vd_g, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi_g)));
        const __m256 wg3 = _mm256_mul_ps(vd_g, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi_g, 8))));
        const __m256 wu0 = _mm256_mul_ps(vd_u, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo_u)));
        const __m256 wu1 = _mm256_mul_ps(vd_u, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo_u, 8))));
        const __m256 wu2 = _mm256_mul_ps(vd_u, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi_u)));
        const __m256 wu3 = _mm256_mul_ps(vd_u, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi_u, 8))));
        const int k_off = i * 256 + ib * 32;
        const __m256 x0 = _mm256_loadu_ps(xr0 + k_off + 0);
        const __m256 x1 = _mm256_loadu_ps(xr0 + k_off + 8);
        const __m256 x2 = _mm256_loadu_ps(xr0 + k_off + 16);
        const __m256 x3 = _mm256_loadu_ps(xr0 + k_off + 24);
        ag0 = _mm256_fmadd_ps(wg0, x0, ag0);
        ag0 = _mm256_fmadd_ps(wg1, x1, ag0);
        ag0 = _mm256_fmadd_ps(wg2, x2, ag0);
        ag0 = _mm256_fmadd_ps(wg3, x3, ag0);
        au0 = _mm256_fmadd_ps(wu0, x0, au0);
        au0 = _mm256_fmadd_ps(wu1, x1, au0);
        au0 = _mm256_fmadd_ps(wu2, x2, au0);
        au0 = _mm256_fmadd_ps(wu3, x3, au0);
        if constexpr (RT >= 2) {
          const __m256 y0 = _mm256_loadu_ps(xr1 + k_off + 0);
          const __m256 y1 = _mm256_loadu_ps(xr1 + k_off + 8);
          const __m256 y2 = _mm256_loadu_ps(xr1 + k_off + 16);
          const __m256 y3 = _mm256_loadu_ps(xr1 + k_off + 24);
          ag1 = _mm256_fmadd_ps(wg0, y0, ag1);
          ag1 = _mm256_fmadd_ps(wg1, y1, ag1);
          ag1 = _mm256_fmadd_ps(wg2, y2, ag1);
          ag1 = _mm256_fmadd_ps(wg3, y3, ag1);
          au1 = _mm256_fmadd_ps(wu0, y0, au1);
          au1 = _mm256_fmadd_ps(wu1, y1, au1);
          au1 = _mm256_fmadd_ps(wu2, y2, au1);
          au1 = _mm256_fmadd_ps(wu3, y3, au1);
        }
      }
    }
  } else {
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk_g = gate_row + i * 74;
      const uint8_t* blk_u = up_row + i * 74;
      const float d_g = Fp16ToFloatFast(LoadU16Le(blk_g)) * 0.25f;
      const float d_u = Fp16ToFloatFast(LoadU16Le(blk_u)) * 0.25f;
      const uint8_t* qs_g = blk_g + 2;
      const uint8_t* scales_g = blk_g + 66;
      const uint8_t* qs_u = blk_u + 2;
      const uint8_t* scales_u = blk_u + 66;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0_g = d_g * (0.5f + static_cast<float>(scales_g[ib32] & 0xF));
        const float db1_g = d_g * (0.5f + static_cast<float>(scales_g[ib32] >> 4));
        const float db0_u = d_u * (0.5f + static_cast<float>(scales_u[ib32] & 0xF));
        const float db1_u = d_u * (0.5f + static_cast<float>(scales_u[ib32] >> 4));
        for (int l = 0; l < 4; ++l) {
          const uint16_t qg = LoadU16Le(qs_g + (4 * ib32 + l) * 2);
          const uint16_t qu = LoadU16Le(qs_u + (4 * ib32 + l) * 2);
          const __m128i g8_g = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2xs_grid + (qg & 511)));
          const __m128i g8_u = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2xs_grid + (qu & 511)));
          const __m256 vf_g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8_g));
          const __m256 vf_u = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8_u));
          const __m256 v_dl_g = _mm256_set1_ps((l < 2) ? db0_g : db1_g);
          const __m256 v_dl_u = _mm256_set1_ps((l < 2) ? db0_u : db1_u);
          const __m256 wg = _mm256_mul_ps(v_dl_g, _mm256_xor_ps(vf_g, SignXorAvx2(ksigns_iq2xs[qg >> 9])));
          const __m256 wu = _mm256_mul_ps(v_dl_u, _mm256_xor_ps(vf_u, SignXorAvx2(ksigns_iq2xs[qu >> 9])));
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          const __m256 xv0 = _mm256_loadu_ps(xr0 + k_off);
          ag0 = _mm256_fmadd_ps(wg, xv0, ag0);
          au0 = _mm256_fmadd_ps(wu, xv0, au0);
          if constexpr (RT >= 2) {
            const __m256 xv1 = _mm256_loadu_ps(xr1 + k_off);
            ag1 = _mm256_fmadd_ps(wg, xv1, ag1);
            au1 = _mm256_fmadd_ps(wu, xv1, au1);
          }
        }
      }
    }
  }
  gate_dots[0] = HorizontalSumAvx2(ag0);
  up_dots[0] = HorizontalSumAvx2(au0);
  if constexpr (RT >= 2) {
    gate_dots[1] = HorizontalSumAvx2(ag1);
    up_dots[1] = HorizontalSumAvx2(au1);
  }
}

template <int RT>
ORT_MOE_PACKED_CPU_KERNEL void GgufDualDot2ChAvx2Tpl(
    const uint8_t* gate_row0,
    const uint8_t* up_row0,
    const uint8_t* gate_row1,
    const uint8_t* up_row1,
    int gate_type,
    int K,
    const float* const* x_rows,
    float* gate_dots0,
    float* up_dots0,
    float* gate_dots1,
    float* up_dots1) {
  using namespace onnxruntime::contrib::gguf_quant;
  const int nb = K / 256;
  const float* xr0 = x_rows[0];
  const float* xr1 = (RT >= 2) ? x_rows[1] : nullptr;
  __m256 ag0_0 = _mm256_setzero_ps();
  __m256 au0_0 = _mm256_setzero_ps();
  __m256 ag1_0 = _mm256_setzero_ps();
  __m256 au1_0 = _mm256_setzero_ps();
  __m256 ag0_1 = _mm256_setzero_ps();
  __m256 au0_1 = _mm256_setzero_ps();
  __m256 ag1_1 = _mm256_setzero_ps();
  __m256 au1_1 = _mm256_setzero_ps();

  if (gate_type == kGgmlTypeIQ2_S) {
    for (int i = 0; i < nb; ++i) {
      const uint8_t* bg0 = gate_row0 + i * 82;
      const uint8_t* bu0 = up_row0 + i * 82;
      const uint8_t* bg1 = gate_row1 + i * 82;
      const uint8_t* bu1 = up_row1 + i * 82;
      const float dg0 = Fp16ToFloatFast(LoadU16Le(bg0)) * 0.25f;
      const float du0 = Fp16ToFloatFast(LoadU16Le(bu0)) * 0.25f;
      const float dg1 = Fp16ToFloatFast(LoadU16Le(bg1)) * 0.25f;
      const float du1 = Fp16ToFloatFast(LoadU16Le(bu1)) * 0.25f;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0_g0 = dg0 * (0.5f + static_cast<float>(bg0[74 + ib32] & 0xF));
        const float db1_g0 = dg0 * (0.5f + static_cast<float>(bg0[74 + ib32] >> 4));
        const float db0_u0 = du0 * (0.5f + static_cast<float>(bu0[74 + ib32] & 0xF));
        const float db1_u0 = du0 * (0.5f + static_cast<float>(bu0[74 + ib32] >> 4));
        const float db0_g1 = dg1 * (0.5f + static_cast<float>(bg1[74 + ib32] & 0xF));
        const float db1_g1 = dg1 * (0.5f + static_cast<float>(bg1[74 + ib32] >> 4));
        const float db0_u1 = du1 * (0.5f + static_cast<float>(bu1[74 + ib32] & 0xF));
        const float db1_u1 = du1 * (0.5f + static_cast<float>(bu1[74 + ib32] >> 4));
        const uint8_t qhg0 = bg0[66 + ib32];
        const uint8_t qhu0 = bu0[66 + ib32];
        const uint8_t qhg1 = bg1[66 + ib32];
        const uint8_t qhu1 = bu1[66 + ib32];
        const int q_off = 2 + ib32 * 4;
        const int s_off = 34 + ib32 * 4;
        for (int l = 0; l < 4; ++l) {
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          const __m256 xv0 = _mm256_loadu_ps(xr0 + k_off);
          __m256 xv1;
          if constexpr (RT >= 2) xv1 = _mm256_loadu_ps(xr1 + k_off);
          auto fma_iq2s = [&](const uint8_t* blk, uint8_t qh_b, float db, __m256& a0, __m256& a1) {
            const int idx = blk[q_off + l] | ((static_cast<int>(qh_b) << (8 - 2 * l)) & 0x300);
            const __m128i g8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2s_grid + idx));
            const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
            const __m256 w = _mm256_mul_ps(_mm256_set1_ps(db), _mm256_xor_ps(vf, SignXorAvx2(blk[s_off + l])));
            a0 = _mm256_fmadd_ps(w, xv0, a0);
            if constexpr (RT >= 2) a1 = _mm256_fmadd_ps(w, xv1, a1);
          };
          fma_iq2s(bg0, qhg0, (l < 2) ? db0_g0 : db1_g0, ag0_0, ag0_1);
          fma_iq2s(bu0, qhu0, (l < 2) ? db0_u0 : db1_u0, au0_0, au0_1);
          fma_iq2s(bg1, qhg1, (l < 2) ? db0_g1 : db1_g1, ag1_0, ag1_1);
          fma_iq2s(bu1, qhu1, (l < 2) ? db0_u1 : db1_u1, au1_0, au1_1);
        }
      }
    }
  } else if (gate_type == kGgmlTypeIQ2_XXS) {
    for (int i = 0; i < nb; ++i) {
      const uint8_t* bg0 = gate_row0 + i * 66;
      const uint8_t* bu0 = up_row0 + i * 66;
      const uint8_t* bg1 = gate_row1 + i * 66;
      const uint8_t* bu1 = up_row1 + i * 66;
      const float dg0 = Fp16ToFloatFast(LoadU16Le(bg0)) * 0.25f;
      const float du0 = Fp16ToFloatFast(LoadU16Le(bu0)) * 0.25f;
      const float dg1 = Fp16ToFloatFast(LoadU16Le(bg1)) * 0.25f;
      const float du1 = Fp16ToFloatFast(LoadU16Le(bu1)) * 0.25f;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const int a_off = 2 + 8 * ib32;
        const uint32_t aux_g0 = LoadU32Le(bg0 + a_off + 4);
        const uint32_t aux_u0 = LoadU32Le(bu0 + a_off + 4);
        const uint32_t aux_g1 = LoadU32Le(bg1 + a_off + 4);
        const uint32_t aux_u1 = LoadU32Le(bu1 + a_off + 4);
        const __m256 vdb_g0 = _mm256_set1_ps(dg0 * (0.5f + static_cast<float>(aux_g0 >> 28)));
        const __m256 vdb_u0 = _mm256_set1_ps(du0 * (0.5f + static_cast<float>(aux_u0 >> 28)));
        const __m256 vdb_g1 = _mm256_set1_ps(dg1 * (0.5f + static_cast<float>(aux_g1 >> 28)));
        const __m256 vdb_u1 = _mm256_set1_ps(du1 * (0.5f + static_cast<float>(aux_u1 >> 28)));
        for (int l = 0; l < 4; ++l) {
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          const __m256 xv0 = _mm256_loadu_ps(xr0 + k_off);
          __m256 xv1;
          if constexpr (RT >= 2) xv1 = _mm256_loadu_ps(xr1 + k_off);
          auto fma_iq2xxs = [&](const uint8_t* blk, uint32_t aux32, __m256 v_db, __m256& a0, __m256& a1) {
            const __m128i g8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(iq2xxs_grid + blk[a_off + l]));
            const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
            const uint8_t s = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            const __m256 w = _mm256_mul_ps(v_db, _mm256_xor_ps(vf, SignXorAvx2(s)));
            a0 = _mm256_fmadd_ps(w, xv0, a0);
            if constexpr (RT >= 2) a1 = _mm256_fmadd_ps(w, xv1, a1);
          };
          fma_iq2xxs(bg0, aux_g0, vdb_g0, ag0_0, ag0_1);
          fma_iq2xxs(bu0, aux_u0, vdb_u0, au0_0, au0_1);
          fma_iq2xxs(bg1, aux_g1, vdb_g1, ag1_0, ag1_1);
          fma_iq2xxs(bu1, aux_u1, vdb_u1, au1_0, au1_1);
        }
      }
    }
  } else if (gate_type == kGgmlTypeNVFP4) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_fp4)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const int nb64 = K / 64;
    for (int i = 0; i < nb64; ++i) {
      const int base = i * 64;
      __m256 x0[8], x1[8];
      for (int s = 0; s < 8; ++s) {
        x0[s] = _mm256_loadu_ps(xr0 + base + s * 8);
        if constexpr (RT >= 2) x1[s] = _mm256_loadu_ps(xr1 + base + s * 8);
      }
      auto fma_nvfp4_64 = [&](const uint8_t* blk, __m256& a0, __m256& a1) MOE_PACKED_AVX2_LAMBDA_INLINE {
        const __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 4));
        const __m256i lo32 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw32, mask0f));
        const __m256i hi32 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask0f));
        const __m128i lo01 = _mm256_castsi256_si128(lo32);
        const __m128i hi01 = _mm256_castsi256_si128(hi32);
        const __m128i lo23 = _mm256_extracti128_si256(lo32, 1);
        const __m128i hi23 = _mm256_extracti128_si256(hi32, 1);
        auto grp = [&](__m128i vlo8, __m128i vhi8, uint8_t sc_u8, int g2) MOE_PACKED_AVX2_LAMBDA_INLINE {
          const __m256 vd = _mm256_set1_ps(kNvfp4HalfScaleLut.values[sc_u8]);
          const __m256 wlo = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo8)));
          const __m256 whi = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi8)));
          a0 = _mm256_fmadd_ps(wlo, x0[g2], _mm256_fmadd_ps(whi, x0[g2 + 1], a0));
          if constexpr (RT >= 2) {
            a1 = _mm256_fmadd_ps(wlo, x1[g2], _mm256_fmadd_ps(whi, x1[g2 + 1], a1));
          }
        };
        grp(lo01, hi01, blk[0], 0);
        grp(_mm_srli_si128(lo01, 8), _mm_srli_si128(hi01, 8), blk[1], 2);
        grp(lo23, hi23, blk[2], 4);
        grp(_mm_srli_si128(lo23, 8), _mm_srli_si128(hi23, 8), blk[3], 6);
      };
      fma_nvfp4_64(gate_row0 + i * 36, ag0_0, ag0_1);
      fma_nvfp4_64(up_row0 + i * 36, au0_0, au0_1);
      fma_nvfp4_64(gate_row1 + i * 36, ag1_0, ag1_1);
      fma_nvfp4_64(up_row1 + i * 36, au1_0, au1_1);
    }
  } else if (gate_type == kGgmlTypeIQ4_XS) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (int i = 0; i < nb; ++i) {
      const uint8_t* bg0 = gate_row0 + i * 136;
      const uint8_t* bu0 = up_row0 + i * 136;
      const uint8_t* bg1 = gate_row1 + i * 136;
      const uint8_t* bu1 = up_row1 + i * 136;
      const float dg0 = Fp16ToFloatFast(LoadU16Le(bg0));
      const float du0 = Fp16ToFloatFast(LoadU16Le(bu0));
      const float dg1 = Fp16ToFloatFast(LoadU16Le(bg1));
      const float du1 = Fp16ToFloatFast(LoadU16Le(bu1));
      const uint16_t sh_g0 = LoadU16Le(bg0 + 2), sh_u0 = LoadU16Le(bu0 + 2);
      const uint16_t sh_g1 = LoadU16Le(bg1 + 2), sh_u1 = LoadU16Le(bu1 + 2);
      for (int ib = 0; ib < 8; ++ib) {
        const int k_off = i * 256 + ib * 32;
        const __m256 x0 = _mm256_loadu_ps(xr0 + k_off + 0), x1 = _mm256_loadu_ps(xr0 + k_off + 8);
        const __m256 x2 = _mm256_loadu_ps(xr0 + k_off + 16), x3 = _mm256_loadu_ps(xr0 + k_off + 24);
        __m256 y0, y1, y2, y3;
        if constexpr (RT >= 2) {
          y0 = _mm256_loadu_ps(xr1 + k_off + 0);
          y1 = _mm256_loadu_ps(xr1 + k_off + 8);
          y2 = _mm256_loadu_ps(xr1 + k_off + 16);
          y3 = _mm256_loadu_ps(xr1 + k_off + 24);
        }
        auto fma_iq4xs = [&](const uint8_t* blk, float d, uint16_t sh, __m256& a0, __m256& a1) MOE_PACKED_AVX2_LAMBDA_INLINE {
          const int ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
          const __m256 vd = _mm256_set1_ps(d * static_cast<float>(ls - 32));
          const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + ib * 16));
          const __m128i v_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw16, mask0f));
          const __m128i v_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f));
          const __m256 w0 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo)));
          const __m256 w1 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8))));
          const __m256 w2 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi)));
          const __m256 w3 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8))));
          a0 = _mm256_fmadd_ps(w0, x0, _mm256_fmadd_ps(w1, x1, _mm256_fmadd_ps(w2, x2, _mm256_fmadd_ps(w3, x3, a0))));
          if constexpr (RT >= 2) {
            a1 = _mm256_fmadd_ps(w0, y0, _mm256_fmadd_ps(w1, y1, _mm256_fmadd_ps(w2, y2, _mm256_fmadd_ps(w3, y3, a1))));
          }
        };
        fma_iq4xs(bg0, dg0, sh_g0, ag0_0, ag0_1);
        fma_iq4xs(bu0, du0, sh_u0, au0_0, au0_1);
        fma_iq4xs(bg1, dg1, sh_g1, ag1_0, ag1_1);
        fma_iq4xs(bu1, du1, sh_u1, au1_0, au1_1);
      }
    }
  } else if (gate_type == kGgmlTypeQ4_K || gate_type == kGgmlTypeQ5_K) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i v16 = _mm_set1_epi8(16);
    const bool is_q5k = (gate_type == kGgmlTypeQ5_K);
    const size_t blk_stride = is_q5k ? 176 : 144;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* bg0 = gate_row0 + i * blk_stride;
      const uint8_t* bu0 = up_row0 + i * blk_stride;
      const uint8_t* bg1 = gate_row1 + i * blk_stride;
      const uint8_t* bu1 = up_row1 + i * blk_stride;
      for (int ib = 0; ib < 8; ++ib) {
        const int chunk = ib >> 1;
        const bool hi_nib = (ib & 1) != 0;
        const int base = i * 256 + ib * 32;
        const __m256 x0 = _mm256_loadu_ps(xr0 + base + 0);
        const __m256 x1 = _mm256_loadu_ps(xr0 + base + 8);
        const __m256 x2 = _mm256_loadu_ps(xr0 + base + 16);
        const __m256 x3 = _mm256_loadu_ps(xr0 + base + 24);
        const __m128i bmask = _mm_set1_epi8(static_cast<char>(1u << ib));
        auto fma_qk32 = [&](const uint8_t* blk, __m256& a0, __m256& a1) MOE_PACKED_AVX2_LAMBDA_INLINE {
          uint8_t sc, m;
          GetScaleMinK4Cpu(ib, blk + 4, sc, m);
          const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)) * static_cast<float>(sc));
          const __m256 vm = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk + 2)) * static_cast<float>(m));
          const uint8_t* ql = blk + (is_q5k ? 48 : 16) + chunk * 32;
          __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 0));
          __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 16));
          if (hi_nib) {
            q0 = _mm_srli_epi16(q0, 4);
            q1 = _mm_srli_epi16(q1, 4);
          }
          q0 = _mm_and_si128(q0, mask0f);
          q1 = _mm_and_si128(q1, mask0f);
          if (is_q5k) {
            const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16));
            const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 32));
            q0 = _mm_or_si128(q0, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, bmask), bmask), v16));
            q1 = _mm_or_si128(q1, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, bmask), bmask), v16));
          }
          const __m256 w0 = _mm256_fmsub_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0)), vm);
          const __m256 w1 = _mm256_fmsub_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q0, 8))), vm);
          const __m256 w2 = _mm256_fmsub_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1)), vm);
          const __m256 w3 = _mm256_fmsub_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q1, 8))), vm);
          a0 = _mm256_fmadd_ps(w0, x0, _mm256_fmadd_ps(w1, x1, _mm256_fmadd_ps(w2, x2, _mm256_fmadd_ps(w3, x3, a0))));
          if constexpr (RT >= 2) {
            a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xr1 + base + 0),
                                 _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr1 + base + 8),
                                                 _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr1 + base + 16),
                                                                 _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr1 + base + 24), a1))));
          }
        };
        fma_qk32(bg0, ag0_0, ag0_1);
        fma_qk32(bu0, au0_0, au0_1);
        fma_qk32(bg1, ag1_0, ag1_1);
        fma_qk32(bu1, au1_0, au1_1);
      }
    }
  } else {
    for (int i = 0; i < nb; ++i) {
      const uint8_t* bg0 = gate_row0 + i * 98;
      const uint8_t* bu0 = up_row0 + i * 98;
      const uint8_t* bg1 = gate_row1 + i * 98;
      const uint8_t* bu1 = up_row1 + i * 98;
      const float dg0 = Fp16ToFloatFast(LoadU16Le(bg0)) * 0.5f;
      const float du0 = Fp16ToFloatFast(LoadU16Le(bu0)) * 0.5f;
      const float dg1 = Fp16ToFloatFast(LoadU16Le(bg1)) * 0.5f;
      const float du1 = Fp16ToFloatFast(LoadU16Le(bu1)) * 0.5f;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const int q_off = 2 + 8 * ib32;
        const int s_off = 66 + 4 * ib32;
        const uint32_t aux_g0 = LoadU32Le(bg0 + s_off);
        const uint32_t aux_u0 = LoadU32Le(bu0 + s_off);
        const uint32_t aux_g1 = LoadU32Le(bg1 + s_off);
        const uint32_t aux_u1 = LoadU32Le(bu1 + s_off);
        const __m256 vdb_g0 = _mm256_set1_ps(dg0 * (0.5f + static_cast<float>(aux_g0 >> 28)));
        const __m256 vdb_u0 = _mm256_set1_ps(du0 * (0.5f + static_cast<float>(aux_u0 >> 28)));
        const __m256 vdb_g1 = _mm256_set1_ps(dg1 * (0.5f + static_cast<float>(aux_g1 >> 28)));
        const __m256 vdb_u1 = _mm256_set1_ps(du1 * (0.5f + static_cast<float>(aux_u1 >> 28)));
        for (int l = 0; l < 4; ++l) {
          const int k_off = i * 256 + ib32 * 32 + l * 8;
          const __m256 xv0 = _mm256_loadu_ps(xr0 + k_off);
          __m256 xv1;
          if constexpr (RT >= 2) xv1 = _mm256_loadu_ps(xr1 + k_off);
          auto fma_iq3xxs = [&](const uint8_t* blk, uint32_t aux32, __m256 v_db, __m256& a0, __m256& a1) {
            const uint64_t g64 = static_cast<uint64_t>(iq3xxs_grid[blk[q_off + 2 * l + 0]]) |
                                 (static_cast<uint64_t>(iq3xxs_grid[blk[q_off + 2 * l + 1]]) << 32);
            const __m128i g8 = _mm_cvtsi64_si128(static_cast<int64_t>(g64));
            const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
            const uint8_t s = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            const __m256 w = _mm256_mul_ps(v_db, _mm256_xor_ps(vf, SignXorAvx2(s)));
            a0 = _mm256_fmadd_ps(w, xv0, a0);
            if constexpr (RT >= 2) a1 = _mm256_fmadd_ps(w, xv1, a1);
          };
          fma_iq3xxs(bg0, aux_g0, vdb_g0, ag0_0, ag0_1);
          fma_iq3xxs(bu0, aux_u0, vdb_u0, au0_0, au0_1);
          fma_iq3xxs(bg1, aux_g1, vdb_g1, ag1_0, ag1_1);
          fma_iq3xxs(bu1, aux_u1, vdb_u1, au1_0, au1_1);
        }
      }
    }
  }
  gate_dots0[0] = HorizontalSumAvx2(ag0_0);
  up_dots0[0] = HorizontalSumAvx2(au0_0);
  gate_dots1[0] = HorizontalSumAvx2(ag1_0);
  up_dots1[0] = HorizontalSumAvx2(au1_0);
  if constexpr (RT >= 2) {
    gate_dots0[1] = HorizontalSumAvx2(ag0_1);
    up_dots0[1] = HorizontalSumAvx2(au0_1);
    gate_dots1[1] = HorizontalSumAvx2(ag1_1);
    up_dots1[1] = HorizontalSumAvx2(au1_1);
  }
}

}  // namespace

ORT_MOE_PACKED_CPU_KERNEL
bool GgufDotRowAvx2(const uint8_t* row, int type, int K, const float* const* x_rows, int R, float* dots) {
  const bool is_base =
      (type == kGgmlTypeIQ4_NL || type == kGgmlTypeQ2_0 || type == kGgmlTypeIQ2_S || type == kGgmlTypeIQ2_XXS ||
       type == kGgmlTypeIQ2_XS || type == kGgmlTypeIQ3_XXS || type == kGgmlTypeIQ4_XS || type == kGgmlTypeQ5_0);
  const bool is_extra =
      (type == kGgmlTypeNVFP4 || type == kGgmlTypeQ8_0 || type == kGgmlTypeQ4_0 || type == kGgmlTypeQ4_K ||
       type == kGgmlTypeQ5_K || type == kGgmlTypeQ3_K || type == kGgmlTypeQ6_K || type == kGgmlTypeIQ3_S ||
       type == kGgmlTypeIQ1_S);
  if (!is_base && !is_extra) {
    return false;
  }
  int r = 0;
  if (is_base) {
    for (; r + 2 <= R; r += 2) {
      GgufDotRowAvx2Tpl<2>(row, type, K, x_rows + r, dots + r);
    }
    if (r < R) {
      GgufDotRowAvx2Tpl<1>(row, type, K, x_rows + r, dots + r);
    }
  } else {
    for (; r + 2 <= R; r += 2) {
      GgufDotRowExtraAvx2Tpl<2>(row, type, K, x_rows + r, dots + r);
    }
    if (r < R) {
      GgufDotRowExtraAvx2Tpl<1>(row, type, K, x_rows + r, dots + r);
    }
  }
  return true;
}

ORT_MOE_PACKED_CPU_KERNEL
bool GgufDualDotRowAvx2(const uint8_t* gate_row, const uint8_t* up_row, int type, int K,
                        const float* const* x_rows, int R, float* gate_dots, float* up_dots) {
  if (type == kGgmlTypeIQ2_S || type == kGgmlTypeIQ2_XXS || type == kGgmlTypeIQ2_XS || type == kGgmlTypeIQ3_XXS ||
      type == kGgmlTypeIQ4_XS) {
    int r = 0;
    for (; r + 2 <= R; r += 2) {
      GgufDualDotRowAvx2Tpl<2>(gate_row, up_row, type, K, x_rows + r, gate_dots + r, up_dots + r);
    }
    if (r < R) {
      GgufDualDotRowAvx2Tpl<1>(gate_row, up_row, type, K, x_rows + r, gate_dots + r, up_dots + r);
    }
    return true;
  }
  return GgufDotRowAvx2(gate_row, type, K, x_rows, R, gate_dots) &&
         GgufDotRowAvx2(up_row, type, K, x_rows, R, up_dots);
}

void ApplyFc1ActBf16Avx2(const float* gate_in, const float* up_in, float* out, int count,
                         float gu_scale, bool situ, float situ_beta, float situ_linear_beta) {
  const __m256 v_sc = _mm256_set1_ps(gu_scale);
  const __m256 v_beta = _mm256_set1_ps(situ_beta);
  const __m256 v_inv_beta = _mm256_set1_ps(situ_beta != 0.0f ? (1.0f / situ_beta) : 0.0f);
  const __m256 v_lin_beta = _mm256_set1_ps(situ_linear_beta);
  const __m256 v_inv_lin_beta = _mm256_set1_ps(situ_linear_beta > 0.0f ? (1.0f / situ_linear_beta) : 0.0f);
  int i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 gv = RoundBf16Avx2(_mm256_mul_ps(_mm256_loadu_ps(gate_in + i), v_sc));
    const __m256 uv = RoundBf16Avx2(_mm256_mul_ps(_mm256_loadu_ps(up_in + i), v_sc));
    const __m256 sig = FastSigmoidAvx2(gv);
    __m256 res;
    if (situ) {
      const __m256 g_act = _mm256_mul_ps(_mm256_mul_ps(v_beta, FastTanhAvx2(_mm256_mul_ps(gv, v_inv_beta))), sig);
      const __m256 u_act = (situ_linear_beta > 0.0f)
                               ? _mm256_mul_ps(v_lin_beta, FastTanhAvx2(_mm256_mul_ps(uv, v_inv_lin_beta)))
                               : uv;
      res = RoundBf16Avx2(_mm256_mul_ps(g_act, u_act));
    } else {
      res = RoundBf16Avx2(_mm256_mul_ps(uv, _mm256_mul_ps(gv, sig)));
    }
    _mm256_storeu_ps(out + i, res);
  }
  for (; i < count; ++i) {
    alignas(32) float g8[8] = {}, u8[8] = {}, o8[8] = {};
    g8[0] = gate_in[i];
    u8[0] = up_in[i];
    ApplyFc1ActBf16Avx2(g8, u8, o8, 8, gu_scale, situ, situ_beta, situ_linear_beta);
    out[i] = o8[0];
  }
}

ORT_MOE_PACKED_CPU_KERNEL
void ConvertBf16ToFp32Avx2(const uint16_t* src, float* dst, int count) {
  int i = 0;
  for (; i + 16 <= count; i += 16) {
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8));
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16)));
    _mm256_storeu_ps(dst + i + 8, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16)));
  }
  for (; i < count; ++i) {
    uint32_t u = static_cast<uint32_t>(src[i]) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    dst[i] = f;
  }
}

ORT_MOE_PACKED_CPU_KERNEL
bool GgufDualDot2ChAvx2(const uint8_t* gate_row0, const uint8_t* up_row0, const uint8_t* gate_row1,
                        const uint8_t* up_row1, int type, int K, const float* const* x_rows, int R,
                        float* gate_dots0, float* up_dots0, float* gate_dots1, float* up_dots1) {
  if (type != kGgmlTypeIQ2_S && type != kGgmlTypeIQ2_XXS && type != kGgmlTypeIQ3_XXS &&
      type != kGgmlTypeNVFP4 && type != kGgmlTypeIQ4_XS && type != kGgmlTypeQ4_K && type != kGgmlTypeQ5_K) {
    return false;
  }
  int r = 0;
  for (; r + 2 <= R; r += 2) {
    GgufDualDot2ChAvx2Tpl<2>(gate_row0, up_row0, gate_row1, up_row1, type, K,
                             x_rows + r, gate_dots0 + r, up_dots0 + r, gate_dots1 + r, up_dots1 + r);
  }
  if (r < R) {
    GgufDualDot2ChAvx2Tpl<1>(gate_row0, up_row0, gate_row1, up_row1, type, K,
                             x_rows + r, gate_dots0 + r, up_dots0 + r, gate_dots1 + r, up_dots1 + r);
  }
  return true;
}

ORT_MOE_PACKED_CPU_KERNEL
int GgufDotRowsBy4Avx2(const uint8_t* row0, size_t row_bytes, int n_rows, int type, int K,
                       const float* const* x_rows, int R, float* dots, int dots_ld) {
  int c = 0;
  if (type == kGgmlTypeIQ4_NL) {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int nb = K / 32;
    for (; c + 4 <= n_rows; c += 4) {
      const uint8_t* dr0 = row0 + static_cast<size_t>(c) * row_bytes;
      const uint8_t* dr1 = dr0 + row_bytes;
      const uint8_t* dr2 = dr1 + row_bytes;
      const uint8_t* dr3 = dr2 + row_bytes;
      int r = 0;
      for (; r + 2 <= R; r += 2) {
        const float* xr0 = x_rows[r + 0];
        const float* xr1 = x_rows[r + 1];
        __m256 a0_0 = _mm256_setzero_ps(), a1_0 = _mm256_setzero_ps(), a2_0 = _mm256_setzero_ps(), a3_0 = _mm256_setzero_ps();
        __m256 a0_1 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps(), a3_1 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const float* xb0 = xr0 + i * 32;
          const float* xb1 = xr1 + i * 32;
          const __m256 x0 = _mm256_loadu_ps(xb0 + 0), x1 = _mm256_loadu_ps(xb0 + 8), x2 = _mm256_loadu_ps(xb0 + 16), x3 = _mm256_loadu_ps(xb0 + 24);
          const __m256 y0 = _mm256_loadu_ps(xb1 + 0), y1 = _mm256_loadu_ps(xb1 + 8), y2 = _mm256_loadu_ps(xb1 + 16), y3 = _mm256_loadu_ps(xb1 + 24);
          auto step_row2 = [&](const uint8_t* blk, __m256& acc0, __m256& acc1) MOE_PACKED_AVX2_LAMBDA_INLINE {
            const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i v_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw16, mask0f));
            const __m128i v_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f));
            const __m256 w0 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo)));
            const __m256 w1 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8))));
            const __m256 w2 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi)));
            const __m256 w3 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8))));
            acc0 = _mm256_fmadd_ps(w0, x0, _mm256_fmadd_ps(w1, x1, _mm256_fmadd_ps(w2, x2, _mm256_fmadd_ps(w3, x3, acc0))));
            acc1 = _mm256_fmadd_ps(w0, y0, _mm256_fmadd_ps(w1, y1, _mm256_fmadd_ps(w2, y2, _mm256_fmadd_ps(w3, y3, acc1))));
          };
          step_row2(dr0 + i * 18, a0_0, a0_1);
          step_row2(dr1 + i * 18, a1_0, a1_1);
          step_row2(dr2 + i * 18, a2_0, a2_1);
          step_row2(dr3 + i * 18, a3_0, a3_1);
        }
        const float d0_0 = HorizontalSumAvx2(a0_0), d1_0 = HorizontalSumAvx2(a1_0), d2_0 = HorizontalSumAvx2(a2_0), d3_0 = HorizontalSumAvx2(a3_0);
        const float d0_1 = HorizontalSumAvx2(a0_1), d1_1 = HorizontalSumAvx2(a1_1), d2_1 = HorizontalSumAvx2(a2_1), d3_1 = HorizontalSumAvx2(a3_1);
        dots[(r + 0) * dots_ld + c + 0] = d0_0;
        dots[(r + 0) * dots_ld + c + 1] = d1_0;
        dots[(r + 0) * dots_ld + c + 2] = d2_0;
        dots[(r + 0) * dots_ld + c + 3] = d3_0;
        dots[(r + 1) * dots_ld + c + 0] = d0_1;
        dots[(r + 1) * dots_ld + c + 1] = d1_1;
        dots[(r + 1) * dots_ld + c + 2] = d2_1;
        dots[(r + 1) * dots_ld + c + 3] = d3_1;
      }
      for (; r < R; ++r) {
        const float* xr = x_rows[r];
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const float* x_blk = xr + i * 32;
          const __m256 x0 = _mm256_loadu_ps(x_blk + 0);
          const __m256 x1 = _mm256_loadu_ps(x_blk + 8);
          const __m256 x2 = _mm256_loadu_ps(x_blk + 16);
          const __m256 x3 = _mm256_loadu_ps(x_blk + 24);
          auto step_row = [&](const uint8_t* blk, __m256& acc) MOE_PACKED_AVX2_LAMBDA_INLINE {
            const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i v_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw16, mask0f));
            const __m128i v_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f));
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo))), x0, acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8)))), x1, acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi))), x2, acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8)))), x3, acc);
          };
          step_row(dr0 + i * 18, a0);
          step_row(dr1 + i * 18, a1);
          step_row(dr2 + i * 18, a2);
          step_row(dr3 + i * 18, a3);
        }
        const float d0 = HorizontalSumAvx2(a0);
        const float d1 = HorizontalSumAvx2(a1);
        const float d2 = HorizontalSumAvx2(a2);
        const float d3 = HorizontalSumAvx2(a3);
        dots[r * dots_ld + c + 0] = d0;
        dots[r * dots_ld + c + 1] = d1;
        dots[r * dots_ld + c + 2] = d2;
        dots[r * dots_ld + c + 3] = d3;
      }
    }
  } else if (type == kGgmlTypeQ2_0) {
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i mask3 = _mm256_set1_epi32(3);
    const __m256i ones = _mm256_set1_epi32(1);
    const int nb = K / 64;
    for (; c + 4 <= n_rows; c += 4) {
      const uint8_t* dr0 = row0 + static_cast<size_t>(c) * row_bytes;
      const uint8_t* dr1 = dr0 + row_bytes;
      const uint8_t* dr2 = dr1 + row_bytes;
      const uint8_t* dr3 = dr2 + row_bytes;
      int r = 0;
      for (; r + 2 <= R; r += 2) {
        const float* xr0 = x_rows[r + 0];
        const float* xr1 = x_rows[r + 1];
        __m256 a0_0 = _mm256_setzero_ps(), a1_0 = _mm256_setzero_ps(), a2_0 = _mm256_setzero_ps(), a3_0 = _mm256_setzero_ps();
        __m256 a0_1 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps(), a3_1 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const uint8_t* b0 = dr0 + i * 18;
          const uint8_t* b1 = dr1 + i * 18;
          const uint8_t* b2 = dr2 + i * 18;
          const uint8_t* b3 = dr3 + i * 18;
          const __m256 vd0 = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(b0)));
          const __m256 vd1 = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(b1)));
          const __m256 vd2 = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(b2)));
          const __m256 vd3 = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(b3)));
          for (int w = 0; w < 8; ++w) {
            const __m256 xv0 = _mm256_loadu_ps(xr0 + i * 64 + w * 8);
            const __m256 xv1 = _mm256_loadu_ps(xr1 + i * 64 + w * 8);
            auto q_f32 = [&](uint16_t q16, __m256 vd) MOE_PACKED_AVX2_LAMBDA_INLINE {
              const __m256i qv = _mm256_sub_epi32(
                  _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(q16), shifts), mask3), ones);
              return _mm256_mul_ps(vd, _mm256_cvtepi32_ps(qv));
            };
            const __m256 w0 = q_f32(LoadU16Le(b0 + 2 + w * 2), vd0);
            const __m256 w1 = q_f32(LoadU16Le(b1 + 2 + w * 2), vd1);
            const __m256 w2 = q_f32(LoadU16Le(b2 + 2 + w * 2), vd2);
            const __m256 w3 = q_f32(LoadU16Le(b3 + 2 + w * 2), vd3);
            a0_0 = _mm256_fmadd_ps(w0, xv0, a0_0);
            a1_0 = _mm256_fmadd_ps(w1, xv0, a1_0);
            a2_0 = _mm256_fmadd_ps(w2, xv0, a2_0);
            a3_0 = _mm256_fmadd_ps(w3, xv0, a3_0);
            a0_1 = _mm256_fmadd_ps(w0, xv1, a0_1);
            a1_1 = _mm256_fmadd_ps(w1, xv1, a1_1);
            a2_1 = _mm256_fmadd_ps(w2, xv1, a2_1);
            a3_1 = _mm256_fmadd_ps(w3, xv1, a3_1);
          }
        }
        const float d0_0 = HorizontalSumAvx2(a0_0), d1_0 = HorizontalSumAvx2(a1_0), d2_0 = HorizontalSumAvx2(a2_0), d3_0 = HorizontalSumAvx2(a3_0);
        const float d0_1 = HorizontalSumAvx2(a0_1), d1_1 = HorizontalSumAvx2(a1_1), d2_1 = HorizontalSumAvx2(a2_1), d3_1 = HorizontalSumAvx2(a3_1);
        dots[(r + 0) * dots_ld + c + 0] = d0_0;
        dots[(r + 0) * dots_ld + c + 1] = d1_0;
        dots[(r + 0) * dots_ld + c + 2] = d2_0;
        dots[(r + 0) * dots_ld + c + 3] = d3_0;
        dots[(r + 1) * dots_ld + c + 0] = d0_1;
        dots[(r + 1) * dots_ld + c + 1] = d1_1;
        dots[(r + 1) * dots_ld + c + 2] = d2_1;
        dots[(r + 1) * dots_ld + c + 3] = d3_1;
      }
      for (; r < R; ++r) {
        const float* xr = x_rows[r];
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const uint8_t* b0 = dr0 + i * 18;
          const uint8_t* b1 = dr1 + i * 18;
          const uint8_t* b2 = dr2 + i * 18;
          const uint8_t* b3 = dr3 + i * 18;
          const __m256 vd0 = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(b0)));
          const __m256 vd1 = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(b1)));
          const __m256 vd2 = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(b2)));
          const __m256 vd3 = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(b3)));
          for (int w = 0; w < 8; ++w) {
            const __m256 xv = _mm256_loadu_ps(xr + i * 64 + w * 8);
            auto q_f32 = [&](uint16_t q16, __m256 vd) MOE_PACKED_AVX2_LAMBDA_INLINE {
              const __m256i qv = _mm256_sub_epi32(
                  _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(q16), shifts), mask3), ones);
              return _mm256_mul_ps(vd, _mm256_cvtepi32_ps(qv));
            };
            a0 = _mm256_fmadd_ps(q_f32(LoadU16Le(b0 + 2 + w * 2), vd0), xv, a0);
            a1 = _mm256_fmadd_ps(q_f32(LoadU16Le(b1 + 2 + w * 2), vd1), xv, a1);
            a2 = _mm256_fmadd_ps(q_f32(LoadU16Le(b2 + 2 + w * 2), vd2), xv, a2);
            a3 = _mm256_fmadd_ps(q_f32(LoadU16Le(b3 + 2 + w * 2), vd3), xv, a3);
          }
        }
        const float d0 = HorizontalSumAvx2(a0);
        const float d1 = HorizontalSumAvx2(a1);
        const float d2 = HorizontalSumAvx2(a2);
        const float d3 = HorizontalSumAvx2(a3);
        dots[r * dots_ld + c + 0] = d0;
        dots[r * dots_ld + c + 1] = d1;
        dots[r * dots_ld + c + 2] = d2;
        dots[r * dots_ld + c + 3] = d3;
      }
    }
  } else if (type == kGgmlTypeNVFP4) {
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_fp4)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const int nb = K / 64;
    for (; c + 4 <= n_rows; c += 4) {
      const uint8_t* dr0 = row0 + static_cast<size_t>(c) * row_bytes;
      const uint8_t* dr1 = dr0 + row_bytes;
      const uint8_t* dr2 = dr1 + row_bytes;
      const uint8_t* dr3 = dr2 + row_bytes;
      int r = 0;
      for (; r + 2 <= R; r += 2) {
        const float* xr0 = x_rows[r + 0];
        const float* xr1 = x_rows[r + 1];
        __m256 a0_0 = _mm256_setzero_ps(), a1_0 = _mm256_setzero_ps(), a2_0 = _mm256_setzero_ps(), a3_0 = _mm256_setzero_ps();
        __m256 a0_1 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps(), a3_1 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const int base = i * 64;
          __m256 x0[8], y0[8];
          for (int s = 0; s < 8; ++s) {
            x0[s] = _mm256_loadu_ps(xr0 + base + s * 8);
            y0[s] = _mm256_loadu_ps(xr1 + base + s * 8);
          }
          auto step_nv2 = [&](const uint8_t* blk, __m256& acc0, __m256& acc1) MOE_PACKED_AVX2_LAMBDA_INLINE {
            const __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 4));
            const __m256i lo32 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw32, mask0f));
            const __m256i hi32 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask0f));
            const __m128i lo01 = _mm256_castsi256_si128(lo32), hi01 = _mm256_castsi256_si128(hi32);
            const __m128i lo23 = _mm256_extracti128_si256(lo32, 1), hi23 = _mm256_extracti128_si256(hi32, 1);
            auto grp2 = [&](__m128i vlo8, __m128i vhi8, uint8_t sc_u8, int g2) MOE_PACKED_AVX2_LAMBDA_INLINE {
              const __m256 vd = _mm256_set1_ps(kNvfp4HalfScaleLut.values[sc_u8]);
              const __m256 wlo = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo8)));
              const __m256 whi = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi8)));
              acc0 = _mm256_fmadd_ps(wlo, x0[g2], _mm256_fmadd_ps(whi, x0[g2 + 1], acc0));
              acc1 = _mm256_fmadd_ps(wlo, y0[g2], _mm256_fmadd_ps(whi, y0[g2 + 1], acc1));
            };
            grp2(lo01, hi01, blk[0], 0);
            grp2(_mm_srli_si128(lo01, 8), _mm_srli_si128(hi01, 8), blk[1], 2);
            grp2(lo23, hi23, blk[2], 4);
            grp2(_mm_srli_si128(lo23, 8), _mm_srli_si128(hi23, 8), blk[3], 6);
          };
          step_nv2(dr0 + i * 36, a0_0, a0_1);
          step_nv2(dr1 + i * 36, a1_0, a1_1);
          step_nv2(dr2 + i * 36, a2_0, a2_1);
          step_nv2(dr3 + i * 36, a3_0, a3_1);
        }
        dots[(r + 0) * dots_ld + c + 0] = HorizontalSumAvx2(a0_0);
        dots[(r + 0) * dots_ld + c + 1] = HorizontalSumAvx2(a1_0);
        dots[(r + 0) * dots_ld + c + 2] = HorizontalSumAvx2(a2_0);
        dots[(r + 0) * dots_ld + c + 3] = HorizontalSumAvx2(a3_0);
        dots[(r + 1) * dots_ld + c + 0] = HorizontalSumAvx2(a0_1);
        dots[(r + 1) * dots_ld + c + 1] = HorizontalSumAvx2(a1_1);
        dots[(r + 1) * dots_ld + c + 2] = HorizontalSumAvx2(a2_1);
        dots[(r + 1) * dots_ld + c + 3] = HorizontalSumAvx2(a3_1);
      }
      for (; r < R; ++r) {
        const float* xr = x_rows[r];
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const int base = i * 64;
          __m256 x0[8];
          for (int s = 0; s < 8; ++s) x0[s] = _mm256_loadu_ps(xr + base + s * 8);
          auto step_nv = [&](const uint8_t* blk, __m256& acc) MOE_PACKED_AVX2_LAMBDA_INLINE {
            const __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 4));
            const __m256i lo32 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw32, mask0f));
            const __m256i hi32 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask0f));
            const __m128i lo01 = _mm256_castsi256_si128(lo32), hi01 = _mm256_castsi256_si128(hi32);
            const __m128i lo23 = _mm256_extracti128_si256(lo32, 1), hi23 = _mm256_extracti128_si256(hi32, 1);
            auto grp = [&](__m128i vlo8, __m128i vhi8, uint8_t sc_u8, int g2) MOE_PACKED_AVX2_LAMBDA_INLINE {
              const __m256 vd = _mm256_set1_ps(kNvfp4HalfScaleLut.values[sc_u8]);
              const __m256 wlo = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo8)));
              const __m256 whi = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi8)));
              acc = _mm256_fmadd_ps(wlo, x0[g2], _mm256_fmadd_ps(whi, x0[g2 + 1], acc));
            };
            grp(lo01, hi01, blk[0], 0);
            grp(_mm_srli_si128(lo01, 8), _mm_srli_si128(hi01, 8), blk[1], 2);
            grp(lo23, hi23, blk[2], 4);
            grp(_mm_srli_si128(lo23, 8), _mm_srli_si128(hi23, 8), blk[3], 6);
          };
          step_nv(dr0 + i * 36, a0);
          step_nv(dr1 + i * 36, a1);
          step_nv(dr2 + i * 36, a2);
          step_nv(dr3 + i * 36, a3);
        }
        dots[r * dots_ld + c + 0] = HorizontalSumAvx2(a0);
        dots[r * dots_ld + c + 1] = HorizontalSumAvx2(a1);
        dots[r * dots_ld + c + 2] = HorizontalSumAvx2(a2);
        dots[r * dots_ld + c + 3] = HorizontalSumAvx2(a3);
      }
    }
  } else if (type == kGgmlTypeQ5_0) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i v16 = _mm_set1_epi8(16);
    const __m128i bit_mask_lo = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m128i shuf_b01 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i shuf_b23 = _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const int nb = K / 32;
    for (; c + 4 <= n_rows; c += 4) {
      const uint8_t* dr0 = row0 + static_cast<size_t>(c) * row_bytes;
      const uint8_t* dr1 = dr0 + row_bytes;
      const uint8_t* dr2 = dr1 + row_bytes;
      const uint8_t* dr3 = dr2 + row_bytes;
      int r = 0;
      for (; r + 2 <= R; r += 2) {
        const float* xr0 = x_rows[r + 0];
        const float* xr1 = x_rows[r + 1];
        __m256 a0_0 = _mm256_setzero_ps(), a1_0 = _mm256_setzero_ps(), a2_0 = _mm256_setzero_ps(), a3_0 = _mm256_setzero_ps();
        __m256 a0_1 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps(), a3_1 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const int k_off = i * 32;
          const __m256 x0 = _mm256_loadu_ps(xr0 + k_off + 0), x1 = _mm256_loadu_ps(xr0 + k_off + 8);
          const __m256 x2 = _mm256_loadu_ps(xr0 + k_off + 16), x3 = _mm256_loadu_ps(xr0 + k_off + 24);
          const __m256 y0 = _mm256_loadu_ps(xr1 + k_off + 0), y1 = _mm256_loadu_ps(xr1 + k_off + 8);
          const __m256 y2 = _mm256_loadu_ps(xr1 + k_off + 16), y3 = _mm256_loadu_ps(xr1 + k_off + 24);
          auto step_q5_2 = [&](const uint8_t* blk, __m256& acc0, __m256& acc1) MOE_PACKED_AVX2_LAMBDA_INLINE {
            const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
            const __m128i qh4 = _mm_cvtsi32_si128(static_cast<int>(LoadU32Le(blk + 2)));
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
            const __m128i hi_lo = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh4, shuf_b01), bit_mask_lo), _mm_setzero_si128()), v16);
            const __m128i hi_hi = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh4, shuf_b23), bit_mask_lo), _mm_setzero_si128()), v16);
            const __m128i v_lo = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw16, mask0f), hi_lo), v16);
            const __m128i v_hi = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f), hi_hi), v16);
            const __m256 w0 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo)));
            const __m256 w1 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8))));
            const __m256 w2 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi)));
            const __m256 w3 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8))));
            acc0 = _mm256_fmadd_ps(w0, x0, _mm256_fmadd_ps(w1, x1, _mm256_fmadd_ps(w2, x2, _mm256_fmadd_ps(w3, x3, acc0))));
            acc1 = _mm256_fmadd_ps(w0, y0, _mm256_fmadd_ps(w1, y1, _mm256_fmadd_ps(w2, y2, _mm256_fmadd_ps(w3, y3, acc1))));
          };
          step_q5_2(dr0 + i * 22, a0_0, a0_1);
          step_q5_2(dr1 + i * 22, a1_0, a1_1);
          step_q5_2(dr2 + i * 22, a2_0, a2_1);
          step_q5_2(dr3 + i * 22, a3_0, a3_1);
        }
        dots[(r + 0) * dots_ld + c + 0] = HorizontalSumAvx2(a0_0);
        dots[(r + 0) * dots_ld + c + 1] = HorizontalSumAvx2(a1_0);
        dots[(r + 0) * dots_ld + c + 2] = HorizontalSumAvx2(a2_0);
        dots[(r + 0) * dots_ld + c + 3] = HorizontalSumAvx2(a3_0);
        dots[(r + 1) * dots_ld + c + 0] = HorizontalSumAvx2(a0_1);
        dots[(r + 1) * dots_ld + c + 1] = HorizontalSumAvx2(a1_1);
        dots[(r + 1) * dots_ld + c + 2] = HorizontalSumAvx2(a2_1);
        dots[(r + 1) * dots_ld + c + 3] = HorizontalSumAvx2(a3_1);
      }
      for (; r < R; ++r) {
        const float* xr = x_rows[r];
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const int k_off = i * 32;
          const __m256 x0 = _mm256_loadu_ps(xr + k_off + 0), x1 = _mm256_loadu_ps(xr + k_off + 8);
          const __m256 x2 = _mm256_loadu_ps(xr + k_off + 16), x3 = _mm256_loadu_ps(xr + k_off + 24);
          auto step_q5 = [&](const uint8_t* blk, __m256& acc) MOE_PACKED_AVX2_LAMBDA_INLINE {
            const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
            const __m128i qh4 = _mm_cvtsi32_si128(static_cast<int>(LoadU32Le(blk + 2)));
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
            const __m128i hi_lo = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh4, shuf_b01), bit_mask_lo), _mm_setzero_si128()), v16);
            const __m128i hi_hi = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh4, shuf_b23), bit_mask_lo), _mm_setzero_si128()), v16);
            const __m128i v_lo = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw16, mask0f), hi_lo), v16);
            const __m128i v_hi = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f), hi_hi), v16);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo))), x0, acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8)))), x1, acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi))), x2, acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8)))), x3, acc);
          };
          step_q5(dr0 + i * 22, a0);
          step_q5(dr1 + i * 22, a1);
          step_q5(dr2 + i * 22, a2);
          step_q5(dr3 + i * 22, a3);
        }
        dots[r * dots_ld + c + 0] = HorizontalSumAvx2(a0);
        dots[r * dots_ld + c + 1] = HorizontalSumAvx2(a1);
        dots[r * dots_ld + c + 2] = HorizontalSumAvx2(a2);
        dots[r * dots_ld + c + 3] = HorizontalSumAvx2(a3);
      }
    }
  } else if (type == kGgmlTypeQ8_0) {
    const int nb = K / 32;
    for (; c + 4 <= n_rows; c += 4) {
      const uint8_t* dr0 = row0 + static_cast<size_t>(c) * row_bytes;
      const uint8_t* dr1 = dr0 + row_bytes;
      const uint8_t* dr2 = dr1 + row_bytes;
      const uint8_t* dr3 = dr2 + row_bytes;
      int r = 0;
      for (; r + 2 <= R; r += 2) {
        const float* xr0 = x_rows[r + 0];
        const float* xr1 = x_rows[r + 1];
        __m256 a0_0 = _mm256_setzero_ps(), a1_0 = _mm256_setzero_ps(), a2_0 = _mm256_setzero_ps(), a3_0 = _mm256_setzero_ps();
        __m256 a0_1 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps(), a3_1 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const int k_off = i * 32;
          const __m256 x0 = _mm256_loadu_ps(xr0 + k_off + 0), x1 = _mm256_loadu_ps(xr0 + k_off + 8);
          const __m256 x2 = _mm256_loadu_ps(xr0 + k_off + 16), x3 = _mm256_loadu_ps(xr0 + k_off + 24);
          const __m256 y0 = _mm256_loadu_ps(xr1 + k_off + 0), y1 = _mm256_loadu_ps(xr1 + k_off + 8);
          const __m256 y2 = _mm256_loadu_ps(xr1 + k_off + 16), y3 = _mm256_loadu_ps(xr1 + k_off + 24);
          auto step_q8_2 = [&](const uint8_t* blk, __m256& acc0, __m256& acc1) MOE_PACKED_AVX2_LAMBDA_INLINE {
            const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
            const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
            const __m256 w0 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo)));
            const __m256 w1 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8))));
            const __m256 w2 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi)));
            const __m256 w3 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8))));
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            acc0 = _mm256_fmadd_ps(w1, x1, acc0);
            acc0 = _mm256_fmadd_ps(w2, x2, acc0);
            acc0 = _mm256_fmadd_ps(w3, x3, acc0);
            acc1 = _mm256_fmadd_ps(w0, y0, acc1);
            acc1 = _mm256_fmadd_ps(w1, y1, acc1);
            acc1 = _mm256_fmadd_ps(w2, y2, acc1);
            acc1 = _mm256_fmadd_ps(w3, y3, acc1);
          };
          step_q8_2(dr0 + i * 34, a0_0, a0_1);
          step_q8_2(dr1 + i * 34, a1_0, a1_1);
          step_q8_2(dr2 + i * 34, a2_0, a2_1);
          step_q8_2(dr3 + i * 34, a3_0, a3_1);
        }
        dots[(r + 0) * dots_ld + c + 0] = HorizontalSumAvx2(a0_0);
        dots[(r + 0) * dots_ld + c + 1] = HorizontalSumAvx2(a1_0);
        dots[(r + 0) * dots_ld + c + 2] = HorizontalSumAvx2(a2_0);
        dots[(r + 0) * dots_ld + c + 3] = HorizontalSumAvx2(a3_0);
        dots[(r + 1) * dots_ld + c + 0] = HorizontalSumAvx2(a0_1);
        dots[(r + 1) * dots_ld + c + 1] = HorizontalSumAvx2(a1_1);
        dots[(r + 1) * dots_ld + c + 2] = HorizontalSumAvx2(a2_1);
        dots[(r + 1) * dots_ld + c + 3] = HorizontalSumAvx2(a3_1);
      }
      for (; r < R; ++r) {
        const float* xr = x_rows[r];
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
          const int k_off = i * 32;
          const __m256 x0 = _mm256_loadu_ps(xr + k_off + 0), x1 = _mm256_loadu_ps(xr + k_off + 8);
          const __m256 x2 = _mm256_loadu_ps(xr + k_off + 16), x3 = _mm256_loadu_ps(xr + k_off + 24);
          auto step_q8 = [&](const uint8_t* blk, __m256& acc) MOE_PACKED_AVX2_LAMBDA_INLINE {
            const __m256 vd = _mm256_set1_ps(Fp16ToFloatFast(LoadU16Le(blk)));
            const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo))), x0, acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)))), x1, acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi))), x2, acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)))), x3, acc);
          };
          step_q8(dr0 + i * 34, a0);
          step_q8(dr1 + i * 34, a1);
          step_q8(dr2 + i * 34, a2);
          step_q8(dr3 + i * 34, a3);
        }
        dots[r * dots_ld + c + 0] = HorizontalSumAvx2(a0);
        dots[r * dots_ld + c + 1] = HorizontalSumAvx2(a1);
        dots[r * dots_ld + c + 2] = HorizontalSumAvx2(a2);
        dots[r * dots_ld + c + 3] = HorizontalSumAvx2(a3);
      }
    }
  }
  return c;
}

namespace {

inline void Hsum4Avx2Local(__m256 a0, __m256 a1, __m256 a2, __m256 a3, float* out4) noexcept {
  const __m256 t0 = _mm256_hadd_ps(a0, a1);
  const __m256 t1 = _mm256_hadd_ps(a2, a3);
  const __m256 t2 = _mm256_hadd_ps(t0, t1);
  _mm_storeu_ps(out4, _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1)));
}

ORT_MOE_PACKED_CPU_KERNEL
inline void QuantizeBlockQ8Avx2Local(const float* x, gguf_quant::GgufQ8Block* blk) noexcept {
  const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 x0 = _mm256_loadu_ps(x + 0);
  const __m256 x1 = _mm256_loadu_ps(x + 8);
  const __m256 x2 = _mm256_loadu_ps(x + 16);
  const __m256 x3 = _mm256_loadu_ps(x + 24);
  const __m256 m01 = _mm256_max_ps(_mm256_and_ps(x0, sign_mask), _mm256_and_ps(x1, sign_mask));
  const __m256 m23 = _mm256_max_ps(_mm256_and_ps(x2, sign_mask), _mm256_and_ps(x3, sign_mask));
  const __m256 mv = _mm256_max_ps(m01, m23);
  __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
  m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
  m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
  const float max_abs = _mm_cvtss_f32(m128);
  if (!(max_abs > 0.0f)) {
    blk->d = 0.0f;
    blk->bsum = 0;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(blk->qs), _mm256_setzero_si256());
    return;
  }
  const float d = max_abs / 127.0f;
  const float id = 127.0f / max_abs;
  __m256 s0, s1, s2, s3;
  if (std::isfinite(id)) {
    const __m256 id_v = _mm256_set1_ps(id);
    s0 = _mm256_mul_ps(x0, id_v);
    s1 = _mm256_mul_ps(x1, id_v);
    s2 = _mm256_mul_ps(x2, id_v);
    s3 = _mm256_mul_ps(x3, id_v);
  } else {
    const __m256 max_v = _mm256_set1_ps(max_abs);
    const __m256 c127_v = _mm256_set1_ps(127.0f);
    s0 = _mm256_mul_ps(_mm256_div_ps(x0, max_v), c127_v);
    s1 = _mm256_mul_ps(_mm256_div_ps(x1, max_v), c127_v);
    s2 = _mm256_mul_ps(_mm256_div_ps(x2, max_v), c127_v);
    s3 = _mm256_mul_ps(_mm256_div_ps(x3, max_v), c127_v);
  }
  const __m256i q0 = _mm256_cvtps_epi32(s0);
  const __m256i q1 = _mm256_cvtps_epi32(s1);
  const __m256i q2 = _mm256_cvtps_epi32(s2);
  const __m256i q3 = _mm256_cvtps_epi32(s3);
  const __m256i p01 = _mm256_packs_epi32(q0, q1);
  const __m256i p23 = _mm256_packs_epi32(q2, q3);
  const __m256i p8_raw = _mm256_max_epi8(_mm256_packs_epi16(p01, p23), _mm256_set1_epi8(-127));
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i qs_i8 = _mm256_permutevar8x32_epi32(p8_raw, perm);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(blk->qs), qs_i8);
  const __m256i sad = _mm256_sad_epu8(_mm256_xor_si256(qs_i8, _mm256_set1_epi8(-128)), _mm256_setzero_si256());
  const __m128i sad_sum128 = _mm_add_epi64(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
  const int64_t u_sum = _mm_cvtsi128_si64(sad_sum128) + _mm_extract_epi64(sad_sum128, 1);
  blk->d = d;
  blk->bsum = static_cast<int32_t>(u_sum - 4096);
}

inline __m256i UnpackQ2_0_32Local(const uint8_t* qs8, __m256i mask2_256) noexcept {
  const __m256i v0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs8)));
  const __m256i v1 = _mm256_or_si256(v0, _mm256_slli_epi32(v0, 12));
  const __m256i v2 = _mm256_or_si256(v1, _mm256_slli_epi32(v1, 6));
  return _mm256_and_si256(v2, mask2_256);
}

ORT_MOE_PACKED_CPU_KERNEL
inline void AccumIq2S32Q8Local(const uint8_t* qs_ib, const uint8_t* signs_ib, uint32_t qh_b, uint8_t sc,
                               float d_0125_q8d, __m256i x_q_32, __m256& acc) noexcept {
  const __m256i grid_u8 = _mm256_set_epi64x(
      static_cast<int64_t>(iq2s_grid[qs_ib[3] | ((qh_b << 2) & 0x300u)]),
      static_cast<int64_t>(iq2s_grid[qs_ib[2] | ((qh_b << 4) & 0x300u)]),
      static_cast<int64_t>(iq2s_grid[qs_ib[1] | ((qh_b << 6) & 0x300u)]),
      static_cast<int64_t>(iq2s_grid[qs_ib[0] | ((qh_b << 8) & 0x300u)]));
  const __m256i signs = _mm256_set_epi64x(
      static_cast<int64_t>(gguf_quant::kSignBytes8Bit.mask[signs_ib[3]]),
      static_cast<int64_t>(gguf_quant::kSignBytes8Bit.mask[signs_ib[2]]),
      static_cast<int64_t>(gguf_quant::kSignBytes8Bit.mask[signs_ib[1]]),
      static_cast<int64_t>(gguf_quant::kSignBytes8Bit.mask[signs_ib[0]]));
  const __m256i p16 = _mm256_maddubs_epi16(grid_u8, _mm256_sign_epi8(x_q_32, signs));
  const __m256i ls_v = _mm256_set_m128i(
      _mm_set1_epi16(static_cast<int16_t>(2 * (sc >> 4) + 1)),
      _mm_set1_epi16(static_cast<int16_t>(2 * (sc & 0xF) + 1)));
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ls_v)), _mm256_set1_ps(d_0125_q8d), acc);
}

ORT_MOE_PACKED_CPU_KERNEL
inline void AccumIq3Xxs32Q8Local(const uint8_t* qs_ib, uint32_t aux32, float d_025_q8d,
                                 __m256i x_q_32, __m256& acc) noexcept {
  const __m256i grid_u8 = _mm256_setr_epi32(
      static_cast<int>(iq3xxs_grid[qs_ib[0]]), static_cast<int>(iq3xxs_grid[qs_ib[1]]),
      static_cast<int>(iq3xxs_grid[qs_ib[2]]), static_cast<int>(iq3xxs_grid[qs_ib[3]]),
      static_cast<int>(iq3xxs_grid[qs_ib[4]]), static_cast<int>(iq3xxs_grid[qs_ib[5]]),
      static_cast<int>(iq3xxs_grid[qs_ib[6]]), static_cast<int>(iq3xxs_grid[qs_ib[7]]));
  const __m256i signs = _mm256_set_epi64x(
      static_cast<int64_t>(gguf_quant::kSignBytes7Bit.mask[(aux32 >> 21) & 127u]),
      static_cast<int64_t>(gguf_quant::kSignBytes7Bit.mask[(aux32 >> 14) & 127u]),
      static_cast<int64_t>(gguf_quant::kSignBytes7Bit.mask[(aux32 >> 7) & 127u]),
      static_cast<int64_t>(gguf_quant::kSignBytes7Bit.mask[(aux32 >> 0) & 127u]));
  const __m256i p16 = _mm256_maddubs_epi16(grid_u8, _mm256_sign_epi8(x_q_32, signs));
  const __m256i ls_v = _mm256_set1_epi16(static_cast<int16_t>(2 * (aux32 >> 28) + 1));
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ls_v)), _mm256_set1_ps(d_025_q8d), acc);
}

ORT_MOE_PACKED_CPU_KERNEL
inline void AccumIq4Nl32Q8Local(const uint8_t* qs16, __m256i lut_256, __m256i mask4_256,
                                __m256i ax_u8, __m256i x_q_32, int16_t sub_scale_i16,
                                float scale_f32, __m256& acc) noexcept {
  const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs16));
  const __m256i nibbles = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw16, 4), raw16), mask4_256);
  const __m256i w_i8 = _mm256_shuffle_epi8(lut_256, nibbles);
  const __m256i p16 = _mm256_maddubs_epi16(ax_u8, _mm256_sign_epi8(w_i8, x_q_32));
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(sub_scale_i16))),
                        _mm256_set1_ps(scale_f32), acc);
}

}  // namespace

ORT_MOE_PACKED_CPU_KERNEL
void QuantizeRowQ8Avx2(const float* x, int K, gguf_quant::GgufQ8Block* out_q8) noexcept {
  const int nb = K / 32;
  for (int b = 0; b < nb; ++b) {
    QuantizeBlockQ8Avx2Local(x + b * 32, out_q8 + b);
  }
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRowQ8Avx2Entry(int type, const uint8_t* row, const gguf_quant::GgufQ8Block* x_q8, int K, float* out) noexcept {
  __m256 acc = _mm256_setzero_ps();
  if (type == kGgmlTypeIQ2_S) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = row + i * 82;
      const float d0125 = Fp16ToFloatFast(LoadU16Le(blk)) * 0.125f;
      const gguf_quant::GgufQ8Block* q8 = x_q8 + i * 8;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const __m256i x_q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8[ib32].qs));
        AccumIq2S32Q8Local(blk + 2 + 4 * ib32, blk + 34 + 4 * ib32, blk[66 + ib32], blk[74 + ib32], d0125 * q8[ib32].d, x_q, acc);
      }
    }
    *out = HorizontalSumAvx2(acc);
    return true;
  }
  if (type == kGgmlTypeIQ3_XXS) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = row + i * 98;
      const float d025 = Fp16ToFloatFast(LoadU16Le(blk)) * 0.25f;
      const gguf_quant::GgufQ8Block* q8 = x_q8 + i * 8;
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const __m256i x_q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8[ib32].qs));
        AccumIq3Xxs32Q8Local(blk + 2 + 8 * ib32, LoadU32Le(blk + 66 + 4 * ib32), d025 * q8[ib32].d, x_q, acc);
      }
    }
    *out = HorizontalSumAvx2(acc);
    return true;
  }
  if (type == kGgmlTypeIQ4_NL) {
    const int nb = K / 32;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m256i lut_256 = _mm256_set_m128i(lut128, lut128);
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = row + i * 18;
      const __m256i x_q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[i].qs));
      AccumIq4Nl32Q8Local(blk + 2, lut_256, mask4, _mm256_abs_epi8(x_q), x_q, 1, Fp16ToFloatFast(LoadU16Le(blk)) * x_q8[i].d, acc);
    }
    *out = HorizontalSumAvx2(acc);
    return true;
  }
  if (type == kGgmlTypeIQ4_XS) {
    const int nb = K / 256;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m256i lut_256 = _mm256_set_m128i(lut128, lut128);
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = row + i * 136;
      const float d = Fp16ToFloatFast(LoadU16Le(blk));
      const uint16_t sh = LoadU16Le(blk + 2);
      const gguf_quant::GgufQ8Block* q8 = x_q8 + i * 8;
      for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const __m256i x_q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8[ib].qs));
        AccumIq4Nl32Q8Local(blk + 8 + ib * 16, lut_256, mask4, _mm256_abs_epi8(x_q), x_q, static_cast<int16_t>(ls - 32), d * q8[ib].d, acc);
      }
    }
    *out = HorizontalSumAvx2(acc);
    return true;
  }
  if (type == kGgmlTypeQ2_0) {
    const int nb = K / 64;
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float bsum_acc = 0.0f;
    for (int i = 0; i < nb; ++i) {
      const uint8_t* blk = row + i * 18;
      const float d = Fp16ToFloatFast(LoadU16Le(blk));
      const auto& q0 = x_q8[2 * i + 0];
      const auto& q1 = x_q8[2 * i + 1];
      const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0.qs));
      const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1.qs));
      acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(UnpackQ2_0_32Local(blk + 2, mask2), x0), ones16)), _mm256_set1_ps(d * q0.d), acc);
      acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(UnpackQ2_0_32Local(blk + 10, mask2), x1), ones16)), _mm256_set1_ps(d * q1.d), acc);
      bsum_acc += d * (q0.d * static_cast<float>(q0.bsum) + q1.d * static_cast<float>(q1.bsum));
    }
    *out = HorizontalSumAvx2(acc) - bsum_acc;
    return true;
  }
  return false;
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRow4xQ8Avx2Entry(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                            const gguf_quant::GgufQ8Block* x_q8, int K, float* out4) noexcept {
  if (!VecDotRowQ8Avx2Entry(type, r0, x_q8, K, &out4[0])) return false;
  static_cast<void>(VecDotRowQ8Avx2Entry(type, r1, x_q8, K, &out4[1]));
  static_cast<void>(VecDotRowQ8Avx2Entry(type, r2, x_q8, K, &out4[2]));
  static_cast<void>(VecDotRowQ8Avx2Entry(type, r3, x_q8, K, &out4[3]));
  return true;
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRow4xQ8Batch2Avx2Entry(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                                  const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                                  int K, float* out4_a, float* out4_b) noexcept {
  return VecDotRow4xQ8Avx2Entry(type, r0, r1, r2, r3, x_qa, K, out4_a) &&
         VecDotRow4xQ8Avx2Entry(type, r0, r1, r2, r3, x_qb, K, out4_b);
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRow4xQ8Batch4Avx2Entry(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                                  const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                                  const gguf_quant::GgufQ8Block* x_qc, const gguf_quant::GgufQ8Block* x_qd,
                                  int K, float* out4_a, float* out4_b, float* out4_c, float* out4_d) noexcept {
  return VecDotRow4xQ8Avx2Entry(type, r0, r1, r2, r3, x_qa, K, out4_a) &&
         VecDotRow4xQ8Avx2Entry(type, r0, r1, r2, r3, x_qb, K, out4_b) &&
         VecDotRow4xQ8Avx2Entry(type, r0, r1, r2, r3, x_qc, K, out4_c) &&
         VecDotRow4xQ8Avx2Entry(type, r0, r1, r2, r3, x_qd, K, out4_d);
}

}  // namespace moe_packed_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#if defined(MOE_PACKED_POP_AVX2_CLANG_TARGET)
#pragma clang attribute pop
#undef MOE_PACKED_POP_AVX2_CLANG_TARGET
#endif

#if defined(MOE_PACKED_POP_AVX2_GCC_TARGET)
#pragma GCC pop_options
#undef MOE_PACKED_POP_AVX2_GCC_TARGET
#endif

#endif  // ORT_MOE_PACKED_CPU_X86_64
