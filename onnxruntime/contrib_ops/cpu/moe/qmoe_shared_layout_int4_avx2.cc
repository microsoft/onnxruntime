// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// AVX2 + FMA + F16C CPU INT4 expert kernels and FP16/BF16 row conversion helpers for QMoE.

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS 1
#pragma warning(disable : 4996 4556 4068 4100)
#endif

#include "contrib_ops/cpu/moe/qmoe_shared_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#if !defined(QMOE_COMPILER_SUPPORTS_AVX2)
#if defined(__AVX2__) || (defined(__GNUC__) && defined(__x86_64__)) || \
    (defined(_MSC_VER) && defined(_M_AMD64) && !defined(_M_ARM64EC))
#define QMOE_COMPILER_SUPPORTS_AVX2 1
#else
#define QMOE_COMPILER_SUPPORTS_AVX2 0
#endif
#endif

#if QMOE_COMPILER_SUPPORTS_AVX2

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#define QMOE_SHARED_POP_AVX2_GCC_TARGET 1
#endif

#include <immintrin.h>

#if defined(__clang__) && defined(__x86_64__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#define QMOE_SHARED_POP_AVX2_CLANG_TARGET 1
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define QMOE_AVX2_LAMBDA_INLINE [[msvc::forceinline]]
#define QMOE_AVX2_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define QMOE_AVX2_LAMBDA_INLINE __attribute__((always_inline))
#define QMOE_AVX2_NOINLINE __attribute__((noinline))
#else
#define QMOE_AVX2_LAMBDA_INLINE
#define QMOE_AVX2_NOINLINE
#endif

namespace onnxruntime {
namespace contrib {
namespace qmoe_shared {
namespace detail {

inline float Avx2HalfBitsToFloat(uint16_t h) noexcept {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline float Avx2BFloat16BitsToFloat(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

float Avx2RoundFp16Scalar(float v) noexcept {
  const __m128i half_bits = _mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT);
  return _mm_cvtss_f32(_mm_cvtph_ps(half_bits));
}

void Avx2RoundFp16InPlace(float* buf, int64_t count) noexcept {
  int64_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m128i half_bits = _mm256_cvtps_ph(_mm256_loadu_ps(buf + i), _MM_FROUND_TO_NEAREST_INT);
    _mm256_storeu_ps(buf + i, _mm256_cvtph_ps(half_bits));
  }
  for (; i < count; ++i) {
    buf[i] = Avx2RoundFp16Scalar(buf[i]);
  }
}

inline __m256 Avx2RoundBf16Vec(__m256 v) noexcept {
  const __m256i fbits = _mm256_castps_si256(v);
  const __m256i bias = _mm256_set1_epi32(0x7FFFu);
  const __m256i one = _mm256_set1_epi32(1);
  const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
  const __m256i magnitude = _mm256_and_si256(fbits, _mm256_set1_epi32(0x7FFFFFFF));
  const __m256i is_nan = _mm256_cmpgt_epi32(magnitude, exp_mask);
  const __m256i is_finite = _mm256_cmpgt_epi32(exp_mask, magnitude);
  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(fbits, 16), one);
  const __m256i rounding = _mm256_and_si256(is_finite, _mm256_add_epi32(bias, lsb));
  const __m256i rounded = _mm256_add_epi32(fbits, rounding);
  const __m256i canonical = _mm256_blendv_epi8(rounded, _mm256_set1_epi32(0x7FC10000), is_nan);
  return _mm256_castsi256_ps(_mm256_and_si256(canonical, _mm256_set1_epi32(static_cast<int>(0xFFFF0000u))));
}

inline float Avx2ReduceAddPs(__m256 v) noexcept {
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 sum128 = _mm_add_ps(lo, hi);
  const __m128 shuf = _mm_movehdup_ps(sum128);
  const __m128 sums = _mm_add_ps(sum128, shuf);
  return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
}

void Avx2HalfBitsToFloatRow(const uint16_t* src, float* dst, int64_t count) {
  int64_t i = 0;
  for (; i + 8 <= count; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
  }
  for (; i < count; ++i) dst[i] = Avx2HalfBitsToFloat(src[i]);
}

void Avx2FloatToHalfBitsRow(const float* src, uint16_t* dst, int64_t count) {
  int64_t i = 0;
  for (; i + 8 <= count; i += 8) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < count; ++i) dst[i] = FloatToHalf(src[i]);
}

void Avx2BFloat16BitsToFloatRow(const uint16_t* src, float* dst, int64_t count) {
  int64_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m128i bf = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m256i bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(bf), 16);
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(bits));
  }
  for (; i < count; ++i) dst[i] = BFloat16ToFloat(src[i]);
}

void Avx2FloatToBFloat16BitsRow(const float* src, uint16_t* dst, int64_t count) {
  int64_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256i rounded = _mm256_castps_si256(Avx2RoundBf16Vec(_mm256_loadu_ps(src + i)));
    const __m256i shifted = _mm256_srli_epi32(rounded, 16);
    const __m128i lo128 = _mm256_castsi256_si128(shifted);
    const __m128i hi128 = _mm256_extracti128_si256(shifted, 1);
    const __m128i packed = _mm_packus_epi32(lo128, hi128);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), packed);
  }
  for (; i < count; ++i) dst[i] = FloatToBFloat16(src[i]);
}

QMOE_AVX2_NOINLINE __m256 RoundInt4WeightsBf16SlowAvx2(__m256 values) noexcept {
  const __m256i bits = _mm256_castps_si256(values);
  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
  const __m256i rounded = _mm256_and_si256(_mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb)),
                                           _mm256_set1_epi32(static_cast<int>(0xffff0000u)));
  const __m256i nonfinite = _mm256_cmpeq_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7f800000)),
                                               _mm256_set1_epi32(0x7f800000));
  const __m256 nan = _mm256_cmp_ps(values, values, _CMP_UNORD_Q);
  values = _mm256_castsi256_ps(_mm256_blendv_epi8(rounded, bits, nonfinite));
  return _mm256_blendv_ps(values, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fc00000)), nan);
}

template <bool ScaleIsBf16>
QMOE_AVX2_LAMBDA_INLINE inline __m256 RoundInt4WeightsAvx2(__m256 values, uint16_t s_bits, float scale) noexcept {
  values = _mm256_mul_ps(values, _mm256_set1_ps(scale));
  // Use if constexpr/else so the BF16 path is discarded (not left unreachable) for FP16 scales; MSVC reports C4702.
  if constexpr (!ScaleIsBf16) {
    (void)s_bits;
    return _mm256_cvtph_ps(_mm256_cvtps_ph(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  } else {
    if ((s_bits & 0x7FFFu) >= 0x7E00u) {
      return RoundInt4WeightsBf16SlowAvx2(values);
    }
    const __m256i bits = _mm256_castps_si256(values);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i rounded = _mm256_and_si256(_mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb)),
                                             _mm256_set1_epi32(static_cast<int>(0xffff0000u)));
    return _mm256_castsi256_ps(rounded);
  }
}

template <int RT, bool WeightsPrepacked, bool ScalesBlockMajor, bool ScaleIsBf16, bool DeferredScale>
void Int4Group8Avx2(const uint8_t* w_base, const uint8_t* next_w_base, const uint16_t* scales,
                    int64_t n_total, int64_t n0, int64_t k,
                    const float* a_reordered, float (&result)[8][RT]) {
  static_assert(RT == 1, "Int4Group8Avx2 is specialized for RT=1 to fit within 16 AVX2 YMM registers");
  const int64_t blocks = k / kBlockSize;
  const int64_t group_stride = kColumnsInterleaved * k / 2;
  const int64_t raw_w_stride = k / 2;
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m256i eight = _mm256_set1_epi32(8);
  __m256 acc0_0 = _mm256_setzero_ps();
  __m256 acc1_0 = _mm256_setzero_ps();
  __m256 acc2_0 = _mm256_setzero_ps();
  __m256 acc3_0 = _mm256_setzero_ps();
  __m256 acc4_0 = _mm256_setzero_ps();
  __m256 acc5_0 = _mm256_setzero_ps();
  __m256 acc6_0 = _mm256_setzero_ps();
  __m256 acc7_0 = _mm256_setzero_ps();

  const uint8_t* w_base1 = WeightsPrepacked ? (w_base + group_stride) : (w_base + 4 * raw_w_stride);
  for (int64_t kb = 0; kb < blocks; ++kb) {
    const uint8_t* tile0 = WeightsPrepacked ? (w_base + (kb >> 1) * 128 + (kb & 1) * 16) : nullptr;
    const uint8_t* tile1 = WeightsPrepacked ? (w_base1 + (kb >> 1) * 128 + (kb & 1) * 16) : nullptr;
    if (next_w_base != nullptr && (kb & 1) == 0) {
      if constexpr (WeightsPrepacked) {
        _mm_prefetch(reinterpret_cast<const char*>(next_w_base + (kb >> 1) * 128), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(next_w_base + group_stride + (kb >> 1) * 128), _MM_HINT_T0);
      }
    }
    const float* a_base = a_reordered + kb * kBlockSize;
    auto step_col = [&](int c, const uint8_t* byte_ptr, __m256& a0) QMOE_AVX2_LAMBDA_INLINE {
      const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(byte_ptr));
      const __m128i lo = _mm_and_si128(x, mask);
      const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask);
      const uint16_t s_bits = ScalesBlockMajor ? scales[kb * n_total + n0 + c] : scales[(n0 + c) * blocks + kb];
      const float s_val = ScaleIsBf16 ? Avx2BFloat16BitsToFloat(s_bits) : Avx2HalfBitsToFloat(s_bits);
      __m256 wl0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight));
      __m256 wh0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight));
      if constexpr (!DeferredScale) {
        wl0 = RoundInt4WeightsAvx2<ScaleIsBf16>(wl0, s_bits, s_val);
        wh0 = RoundInt4WeightsAvx2<ScaleIsBf16>(wh0, s_bits, s_val);
      }
      const __m256 prod0_lo =
          _mm256_fmadd_ps(wl0, _mm256_loadu_ps(a_base + 0), _mm256_mul_ps(wh0, _mm256_loadu_ps(a_base + 16)));
      __m256 wl1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_bsrli_si128(lo, 8)), eight));
      __m256 wh1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_bsrli_si128(hi, 8)), eight));
      if constexpr (!DeferredScale) {
        wl1 = RoundInt4WeightsAvx2<ScaleIsBf16>(wl1, s_bits, s_val);
        wh1 = RoundInt4WeightsAvx2<ScaleIsBf16>(wh1, s_bits, s_val);
      }
      const __m256 prod0_hi =
          _mm256_fmadd_ps(wl1, _mm256_loadu_ps(a_base + 8), _mm256_mul_ps(wh1, _mm256_loadu_ps(a_base + 24)));
      const __m256 sum0 = _mm256_add_ps(prod0_lo, prod0_hi);
      a0 = DeferredScale ? _mm256_fmadd_ps(sum0, _mm256_set1_ps(s_val), a0) : _mm256_add_ps(sum0, a0);
    };
    step_col(0, WeightsPrepacked ? (tile0 + 0 * 32) : (w_base + 0 * raw_w_stride + kb * 16), acc0_0);
    step_col(1, WeightsPrepacked ? (tile0 + 1 * 32) : (w_base + 1 * raw_w_stride + kb * 16), acc1_0);
    step_col(2, WeightsPrepacked ? (tile0 + 2 * 32) : (w_base + 2 * raw_w_stride + kb * 16), acc2_0);
    step_col(3, WeightsPrepacked ? (tile0 + 3 * 32) : (w_base + 3 * raw_w_stride + kb * 16), acc3_0);
    step_col(4, WeightsPrepacked ? (tile1 + 0 * 32) : (w_base + 4 * raw_w_stride + kb * 16), acc4_0);
    step_col(5, WeightsPrepacked ? (tile1 + 1 * 32) : (w_base + 5 * raw_w_stride + kb * 16), acc5_0);
    step_col(6, WeightsPrepacked ? (tile1 + 2 * 32) : (w_base + 6 * raw_w_stride + kb * 16), acc6_0);
    step_col(7, WeightsPrepacked ? (tile1 + 3 * 32) : (w_base + 7 * raw_w_stride + kb * 16), acc7_0);
  }
  result[0][0] = Avx2ReduceAddPs(acc0_0);
  result[1][0] = Avx2ReduceAddPs(acc1_0);
  result[2][0] = Avx2ReduceAddPs(acc2_0);
  result[3][0] = Avx2ReduceAddPs(acc3_0);
  result[4][0] = Avx2ReduceAddPs(acc4_0);
  result[5][0] = Avx2ReduceAddPs(acc5_0);
  result[6][0] = Avx2ReduceAddPs(acc6_0);
  result[7][0] = Avx2ReduceAddPs(acc7_0);
}

template <int RT, bool WeightsPrepacked, bool ScalesBlockMajor, bool ScaleIsBf16, bool DeferredScale>
void Int4Group4Avx2(const uint8_t* w_base, const uint8_t* next_w_base, const uint16_t* scales,
                    int64_t n_total, int64_t n0, int64_t k,
                    const float* a_reordered, float (&result)[4][RT]) {
  static_assert(RT >= 1 && RT <= 4, "Int4Group4Avx2 is specialized for RT=1..4");
  const int64_t blocks = k / kBlockSize;
  const int64_t raw_w_stride = k / 2;
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m256i eight = _mm256_set1_epi32(8);
  __m256 acc0_0 = _mm256_setzero_ps(), acc0_1 = _mm256_setzero_ps(),
         acc0_2 = _mm256_setzero_ps(), acc0_3 = _mm256_setzero_ps();
  __m256 acc1_0 = _mm256_setzero_ps(), acc1_1 = _mm256_setzero_ps(),
         acc1_2 = _mm256_setzero_ps(), acc1_3 = _mm256_setzero_ps();
  __m256 acc2_0 = _mm256_setzero_ps(), acc2_1 = _mm256_setzero_ps(),
         acc2_2 = _mm256_setzero_ps(), acc2_3 = _mm256_setzero_ps();
  __m256 acc3_0 = _mm256_setzero_ps(), acc3_1 = _mm256_setzero_ps(),
         acc3_2 = _mm256_setzero_ps(), acc3_3 = _mm256_setzero_ps();

  for (int64_t kb = 0; kb < blocks; ++kb) {
    const uint8_t* tile = WeightsPrepacked ? (w_base + (kb >> 1) * 128 + (kb & 1) * 16) : nullptr;
    if (next_w_base != nullptr) {
      if constexpr (WeightsPrepacked) {
        if ((kb & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(next_w_base + (kb >> 1) * 128), _MM_HINT_T0);
      } else if ((kb & 3) == 0) {
        const int64_t byte_off = kb * 16;
        for (int c = 0; c < 4; ++c) {
          _mm_prefetch(reinterpret_cast<const char*>(next_w_base + c * raw_w_stride + byte_off), _MM_HINT_T0);
        }
      }
    }
    auto step_col = [&](int c, __m256& a0, __m256& a1, __m256& a2, __m256& a3) QMOE_AVX2_LAMBDA_INLINE {
      const uint8_t* byte_ptr = WeightsPrepacked ? (tile + c * 32) : (w_base + c * raw_w_stride + kb * 16);
      const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(byte_ptr));
      const __m128i lo = _mm_and_si128(x, mask);
      const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask);
      const uint16_t s_bits = ScalesBlockMajor ? scales[kb * n_total + n0 + c] : scales[(n0 + c) * blocks + kb];
      const float s_val = ScaleIsBf16 ? Avx2BFloat16BitsToFloat(s_bits) : Avx2HalfBitsToFloat(s_bits);
      __m256 wl0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight));
      __m256 wh0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight));
      __m256 wl1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_bsrli_si128(lo, 8)), eight));
      __m256 wh1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_bsrli_si128(hi, 8)), eight));
      if constexpr (!DeferredScale) {
        wl0 = RoundInt4WeightsAvx2<ScaleIsBf16>(wl0, s_bits, s_val);
        wh0 = RoundInt4WeightsAvx2<ScaleIsBf16>(wh0, s_bits, s_val);
        wl1 = RoundInt4WeightsAvx2<ScaleIsBf16>(wl1, s_bits, s_val);
        wh1 = RoundInt4WeightsAvx2<ScaleIsBf16>(wh1, s_bits, s_val);
      }
      const __m256 s_vec = _mm256_set1_ps(s_val);
      auto accum_row = [&](int r, __m256& acc) QMOE_AVX2_LAMBDA_INLINE {
        const float* ar_base = a_reordered + r * k + kb * kBlockSize;
        const __m256 prod_lo =
            _mm256_fmadd_ps(wl0, _mm256_loadu_ps(ar_base + 0), _mm256_mul_ps(wh0, _mm256_loadu_ps(ar_base + 16)));
        const __m256 prod_hi =
            _mm256_fmadd_ps(wl1, _mm256_loadu_ps(ar_base + 8), _mm256_mul_ps(wh1, _mm256_loadu_ps(ar_base + 24)));
        const __m256 sum = _mm256_add_ps(prod_lo, prod_hi);
        acc = DeferredScale ? _mm256_fmadd_ps(sum, s_vec, acc) : _mm256_add_ps(sum, acc);
      };
      accum_row(0, a0);
      if constexpr (RT >= 2) {
        accum_row(1, a1);
      } else {
        (void)a1;
      }
      if constexpr (RT >= 3) {
        accum_row(2, a2);
      } else {
        (void)a2;
      }
      if constexpr (RT >= 4) {
        accum_row(3, a3);
      } else {
        (void)a3;
      }
    };
    step_col(0, acc0_0, acc0_1, acc0_2, acc0_3);
    step_col(1, acc1_0, acc1_1, acc1_2, acc1_3);
    step_col(2, acc2_0, acc2_1, acc2_2, acc2_3);
    step_col(3, acc3_0, acc3_1, acc3_2, acc3_3);
  }
  result[0][0] = Avx2ReduceAddPs(acc0_0);
  result[1][0] = Avx2ReduceAddPs(acc1_0);
  result[2][0] = Avx2ReduceAddPs(acc2_0);
  result[3][0] = Avx2ReduceAddPs(acc3_0);
  if constexpr (RT >= 2) {
    result[0][1] = Avx2ReduceAddPs(acc0_1);
    result[1][1] = Avx2ReduceAddPs(acc1_1);
    result[2][1] = Avx2ReduceAddPs(acc2_1);
    result[3][1] = Avx2ReduceAddPs(acc3_1);
  }
  if constexpr (RT >= 3) {
    result[0][2] = Avx2ReduceAddPs(acc0_2);
    result[1][2] = Avx2ReduceAddPs(acc1_2);
    result[2][2] = Avx2ReduceAddPs(acc2_2);
    result[3][2] = Avx2ReduceAddPs(acc3_2);
  }
  if constexpr (RT >= 4) {
    result[0][3] = Avx2ReduceAddPs(acc0_3);
    result[1][3] = Avx2ReduceAddPs(acc1_3);
    result[2][3] = Avx2ReduceAddPs(acc2_3);
    result[3][3] = Avx2ReduceAddPs(acc3_3);
  }
}

template <int RT, bool DeferredScale>
void Int4RowTileAvx2(const uint8_t* weights, const uint16_t* scales, const uint16_t* bias,
                     bool scales_are_block_major, bool weights_are_prepacked,
                     bool scale_is_bf16, bool bias_is_bf16,
                     int64_t n_total, int64_t k, const float* a_reordered,
                     float* out, int64_t out_stride, int64_t n_begin, int64_t n_end) {
  if (n_begin >= n_end) return;
  if (weights_are_prepacked) {
    const int64_t aligned_begin = (n_begin + kColumnsInterleaved - 1) & ~(kColumnsInterleaved - 1);
    const int64_t aligned_end = n_end & ~(kColumnsInterleaved - 1);
    if (aligned_begin >= aligned_end) {
      Int4GemmRange(weights, scales, bias, scales_are_block_major, weights_are_prepacked,
                    scale_is_bf16, bias_is_bf16, n_total, k, a_reordered, RT,
                    out, out_stride, n_begin, n_end, /*force_scalar=*/true, DeferredScale);
      return;
    }
    if (n_begin < aligned_begin) {
      Int4GemmRange(weights, scales, bias, scales_are_block_major, weights_are_prepacked,
                    scale_is_bf16, bias_is_bf16, n_total, k, a_reordered, RT,
                    out, out_stride, n_begin, aligned_begin, /*force_scalar=*/true, DeferredScale);
    }
    const int64_t group_stride = kColumnsInterleaved * k / 2;
    int64_t n0 = aligned_begin;
    if constexpr (RT == 1) {
      for (; n0 + 8 <= aligned_end; n0 += 8) {
        const uint8_t* group = weights + (n0 / kColumnsInterleaved) * group_stride;
        const uint8_t* next_group = (n0 + 16 <= aligned_end) ? (group + 2 * group_stride) : nullptr;
        float result8[8][RT];
        if (scales_are_block_major) {
          if (scale_is_bf16) {
            Int4Group8Avx2<RT, true, true, true, DeferredScale>(group, next_group, scales, n_total, n0, k, a_reordered,
                                                                result8);
          } else {
            Int4Group8Avx2<RT, true, true, false, DeferredScale>(group, next_group, scales, n_total, n0, k, a_reordered,
                                                                 result8);
          }
        } else {
          if (scale_is_bf16) {
            Int4Group8Avx2<RT, true, false, true, DeferredScale>(group, next_group, scales, n_total, n0, k, a_reordered,
                                                                 result8);
          } else {
            Int4Group8Avx2<RT, true, false, false, DeferredScale>(group, next_group, scales, n_total, n0, k,
                                                                  a_reordered, result8);
          }
        }
        for (int c = 0; c < 8; ++c) {
          const float b = (bias != nullptr)
                              ? (bias_is_bf16 ? Avx2BFloat16BitsToFloat(bias[n0 + c]) : Avx2HalfBitsToFloat(bias[n0 + c]))
                              : 0.0f;
          for (int r = 0; r < RT; ++r) out[r * out_stride + (n0 + c - n_begin)] = result8[c][r] + b;
        }
      }
    }
    for (; n0 < aligned_end; n0 += kColumnsInterleaved) {
      const uint8_t* group = weights + (n0 / kColumnsInterleaved) * group_stride;
      const uint8_t* next_group = (n0 + kColumnsInterleaved < aligned_end) ? (group + group_stride) : nullptr;
      float result[4][RT];
      if (scales_are_block_major) {
        if (scale_is_bf16) {
          Int4Group4Avx2<RT, true, true, true, DeferredScale>(group, next_group, scales, n_total, n0, k, a_reordered,
                                                              result);
        } else {
          Int4Group4Avx2<RT, true, true, false, DeferredScale>(group, next_group, scales, n_total, n0, k, a_reordered,
                                                               result);
        }
      } else {
        if (scale_is_bf16) {
          Int4Group4Avx2<RT, true, false, true, DeferredScale>(group, next_group, scales, n_total, n0, k, a_reordered,
                                                               result);
        } else {
          Int4Group4Avx2<RT, true, false, false, DeferredScale>(group, next_group, scales, n_total, n0, k, a_reordered,
                                                                result);
        }
      }
      for (int c = 0; c < 4; ++c) {
        const float b = (bias != nullptr)
                            ? (bias_is_bf16 ? Avx2BFloat16BitsToFloat(bias[n0 + c]) : Avx2HalfBitsToFloat(bias[n0 + c]))
                            : 0.0f;
        for (int r = 0; r < RT; ++r) out[r * out_stride + (n0 + c - n_begin)] = result[c][r] + b;
      }
    }
    if (aligned_end < n_end) {
      Int4GemmRange(weights, scales, bias, scales_are_block_major, weights_are_prepacked, scale_is_bf16, bias_is_bf16,
                    n_total, k, a_reordered, RT, out + (aligned_end - n_begin), out_stride, aligned_end, n_end,
                    /*force_scalar=*/true, DeferredScale);
    }
  } else {
    const int64_t raw_w_stride = k / 2;
    int64_t n0 = n_begin;
    for (; n0 + 4 <= n_end; n0 += 4) {
      const uint8_t* w_base = weights + n0 * raw_w_stride;
      const uint8_t* next_w = (n0 + 8 <= n_end) ? (weights + (n0 + 4) * raw_w_stride) : nullptr;
      float result[4][RT];
      if (scales_are_block_major) {
        if (scale_is_bf16) {
          Int4Group4Avx2<RT, false, true, true, DeferredScale>(w_base, next_w, scales, n_total, n0, k, a_reordered,
                                                               result);
        } else {
          Int4Group4Avx2<RT, false, true, false, DeferredScale>(w_base, next_w, scales, n_total, n0, k, a_reordered,
                                                                result);
        }
      } else {
        if (scale_is_bf16) {
          Int4Group4Avx2<RT, false, false, true, DeferredScale>(w_base, next_w, scales, n_total, n0, k, a_reordered,
                                                                result);
        } else {
          Int4Group4Avx2<RT, false, false, false, DeferredScale>(w_base, next_w, scales, n_total, n0, k, a_reordered,
                                                                 result);
        }
      }
      for (int c = 0; c < 4; ++c) {
        const float b = (bias != nullptr)
                            ? (bias_is_bf16 ? Avx2BFloat16BitsToFloat(bias[n0 + c]) : Avx2HalfBitsToFloat(bias[n0 + c]))
                            : 0.0f;
        for (int r = 0; r < RT; ++r) out[r * out_stride + (n0 + c - n_begin)] = result[c][r] + b;
      }
    }
    if (n0 < n_end) {
      Int4GemmRange(weights, scales, bias, scales_are_block_major, weights_are_prepacked,
                    scale_is_bf16, bias_is_bf16, n_total, k, a_reordered, RT,
                    out + (n0 - n_begin), out_stride, n0, n_end, /*force_scalar=*/true, DeferredScale);
    }
  }
}

template <bool DeferredScale>
void Avx2Int4GemmRangeImpl(const uint8_t* weights, const uint16_t* scales, const uint16_t* bias,
                           bool scales_are_block_major, bool weights_are_prepacked,
                           bool scale_is_bf16, bool bias_is_bf16,
                           int64_t n_total, int64_t k, const float* a_reordered, int64_t m,
                           float* out, int64_t out_stride, int64_t n_begin, int64_t n_end) {
  int64_t r = 0;
  while (r < m) {
    const int64_t left = m - r;
    const float* ar = a_reordered + r * k;
    float* orow = out + r * out_stride;
    if (left >= 4) {
      Int4RowTileAvx2<4, DeferredScale>(weights, scales, bias, scales_are_block_major, weights_are_prepacked,
                                        scale_is_bf16, bias_is_bf16, n_total, k, ar, orow, out_stride, n_begin, n_end);
      r += 4;
    } else if (left == 3) {
      Int4RowTileAvx2<3, DeferredScale>(weights, scales, bias, scales_are_block_major, weights_are_prepacked,
                                        scale_is_bf16, bias_is_bf16, n_total, k, ar, orow, out_stride, n_begin, n_end);
      r += 3;
    } else if (left == 2) {
      Int4RowTileAvx2<2, DeferredScale>(weights, scales, bias, scales_are_block_major, weights_are_prepacked,
                                        scale_is_bf16, bias_is_bf16, n_total, k, ar, orow, out_stride, n_begin, n_end);
      r += 2;
    } else {
      Int4RowTileAvx2<1, DeferredScale>(weights, scales, bias, scales_are_block_major, weights_are_prepacked,
                                        scale_is_bf16, bias_is_bf16, n_total, k, ar, orow, out_stride, n_begin, n_end);
      r += 1;
    }
  }
}

void Avx2Int4GemmRange(const uint8_t* weights, const uint16_t* scales, const uint16_t* bias,
                       bool scales_are_block_major, bool weights_are_prepacked,
                       bool scale_is_bf16, bool bias_is_bf16,
                       int64_t n_total, int64_t k, const float* a_reordered, int64_t m,
                       float* out, int64_t out_stride, int64_t n_begin, int64_t n_end, bool deferred_scale) {
  if (deferred_scale) {
    Avx2Int4GemmRangeImpl<true>(weights, scales, bias, scales_are_block_major, weights_are_prepacked, scale_is_bf16,
                                bias_is_bf16, n_total, k, a_reordered, m, out, out_stride, n_begin, n_end);
  } else {
    Avx2Int4GemmRangeImpl<false>(weights, scales, bias, scales_are_block_major, weights_are_prepacked, scale_is_bf16,
                                 bias_is_bf16, n_total, k, a_reordered, m, out, out_stride, n_begin, n_end);
  }
}

void Avx2GemmRange(const uint8_t* weights, const uint16_t* scales, const uint16_t* bias, int64_t n_total, int64_t k,
                   const float* a, int64_t m, float* out, int64_t out_stride, int64_t n_begin, int64_t n_end) {
  Avx2Int4GemmRange(weights, scales, bias, /*scales_are_block_major=*/true, /*weights_are_prepacked=*/true,
                    /*scale_is_bf16=*/false, /*bias_is_bf16=*/false, n_total, k, a, m,
                    out, out_stride, n_begin, n_end, /*deferred_scale=*/true);
}

void Avx2ReorderNvfp4Row(const float* src, float* dst, int64_t k) noexcept {
  const int64_t k_pairs = k / 32;
  for (int64_t kp = 0; kp < k_pairs; ++kp) {
    const float* s = src + kp * 32;
    float* d = dst + kp * 32;
    const __m256 v0 = _mm256_loadu_ps(s + 0);
    const __m256 v1 = _mm256_loadu_ps(s + 8);
    const __m256 v2 = _mm256_loadu_ps(s + 16);
    const __m256 v3 = _mm256_loadu_ps(s + 24);
    const __m256 e0 = _mm256_castpd_ps(
        _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8));
    const __m256 o0 = _mm256_castpd_ps(
        _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));
    const __m256 e1 = _mm256_castpd_ps(
        _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8));
    const __m256 o1 = _mm256_castpd_ps(
        _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v2, v3, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));
    _mm256_storeu_ps(d + 0, e0);
    _mm256_storeu_ps(d + 8, e1);
    _mm256_storeu_ps(d + 16, o0);
    _mm256_storeu_ps(d + 24, o1);
  }
}

namespace {

alignas(32) constexpr float kAvx2Fp4Mag8[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline __m256 Avx2RoundFp16Vec(__m256 v) noexcept {
  return _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}

const float* GetAvx2E4M3Table() noexcept {
  static const auto table = []() {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = DecodeFloat8E4M3FN(static_cast<uint8_t>(i));
    return t;
  }();
  return table.data();
}

const float* GetAvx2E8M0Table() noexcept {
  static const auto table = []() {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = DecodeFloat8E8M0(static_cast<uint8_t>(i));
    return t;
  }();
  return table.data();
}

struct Avx2ScaleFp4LutEntry {
  uint64_t key = ~uint64_t{0};
  alignas(32) __m256 lut8[256];
};

struct Avx2ScaleFp4LutTls {
  static constexpr size_t kWays = 16;
  Avx2ScaleFp4LutEntry ways[kWays]{};
};

inline const __m256* GetOrBuildAvx2Fp4Lut8(bool is_mxfp4, float global_scale, bool round_scale_bf16) noexcept {
  thread_local Avx2ScaleFp4LutTls tls{};
  uint32_t gs_bits = 0;
  std::memcpy(&gs_bits, &global_scale, sizeof(gs_bits));
  const uint64_t key = (static_cast<uint64_t>(gs_bits) << 2) |
                       (is_mxfp4 ? uint64_t{2} : uint64_t{0}) |
                       (round_scale_bf16 ? uint64_t{1} : uint64_t{0});
  const size_t slot = static_cast<size_t>(((gs_bits * 2654435761u) >> 28) ^ (key & 3u)) & (Avx2ScaleFp4LutTls::kWays - 1);
  Avx2ScaleFp4LutEntry& entry = tls.ways[slot];
  if (entry.key == key) {
    return entry.lut8;
  }
  const float* base_lut = is_mxfp4 ? GetAvx2E8M0Table() : GetAvx2E4M3Table();
  const __m256 mag8 = _mm256_load_ps(kAvx2Fp4Mag8);
  const __m256 gs_v = _mm256_set1_ps(global_scale);
  alignas(32) float rounded_scales[256];
  for (int i = 0; i < 256; i += 8) {
    const __m256 raw_v = _mm256_mul_ps(_mm256_loadu_ps(base_lut + i), gs_v);
    const __m256 rnd_v = round_scale_bf16 ? Avx2RoundBf16Vec(raw_v) : Avx2RoundFp16Vec(raw_v);
    _mm256_store_ps(rounded_scales + i, rnd_v);
  }
  if (round_scale_bf16) {
    for (int i = 0; i < 256; ++i) {
      entry.lut8[i] = Avx2RoundBf16Vec(_mm256_mul_ps(mag8, _mm256_set1_ps(rounded_scales[i])));
    }
  } else {
    for (int i = 0; i < 256; ++i) {
      entry.lut8[i] = Avx2RoundFp16Vec(_mm256_mul_ps(mag8, _mm256_set1_ps(rounded_scales[i])));
    }
  }
  entry.key = key;
  return entry.lut8;
}

inline void UnpackFp4Bytes8Avx2(const uint8_t* ptr8, __m256 lut, __m256i mask7, __m256i mask8,
                                __m256& out_lo, __m256& out_hi) noexcept {
  const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr8));
  const __m256i u32 = _mm256_cvtepu8_epi32(raw8);
  const __m256i lo_mag = _mm256_and_si256(u32, mask7);
  const __m256i lo_sgn = _mm256_slli_epi32(_mm256_and_si256(u32, mask8), 28);
  out_lo = _mm256_xor_ps(_mm256_permutevar8x32_ps(lut, lo_mag), _mm256_castsi256_ps(lo_sgn));
  const __m256i hi_u32 = _mm256_srli_epi32(u32, 4);
  const __m256i hi_mag = _mm256_and_si256(hi_u32, mask7);
  const __m256i hi_sgn = _mm256_slli_epi32(_mm256_and_si256(hi_u32, mask8), 28);
  out_hi = _mm256_xor_ps(_mm256_permutevar8x32_ps(lut, hi_mag), _mm256_castsi256_ps(hi_sgn));
}

template <int Cols, int RT, bool IsMxfp4>
void Fp4GroupAvx2(const uint8_t* w_base, const uint8_t* next_w_base, const uint8_t* s_base,
                  const __m256* lut8, int64_t k, const float* a_reordered, float (&result)[Cols][RT]) noexcept {
  static_assert((Cols == 4 && (RT == 1 || RT == 2)) || (Cols == 2 && (RT == 3 || RT == 4)),
                "Fp4GroupAvx2 keeps Cols*RT <= 8 so all accumulators stay in YMM registers");
  const int64_t k_pairs = k / 32;
  const int64_t w_stride = k / 2;
  const int64_t s_stride = IsMxfp4 ? (k / 32) : (k / 16);
  const __m256i mask7 = _mm256_set1_epi32(0x07);
  const __m256i mask8 = _mm256_set1_epi32(0x08);

  __m256 acc[Cols][RT];
  for (int c = 0; c < Cols; ++c) {
    for (int r = 0; r < RT; ++r) {
      acc[c][r] = _mm256_setzero_ps();
    }
  }

  for (int64_t kp = 0; kp < k_pairs; ++kp) {
    if (next_w_base != nullptr && (kp & 3) == 0) {
      for (int c = 0; c < Cols; ++c) {
        _mm_prefetch(reinterpret_cast<const char*>(next_w_base + c * w_stride + kp * 16), _MM_HINT_T0);
      }
    }
    __m256 al0[RT], ah0[RT], al1[RT], ah1[RT];
    for (int r = 0; r < RT; ++r) {
      const float* ar = a_reordered + r * k + kp * 32;
      al0[r] = _mm256_loadu_ps(ar + 0);
      al1[r] = _mm256_loadu_ps(ar + 8);
      ah0[r] = _mm256_loadu_ps(ar + 16);
      ah1[r] = _mm256_loadu_ps(ar + 24);
    }
    for (int c = 0; c < Cols; ++c) {
      const uint8_t* w_ptr = w_base + c * w_stride + kp * 16;
      const uint8_t* s_ptr = s_base + c * s_stride;
      const __m256 lut0 = lut8[IsMxfp4 ? s_ptr[kp] : s_ptr[kp * 2]];
      const __m256 lut1 = IsMxfp4 ? lut0 : lut8[s_ptr[kp * 2 + 1]];
      __m256 wl0, wh0, wl1, wh1;
      UnpackFp4Bytes8Avx2(w_ptr + 0, lut0, mask7, mask8, wl0, wh0);
      UnpackFp4Bytes8Avx2(w_ptr + 8, lut1, mask7, mask8, wl1, wh1);
      for (int r = 0; r < RT; ++r) {
        acc[c][r] = _mm256_fmadd_ps(wl0, al0[r], acc[c][r]);
        acc[c][r] = _mm256_fmadd_ps(wh0, ah0[r], acc[c][r]);
        acc[c][r] = _mm256_fmadd_ps(wl1, al1[r], acc[c][r]);
        acc[c][r] = _mm256_fmadd_ps(wh1, ah1[r], acc[c][r]);
      }
    }
  }

  for (int c = 0; c < Cols; ++c) {
    for (int r = 0; r < RT; ++r) {
      result[c][r] = Avx2ReduceAddPs(acc[c][r]);
    }
  }
}

template <int RT, bool IsMxfp4>
void Fp4RowTileAvx2(const uint8_t* weights, const uint8_t* block_scales, float global_scale,
                    const uint16_t* bias, bool bias_is_bf16, int64_t n_total, int64_t k,
                    const float* a_reordered, float* out, int64_t out_stride,
                    int64_t n_begin, int64_t n_end, bool round_scale_bf16) {
  if (n_begin >= n_end) return;
  const __m256* lut8 = GetOrBuildAvx2Fp4Lut8(IsMxfp4, global_scale, round_scale_bf16);
  const int64_t w_stride = k / 2;
  const int64_t s_stride = IsMxfp4 ? (k / 32) : (k / 16);
  constexpr int kStepCols = (RT <= 2) ? 4 : 2;
  int64_t n0 = n_begin;
  for (; n0 + kStepCols <= n_end; n0 += kStepCols) {
    const uint8_t* w_base = weights + n0 * w_stride;
    const uint8_t* next_w = (n0 + 2 * kStepCols <= n_end) ? (weights + (n0 + kStepCols) * w_stride) : nullptr;
    const uint8_t* s_base = block_scales + n0 * s_stride;
    float result[kStepCols][RT];
    Fp4GroupAvx2<kStepCols, RT, IsMxfp4>(w_base, next_w, s_base, lut8, k, a_reordered, result);
    for (int c = 0; c < kStepCols; ++c) {
      const float b = (bias != nullptr)
                          ? (bias_is_bf16 ? Avx2BFloat16BitsToFloat(bias[n0 + c]) : Avx2HalfBitsToFloat(bias[n0 + c]))
                          : 0.0f;
      for (int r = 0; r < RT; ++r) {
        out[r * out_stride + (n0 + c - n_begin)] = result[c][r] + b;
      }
    }
  }
  if (n0 < n_end) {
    if constexpr (IsMxfp4) {
      Mxfp4GemmRange(weights, block_scales, global_scale, bias, bias_is_bf16, n_total, k, a_reordered, RT,
                     out + (n0 - n_begin), out_stride, n0, n_end, /*force_scalar=*/true, round_scale_bf16);
    } else {
      Nvfp4GemmRange(weights, block_scales, global_scale, bias, bias_is_bf16, n_total, k, a_reordered, RT,
                     out + (n0 - n_begin), out_stride, n0, n_end, /*force_scalar=*/true, round_scale_bf16);
    }
  }
}

template <bool IsMxfp4>
void Avx2Fp4GemmRangeImpl(const uint8_t* weights, const uint8_t* block_scales, float global_scale,
                          const uint16_t* bias, bool bias_is_bf16, int64_t n_total, int64_t k,
                          const float* a_reordered, int64_t m, float* out, int64_t out_stride,
                          int64_t n_begin, int64_t n_end, bool round_scale_bf16) {
  int64_t r = 0;
  while (r < m) {
    const int64_t left = m - r;
    const float* ar = a_reordered + r * k;
    float* orow = out + r * out_stride;
    if (left >= 4) {
      Fp4RowTileAvx2<4, IsMxfp4>(weights, block_scales, global_scale, bias, bias_is_bf16, n_total, k, ar, orow,
                                 out_stride, n_begin, n_end, round_scale_bf16);
      r += 4;
    } else if (left == 3) {
      Fp4RowTileAvx2<3, IsMxfp4>(weights, block_scales, global_scale, bias, bias_is_bf16, n_total, k, ar, orow,
                                 out_stride, n_begin, n_end, round_scale_bf16);
      r += 3;
    } else if (left == 2) {
      Fp4RowTileAvx2<2, IsMxfp4>(weights, block_scales, global_scale, bias, bias_is_bf16, n_total, k, ar, orow,
                                 out_stride, n_begin, n_end, round_scale_bf16);
      r += 2;
    } else {
      Fp4RowTileAvx2<1, IsMxfp4>(weights, block_scales, global_scale, bias, bias_is_bf16, n_total, k, ar, orow,
                                 out_stride, n_begin, n_end, round_scale_bf16);
      r += 1;
    }
  }
}

}  // namespace

void Avx2Nvfp4GemmRange(const uint8_t* weights, const uint8_t* block_scales, float global_scale,
                        const uint16_t* bias, bool bias_is_bf16, int64_t n_total, int64_t k,
                        const float* a_reordered, int64_t m, float* out, int64_t out_stride,
                        int64_t n_begin, int64_t n_end, bool round_scale_bf16) {
  Avx2Fp4GemmRangeImpl<false>(weights, block_scales, global_scale, bias, bias_is_bf16, n_total, k, a_reordered, m,
                              out, out_stride, n_begin, n_end, round_scale_bf16);
}

void Avx2Mxfp4GemmRange(const uint8_t* weights, const uint8_t* block_scales, float global_scale,
                        const uint16_t* bias, bool bias_is_bf16, int64_t n_total, int64_t k,
                        const float* a_reordered, int64_t m, float* out, int64_t out_stride,
                        int64_t n_begin, int64_t n_end, bool round_scale_bf16) {
  Avx2Fp4GemmRangeImpl<true>(weights, block_scales, global_scale, bias, bias_is_bf16, n_total, k, a_reordered, m,
                             out, out_stride, n_begin, n_end, round_scale_bf16);
}

namespace {

inline void Avx2Interleave8x2(__m256 a, __m256 b, __m256& out_lo, __m256& out_hi) noexcept {
  const __m256 u0 = _mm256_unpacklo_ps(a, b);
  const __m256 u1 = _mm256_unpackhi_ps(a, b);
  out_lo = _mm256_permute2f128_ps(u0, u1, 0x20);
  out_hi = _mm256_permute2f128_ps(u0, u1, 0x31);
}

inline __m256 Avx2ExpVec8(__m256 x) noexcept {
  // Cody-Waite range reduction x = n * ln2 + r, |r| <= ln2 / 2, degree-7 minimax polynomial (~0.50 ULP).
  const __m256 min_x = _mm256_set1_ps(-103.9720840454f);
  const __m256 max_x = _mm256_set1_ps(88.72283905f);
  const __m256 x_clamped = _mm256_min_ps(_mm256_max_ps(x, min_x), max_x);
  const __m256 inv_ln2 = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(x_clamped, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x_clamped));

  __m256 p = _mm256_set1_ps(1.98756915e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.39819995e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33345190e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16657959e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666657e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000012e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

  // Split integer exponent n = n1 + n2 so both 2^n1 and 2^n2 are normal IEEE-754 floats across [-150, 128].
  const __m256i ni = _mm256_cvtps_epi32(n);
  const __m256i n1 = _mm256_srai_epi32(ni, 1);
  const __m256i n2 = _mm256_sub_epi32(ni, n1);
  const __m256i bias = _mm256_set1_epi32(127);
  const __m256 pow2_1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, bias), 23));
  const __m256 pow2_2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, bias), 23));
  const __m256 res = _mm256_mul_ps(_mm256_mul_ps(p, pow2_1), pow2_2);

  const __m256 underflow = _mm256_cmp_ps(x, min_x, _CMP_LT_OQ);
  const __m256 overflow = _mm256_cmp_ps(x, max_x, _CMP_GT_OQ);
  const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
  __m256 out = _mm256_blendv_ps(res, _mm256_setzero_ps(), underflow);
  out = _mm256_blendv_ps(out, _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000)), overflow);
  return _mm256_blendv_ps(out, x, is_nan);
}

inline __m256 Avx2TanhVec8(__m256 x) noexcept {
  const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256 sign = _mm256_and_ps(x, sign_mask);
  const __m256 ax = _mm256_andnot_ps(sign_mask, x);
  // For |x| < 0.0625, x * (1 - x^2 / 3) avoids exp(2 * |x|) - 1 cancellation while staying within 0.5 ULP.
  const __m256 x2 = _mm256_mul_ps(x, x);
  const __m256 small_approx =
      _mm256_fnmadd_ps(_mm256_mul_ps(x, x2), _mm256_set1_ps(1.0f / 3.0f), x);
  const __m256 clamped_2ax = _mm256_min_ps(_mm256_set1_ps(20.0f), _mm256_add_ps(ax, ax));
  const __m256 e2 = Avx2ExpVec8(clamped_2ax);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 large_t = _mm256_or_ps(_mm256_div_ps(_mm256_sub_ps(e2, one), _mm256_add_ps(e2, one)), sign);
  const __m256 use_small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0625f), _CMP_LT_OQ);
  const __m256 res = _mm256_blendv_ps(large_t, small_approx, use_small);
  return _mm256_blendv_ps(res, x, is_nan);
}

inline __m256 Avx2EvalSwiGlu8(__m256 gate, __m256 up, float alpha, float beta, float limit,
                              bool has_limit, bool bf16_out, bool fp16_out,
                              bool zero_inf_silu_limit) noexcept {
  if (has_limit) {
    const __m256 vlim = _mm256_set1_ps(limit);
    const __m256 vnlim = _mm256_set1_ps(-limit);
    // Ordered comparisons keep unordered (NaN) lanes unchanged, matching scalar std::min / std::clamp.
    gate = _mm256_blendv_ps(gate, vlim, _mm256_cmp_ps(gate, vlim, _CMP_GT_OQ));
    up = _mm256_blendv_ps(up, vlim, _mm256_cmp_ps(up, vlim, _CMP_GT_OQ));
    up = _mm256_blendv_ps(up, vnlim, _mm256_cmp_ps(up, vnlim, _CMP_LT_OQ));
  }
  const __m256 neg_ag = _mm256_mul_ps(_mm256_set1_ps(-alpha), gate);
  const __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), Avx2ExpVec8(neg_ag));
  __m256 silu = _mm256_div_ps(gate, denom);
  if (zero_inf_silu_limit) {
    const __m256 pos_inf = _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000));
    const __m256 neg_inf = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0xFF800000u)));
    if (alpha > 0.0f) {
      silu = _mm256_blendv_ps(silu, _mm256_setzero_ps(), _mm256_cmp_ps(gate, neg_inf, _CMP_EQ_OQ));
    } else if (alpha < 0.0f) {
      silu = _mm256_blendv_ps(silu, _mm256_setzero_ps(), _mm256_cmp_ps(gate, pos_inf, _CMP_EQ_OQ));
    }
  }
  const __m256 act = _mm256_mul_ps(silu, _mm256_add_ps(up, _mm256_set1_ps(beta)));
  if (bf16_out) return Avx2RoundBf16Vec(act);
  if (fp16_out) return Avx2RoundFp16Vec(act);
  return act;
}

}  // namespace

void Avx2Nvfp4SwiGlu32Pairs(const float* tmp_row, const float* bias_f32, const SwiGluParams& swiglu,
                            bool bf16_boundaries, bool fp16_boundaries, float* dst32) noexcept {
  const bool has_limit = !swiglu.is_situ && std::isfinite(swiglu.limit);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 v_alpha = _mm256_set1_ps(swiglu.alpha);
  const __m256 v_inv_alpha = (swiglu.alpha != 0.0f) ? _mm256_set1_ps(1.0f / swiglu.alpha) : _mm256_setzero_ps();
  const __m256 v_beta = _mm256_set1_ps(swiglu.beta);
  const __m256 v_inv_beta = (swiglu.beta > 0.0f) ? _mm256_set1_ps(1.0f / swiglu.beta) : _mm256_setzero_ps();
  const __m256 v_neg_alpha = _mm256_set1_ps(-swiglu.alpha);
  const __m256 v_lim = _mm256_set1_ps(swiglu.limit);
  const __m256 v_nlim = _mm256_set1_ps(-swiglu.limit);

  auto eval8 = [&](int p0) -> __m256 {
    __m256 v0 = _mm256_loadu_ps(tmp_row + 2 * p0);
    __m256 v1 = _mm256_loadu_ps(tmp_row + 2 * p0 + 8);
    if (bias_f32 != nullptr) {
      v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bias_f32 + 2 * p0));
      v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bias_f32 + 2 * p0 + 8));
    }
    const __m256 lo = _mm256_permute2f128_ps(v0, v1, 0x20);
    const __m256 hi = _mm256_permute2f128_ps(v0, v1, 0x31);
    __m256 gate = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
    __m256 up = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1));
    __m256 act;
    if (swiglu.is_situ) {
      const __m256 sig_g = _mm256_div_ps(one, _mm256_add_ps(one, Avx2ExpVec8(_mm256_sub_ps(_mm256_setzero_ps(), gate))));
      const __m256 act_g = _mm256_mul_ps(_mm256_mul_ps(v_alpha, Avx2TanhVec8(_mm256_mul_ps(gate, v_inv_alpha))), sig_g);
      const __m256 act_u = (swiglu.beta > 0.0f)
                               ? _mm256_mul_ps(v_beta, Avx2TanhVec8(_mm256_mul_ps(up, v_inv_beta)))
                               : up;
      act = _mm256_mul_ps(act_g, act_u);
    } else {
      if (has_limit) {
        gate = _mm256_min_ps(v_lim, gate);
        up = _mm256_min_ps(v_lim, _mm256_max_ps(v_nlim, up));
      }
      const __m256 silu = _mm256_div_ps(gate, _mm256_add_ps(one, Avx2ExpVec8(_mm256_mul_ps(v_neg_alpha, gate))));
      act = _mm256_mul_ps(silu, _mm256_add_ps(up, v_beta));
    }
    if (bf16_boundaries) return Avx2RoundBf16Vec(act);
    if (fp16_boundaries) return Avx2RoundFp16Vec(act);
    return act;
  };

  const __m256 a0 = eval8(0);
  const __m256 a1 = eval8(8);
  const __m256 a2 = eval8(16);
  const __m256 a3 = eval8(24);
  const __m256 e0 = _mm256_castpd_ps(
      _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a0, a1, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8));
  const __m256 o0 = _mm256_castpd_ps(
      _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a0, a1, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));
  const __m256 e1 = _mm256_castpd_ps(
      _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a2, a3, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8));
  const __m256 o1 = _mm256_castpd_ps(
      _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a2, a3, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));
  _mm256_storeu_ps(dst32 + 0, e0);
  _mm256_storeu_ps(dst32 + 8, e1);
  _mm256_storeu_ps(dst32 + 16, o0);
  _mm256_storeu_ps(dst32 + 24, o1);
}

void Avx2ReorderInt4Row(const float* src, float* dst, int64_t k) noexcept {
  for (int64_t off = 0; off < k; off += 32) {
    const __m256 a0 = _mm256_loadu_ps(src + off + 0);
    const __m256 a1 = _mm256_loadu_ps(src + off + 8);
    const __m256 b0 = _mm256_loadu_ps(src + off + 16);
    const __m256 b1 = _mm256_loadu_ps(src + off + 24);
    __m256 d0, d1, d2, d3;
    Avx2Interleave8x2(a0, b0, d0, d1);
    Avx2Interleave8x2(a1, b1, d2, d3);
    _mm256_storeu_ps(dst + off + 0, d0);
    _mm256_storeu_ps(dst + off + 8, d1);
    _mm256_storeu_ps(dst + off + 16, d2);
    _mm256_storeu_ps(dst + off + 24, d3);
  }
}

void Avx2ReorderInt2Row(const float* src, float* dst, int64_t k) noexcept {
  for (int64_t off = 0; off < k; off += 64) {
    const __m256 v0 = _mm256_loadu_ps(src + off + 0);
    const __m256 v1 = _mm256_loadu_ps(src + off + 8);
    const __m256 v2 = _mm256_loadu_ps(src + off + 16);
    const __m256 v3 = _mm256_loadu_ps(src + off + 24);
    const __m256 v4 = _mm256_loadu_ps(src + off + 32);
    const __m256 v5 = _mm256_loadu_ps(src + off + 40);
    const __m256 v6 = _mm256_loadu_ps(src + off + 48);
    const __m256 v7 = _mm256_loadu_ps(src + off + 56);
    __m256 d0, d1, d2, d3, d4, d5, d6, d7;
    Avx2Interleave8x2(v0, v4, d0, d1);
    Avx2Interleave8x2(v1, v5, d2, d3);
    Avx2Interleave8x2(v2, v6, d4, d5);
    Avx2Interleave8x2(v3, v7, d6, d7);
    _mm256_storeu_ps(dst + off + 0, d0);
    _mm256_storeu_ps(dst + off + 8, d1);
    _mm256_storeu_ps(dst + off + 16, d2);
    _mm256_storeu_ps(dst + off + 24, d3);
    _mm256_storeu_ps(dst + off + 32, d4);
    _mm256_storeu_ps(dst + off + 40, d5);
    _mm256_storeu_ps(dst + off + 48, d6);
    _mm256_storeu_ps(dst + off + 56, d7);
  }
}

// out_order: 0 = natural, 1 = prepacked INT4 (32-block interleave), 2 = prepacked INT2 (64-block interleave).
void Avx2SwiGluInterleavedPairs(const float* row_tmp, const uint16_t* bias_u16, bool bias_is_bf16,
                                bool round_proj_before_bias, int64_t pair_count,
                                float alpha, float beta, float limit,
                                bool bf16_boundaries, bool fp16_boundaries,
                                int out_order, float* dst, bool zero_inf_silu_limit) noexcept {
  const bool has_limit = std::isfinite(limit);

  auto eval8 = [&](int64_t p0) -> __m256 {
    __m256 v0 = _mm256_loadu_ps(row_tmp + 2 * p0);
    __m256 v1 = _mm256_loadu_ps(row_tmp + 2 * p0 + 8);
    if (round_proj_before_bias) {
      if (bf16_boundaries) {
        v0 = Avx2RoundBf16Vec(v0);
        v1 = Avx2RoundBf16Vec(v1);
      } else if (fp16_boundaries) {
        v0 = Avx2RoundFp16Vec(v0);
        v1 = Avx2RoundFp16Vec(v1);
      }
    }
    if (bias_u16 != nullptr) {
      __m256 b0, b1;
      if (bias_is_bf16) {
        b0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bias_u16 + 2 * p0))), 16));
        b1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bias_u16 + 2 * p0 + 8))), 16));
      } else {
        b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bias_u16 + 2 * p0)));
        b1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bias_u16 + 2 * p0 + 8)));
      }
      v0 = _mm256_add_ps(v0, b0);
      v1 = _mm256_add_ps(v1, b1);
    }
    const __m256 lo = _mm256_permute2f128_ps(v0, v1, 0x20);
    const __m256 hi = _mm256_permute2f128_ps(v0, v1, 0x31);
    const __m256 gate = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
    const __m256 up = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1));
    return Avx2EvalSwiGlu8(gate, up, alpha, beta, limit, has_limit, bf16_boundaries, fp16_boundaries,
                           zero_inf_silu_limit);
  };

  if (out_order == 2) {
    for (int64_t p0 = 0; p0 < pair_count; p0 += 64) {
      const __m256 a0 = eval8(p0 + 0);
      const __m256 a1 = eval8(p0 + 8);
      const __m256 a2 = eval8(p0 + 16);
      const __m256 a3 = eval8(p0 + 24);
      const __m256 a4 = eval8(p0 + 32);
      const __m256 a5 = eval8(p0 + 40);
      const __m256 a6 = eval8(p0 + 48);
      const __m256 a7 = eval8(p0 + 56);
      __m256 d0, d1, d2, d3, d4, d5, d6, d7;
      Avx2Interleave8x2(a0, a4, d0, d1);
      Avx2Interleave8x2(a1, a5, d2, d3);
      Avx2Interleave8x2(a2, a6, d4, d5);
      Avx2Interleave8x2(a3, a7, d6, d7);
      _mm256_storeu_ps(dst + p0 + 0, d0);
      _mm256_storeu_ps(dst + p0 + 8, d1);
      _mm256_storeu_ps(dst + p0 + 16, d2);
      _mm256_storeu_ps(dst + p0 + 24, d3);
      _mm256_storeu_ps(dst + p0 + 32, d4);
      _mm256_storeu_ps(dst + p0 + 40, d5);
      _mm256_storeu_ps(dst + p0 + 48, d6);
      _mm256_storeu_ps(dst + p0 + 56, d7);
    }
  } else if (out_order == 1) {
    for (int64_t p0 = 0; p0 < pair_count; p0 += 32) {
      const __m256 a0 = eval8(p0 + 0);
      const __m256 a1 = eval8(p0 + 8);
      const __m256 a2 = eval8(p0 + 16);
      const __m256 a3 = eval8(p0 + 24);
      __m256 d0, d1, d2, d3;
      Avx2Interleave8x2(a0, a2, d0, d1);
      Avx2Interleave8x2(a1, a3, d2, d3);
      _mm256_storeu_ps(dst + p0 + 0, d0);
      _mm256_storeu_ps(dst + p0 + 8, d1);
      _mm256_storeu_ps(dst + p0 + 16, d2);
      _mm256_storeu_ps(dst + p0 + 24, d3);
    }
  } else {
    for (int64_t p0 = 0; p0 < pair_count; p0 += 8) {
      _mm256_storeu_ps(dst + p0, eval8(p0));
    }
  }
}

}  // namespace detail
}  // namespace qmoe_shared
}  // namespace contrib
}  // namespace onnxruntime

#if defined(QMOE_SHARED_POP_AVX2_GCC_TARGET)
#pragma GCC pop_options
#undef QMOE_SHARED_POP_AVX2_GCC_TARGET
#endif

#if defined(QMOE_SHARED_POP_AVX2_CLANG_TARGET)
#pragma clang attribute pop
#undef QMOE_SHARED_POP_AVX2_CLANG_TARGET
#endif

#endif  // QMOE_COMPILER_SUPPORTS_AVX2
