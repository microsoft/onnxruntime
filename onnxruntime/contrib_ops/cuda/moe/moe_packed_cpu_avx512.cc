// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// AVX-512 + AVX-512VNNI (_mm512_dpbusd_epi32) GGUF Q8 cold-expert kernels for MoEPacked CPU/GPU offload.
// Compiled in a dedicated translation unit (/arch:AVX512 on MSVC, target pragma on GCC/Clang). Callers dispatch here
// only after CpuHasAvx512Vnni() returns true; that check lives in moe_packed.cc, which is built for the baseline ISA.
// Code in this file may contain AVX-512 instructions anywhere, so it calls only functions with internal linkage: an
// out-of-line copy of a shared inline function emitted here could be the one the linker keeps for every caller.

#include "contrib_ops/cuda/moe/moe_packed_cpu.h"

#if ORT_MOE_PACKED_CPU_X86_64

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,bmi2,fma,f16c")
#define MOE_PACKED_POP_AVX512_GCC_TARGET 1
#endif

#include <immintrin.h>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,bmi2,fma,f16c"))), apply_to = function)
#define MOE_PACKED_POP_AVX512_CLANG_TARGET 1
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define MOE_PACKED_AVX512_INLINE [[msvc::forceinline]] inline
#elif defined(__GNUC__) || defined(__clang__)
#define MOE_PACKED_AVX512_INLINE __attribute__((always_inline)) inline
#else
#define MOE_PACKED_AVX512_INLINE inline
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_cpu {

namespace {

using namespace onnxruntime::contrib::gguf_quant;

struct Iq4NlU8Lut {
  alignas(64) uint8_t table[64];
  constexpr Iq4NlU8Lut() : table{} {
    for (int lane = 0; lane < 4; ++lane) {
      for (int q = 0; q < 16; ++q) {
        table[lane * 16 + q] = static_cast<uint8_t>(static_cast<int>(kvalues_iq4nl[q]) + 128);
      }
    }
  }
};
inline constexpr Iq4NlU8Lut kIq4NlU8Lut{};

MOE_PACKED_AVX512_INLINE uint16_t LoadU16(const uint8_t* p) noexcept {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

MOE_PACKED_AVX512_INLINE uint32_t LoadU32(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

MOE_PACKED_AVX512_INLINE float Fp16ToFloat(uint16_t bits) noexcept {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(bits))));
}

MOE_PACKED_AVX512_INLINE float Bf16ToFloat(uint16_t bits) noexcept {
  const uint32_t f32_bits = static_cast<uint32_t>(bits) << 16;
  float v = 0.0f;
  std::memcpy(&v, &f32_bits, sizeof(v));
  return v;
}

MOE_PACKED_AVX512_INLINE __m512i Combine256(__m256i lo, __m256i hi) noexcept {
  return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

MOE_PACKED_AVX512_INLINE __m512 CombinePs256(__m256 lo, __m256 hi) noexcept {
  return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
}

template <int Row>
MOE_PACKED_AVX512_INLINE __m512 BroadcastScalePair(__m256 scales) noexcept {
  const __m512i selector = _mm512_setr_epi32(Row, Row, Row, Row, Row, Row, Row, Row,
                                             Row + 1, Row + 1, Row + 1, Row + 1, Row + 1, Row + 1, Row + 1, Row + 1);
  return _mm512_permutexvar_ps(selector, _mm512_castps256_ps512(scales));
}

MOE_PACKED_AVX512_INLINE float Hsum256(__m256 v) noexcept {
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  const __m128 lo = _mm256_castps256_ps128(v);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehdup_ps(s));
  s = _mm_add_ss(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(s);
}

MOE_PACKED_AVX512_INLINE void Hsum4From512Pair(__m512 acc01, __m512 acc23, float* out4) noexcept {
  const __m256 a0 = _mm512_castps512_ps256(acc01);
  const __m256 a1 = _mm512_extractf32x8_ps(acc01, 1);
  const __m256 a2 = _mm512_castps512_ps256(acc23);
  const __m256 a3 = _mm512_extractf32x8_ps(acc23, 1);
  const __m256 t0 = _mm256_hadd_ps(a0, a1);
  const __m256 t1 = _mm256_hadd_ps(a2, a3);
  const __m256 t2 = _mm256_hadd_ps(t0, t1);
  _mm_storeu_ps(out4, _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1)));
}

MOE_PACKED_AVX512_INLINE __m256i Pack4xU64(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) noexcept {
  const __m128i lo = _mm_unpacklo_epi64(_mm_cvtsi64_si128(static_cast<int64_t>(a0)),
                                        _mm_cvtsi64_si128(static_cast<int64_t>(a1)));
  const __m128i hi = _mm_unpacklo_epi64(_mm_cvtsi64_si128(static_cast<int64_t>(a2)),
                                        _mm_cvtsi64_si128(static_cast<int64_t>(a3)));
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Computes all 4 bytes of ksigns_iq2xs[(aux32 >> (7*l)) & 127] in 7 ALU instructions with zero L1D loads.
MOE_PACKED_AVX512_INLINE uint32_t Pack7BitSigns32(uint32_t aux32) noexcept {
  const uint32_t s7 = _pdep_u32(aux32, 0x7F7F7F7Fu);
  uint32_t p = s7 ^ (s7 >> 4);
  p ^= (p >> 2);
  p ^= (p >> 1);
  return s7 | ((p & 0x01010101u) << 7);
}

MOE_PACKED_AVX512_INLINE __m256i DecodeIq2SGrid32(const uint8_t* qs, uint32_t qh) noexcept {
  return Pack4xU64(
      iq2s_grid[qs[0] | ((qh << 8) & 0x300u)],
      iq2s_grid[qs[1] | ((qh << 6) & 0x300u)],
      iq2s_grid[qs[2] | ((qh << 4) & 0x300u)],
      iq2s_grid[qs[3] | ((qh << 2) & 0x300u)]);
}

MOE_PACKED_AVX512_INLINE __m256i DecodeIq3XxsGrid32(const uint8_t* qs) noexcept {
  const uint64_t g01 = static_cast<uint64_t>(iq3xxs_grid[qs[0]]) |
                       (static_cast<uint64_t>(iq3xxs_grid[qs[1]]) << 32);
  const uint64_t g23 = static_cast<uint64_t>(iq3xxs_grid[qs[2]]) |
                       (static_cast<uint64_t>(iq3xxs_grid[qs[3]]) << 32);
  const uint64_t g45 = static_cast<uint64_t>(iq3xxs_grid[qs[4]]) |
                       (static_cast<uint64_t>(iq3xxs_grid[qs[5]]) << 32);
  const uint64_t g67 = static_cast<uint64_t>(iq3xxs_grid[qs[6]]) |
                       (static_cast<uint64_t>(iq3xxs_grid[qs[7]]) << 32);
  return Pack4xU64(g01, g23, g45, g67);
}

MOE_PACKED_AVX512_INLINE __m256i DecodeIq2XxsGrid32(const uint8_t* aux8) noexcept {
  return Pack4xU64(iq2xxs_grid[aux8[0]], iq2xxs_grid[aux8[1]],
                   iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[3]]);
}

MOE_PACKED_AVX512_INLINE void UnpackIq2SPair64(
    const uint8_t* qsA, const uint8_t* sA, uint32_t qhA,
    const uint8_t* qsB, const uint8_t* sB, uint32_t qhB,
    __m512i& gridAB, __mmask64& sign_maskAB) noexcept {
  gridAB = Combine256(DecodeIq2SGrid32(qsA, qhA), DecodeIq2SGrid32(qsB, qhB));
  sign_maskAB = static_cast<__mmask64>(static_cast<uint64_t>(LoadU32(sA)) |
                                       (static_cast<uint64_t>(LoadU32(sB)) << 32));
}

MOE_PACKED_AVX512_INLINE __m512 Iq2SScaleVec512(float dA_qd, uint8_t scA, float dB_qd, uint8_t scB) noexcept {
  // Put the four scale nibbles in separate bytes; doubling cannot carry into the next byte.
  const uint32_t codes = static_cast<uint32_t>(scA) | (static_cast<uint32_t>(scB) << 16);
  const uint32_t nibbles = (codes | (codes << 4)) & 0x0f0f0f0fu;
  const __m128i odd = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(2 * nibbles + 0x01010101u)));
  const __m128 scales = _mm_mul_ps(_mm_cvtepi32_ps(odd), _mm_setr_ps(dA_qd, dA_qd, dB_qd, dB_qd));
  return _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
                               _mm512_castps128_ps512(scales));
}

MOE_PACKED_AVX512_INLINE void UnpackIq3XxsPair64(
    const uint8_t* qsA, uint32_t auxA,
    const uint8_t* qsB, uint32_t auxB,
    __m512i& gridAB, __mmask64& sign_maskAB) noexcept {
  gridAB = Combine256(DecodeIq3XxsGrid32(qsA), DecodeIq3XxsGrid32(qsB));
  sign_maskAB = static_cast<__mmask64>(static_cast<uint64_t>(Pack7BitSigns32(auxA)) |
                                       (static_cast<uint64_t>(Pack7BitSigns32(auxB)) << 32));
}

MOE_PACKED_AVX512_INLINE void UnpackIq2XxsPair64(
    const uint8_t* aux8A, uint32_t auxA,
    const uint8_t* aux8B, uint32_t auxB,
    __m512i& gridAB, __mmask64& sign_maskAB) noexcept {
  gridAB = Combine256(DecodeIq2XxsGrid32(aux8A), DecodeIq2XxsGrid32(aux8B));
  sign_maskAB = static_cast<__mmask64>(static_cast<uint64_t>(Pack7BitSigns32(auxA)) |
                                       (static_cast<uint64_t>(Pack7BitSigns32(auxB)) << 32));
}

MOE_PACKED_AVX512_INLINE void UnpackIq2XsPair64(
    const uint8_t* qsA, const uint8_t* qsB,
    __m512i& gridAB, __mmask64& sign_maskAB) noexcept {
  const uint16_t qA0 = LoadU16(qsA + 0), qA1 = LoadU16(qsA + 2), qA2 = LoadU16(qsA + 4), qA3 = LoadU16(qsA + 6);
  const uint16_t qB0 = LoadU16(qsB + 0), qB1 = LoadU16(qsB + 2), qB2 = LoadU16(qsB + 4), qB3 = LoadU16(qsB + 6);
  const __m256i gA = Pack4xU64(iq2xs_grid[qA0 & 511u], iq2xs_grid[qA1 & 511u],
                               iq2xs_grid[qA2 & 511u], iq2xs_grid[qA3 & 511u]);
  const __m256i gB = Pack4xU64(iq2xs_grid[qB0 & 511u], iq2xs_grid[qB1 & 511u],
                               iq2xs_grid[qB2 & 511u], iq2xs_grid[qB3 & 511u]);
  gridAB = Combine256(gA, gB);
  const uint32_t sA32 = static_cast<uint32_t>(ksigns_iq2xs[qA0 >> 9]) |
                        (static_cast<uint32_t>(ksigns_iq2xs[qA1 >> 9]) << 8) |
                        (static_cast<uint32_t>(ksigns_iq2xs[qA2 >> 9]) << 16) |
                        (static_cast<uint32_t>(ksigns_iq2xs[qA3 >> 9]) << 24);
  const uint32_t sB32 = static_cast<uint32_t>(ksigns_iq2xs[qB0 >> 9]) |
                        (static_cast<uint32_t>(ksigns_iq2xs[qB1 >> 9]) << 8) |
                        (static_cast<uint32_t>(ksigns_iq2xs[qB2 >> 9]) << 16) |
                        (static_cast<uint32_t>(ksigns_iq2xs[qB3 >> 9]) << 24);
  sign_maskAB = static_cast<__mmask64>(static_cast<uint64_t>(sA32) | (static_cast<uint64_t>(sB32) << 32));
}

MOE_PACKED_AVX512_INLINE __m512i UnpackIq4NlPair64U8(
    const uint8_t* qsA16, const uint8_t* qsB16, __m512i lut_u8_512, __m256i mask4_256) noexcept {
  const __m128i rA = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qsA16));
  const __m128i rB = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qsB16));
  const __m256i nA = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(rA, 4), rA), mask4_256);
  const __m256i nB = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(rB, 4), rB), mask4_256);
  return _mm512_shuffle_epi8(lut_u8_512, Combine256(nA, nB));
}

MOE_PACKED_AVX512_INLINE __m512i UnpackQ2_0Pair64U8(
    const uint8_t* qsA8, const uint8_t* qsB8, __m512i mask2_512) noexcept {
  const __m128i packed16 = _mm_unpacklo_epi64(
      _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qsA8)),
      _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qsB8)));
  const __m512i v0 = _mm512_cvtepu8_epi32(packed16);
  const __m512i v1 = _mm512_or_si512(v0, _mm512_slli_epi32(v0, 12));
  const __m512i v2 = _mm512_or_si512(v1, _mm512_slli_epi32(v1, 6));
  return _mm512_and_si512(v2, mask2_512);
}

MOE_PACKED_AVX512_INLINE void DpSignedPair64(
    __m512i gridAB, __mmask64 sign_maskAB, __m512i x_dup, __m512 scaleAB, __m512& accAB) noexcept {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i x_signed = _mm512_mask_sub_epi8(x_dup, sign_maskAB, zero, x_dup);
  const __m512i dp = _mm512_dpbusd_epi32(zero, gridAB, x_signed);
  accAB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), scaleAB, accAB);
}

template <int B>
ORT_MOE_PACKED_CPU_KERNEL bool VecDotRow4xQ8BatchTplAvx512(
    int type,
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    const GgufQ8Block* const (&x_arr)[B],
    int K,
    float* const (&out_arr)[B]) noexcept {
  __m512 acc01[B];
  __m512 acc23[B];
  for (int m = 0; m < B; ++m) {
    acc01[m] = _mm512_setzero_ps();
    acc23[m] = _mm512_setzero_ps();
  }

  switch (type) {
    case kGgmlTypeIQ2_S: {
      const int nb = K / 256;
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 82;
        const uint8_t* b1 = r1 + i * 82;
        const uint8_t* b2 = r2 + i * 82;
        const uint8_t* b3 = r3 + i * 82;
        if (i + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(b0 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b1 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b2 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b3 + 164), _MM_HINT_T0);
        }
        const float d0 = Fp16ToFloat(LoadU16(b0)) * 0.125f;
        const float d1 = Fp16ToFloat(LoadU16(b1)) * 0.125f;
        const float d2 = Fp16ToFloat(LoadU16(b2)) * 0.125f;
        const float d3 = Fp16ToFloat(LoadU16(b3)) * 0.125f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          __m512i g01, g23;
          __mmask64 s01, s23;
          UnpackIq2SPair64(b0 + 2 + 4 * ib32, b0 + 34 + 4 * ib32, b0[66 + ib32],
                           b1 + 2 + 4 * ib32, b1 + 34 + 4 * ib32, b1[66 + ib32], g01, s01);
          UnpackIq2SPair64(b2 + 2 + 4 * ib32, b2 + 34 + 4 * ib32, b2[66 + ib32],
                           b3 + 2 + 4 * ib32, b3 + 34 + 4 * ib32, b3[66 + ib32], g23, s23);
          const uint8_t sc0 = b0[74 + ib32], sc1 = b1[74 + ib32];
          const uint8_t sc2 = b2[74 + ib32], sc3 = b3[74 + ib32];
          for (int m = 0; m < B; ++m) {
            const GgufQ8Block& qb = x_arr[m][i * 8 + ib32];
            const __m512i x_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb.qs)));
            DpSignedPair64(g01, s01, x_dup, Iq2SScaleVec512(d0 * qb.d, sc0, d1 * qb.d, sc1), acc01[m]);
            DpSignedPair64(g23, s23, x_dup, Iq2SScaleVec512(d2 * qb.d, sc2, d3 * qb.d, sc3), acc23[m]);
          }
        }
      }
      for (int m = 0; m < B; ++m) Hsum4From512Pair(acc01[m], acc23[m], out_arr[m]);
      return true;
    }

    case kGgmlTypeIQ3_XXS: {
      const int nb = K / 256;
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 98;
        const uint8_t* b1 = r1 + i * 98;
        const uint8_t* b2 = r2 + i * 98;
        const uint8_t* b3 = r3 + i * 98;
        if (i + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(b0 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b1 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b2 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b3 + 196), _MM_HINT_T0);
        }
        const float d0 = Fp16ToFloat(LoadU16(b0)) * 0.25f;
        const float d1 = Fp16ToFloat(LoadU16(b1)) * 0.25f;
        const float d2 = Fp16ToFloat(LoadU16(b2)) * 0.25f;
        const float d3 = Fp16ToFloat(LoadU16(b3)) * 0.25f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t a0 = LoadU32(b0 + 66 + 4 * ib32);
          const uint32_t a1 = LoadU32(b1 + 66 + 4 * ib32);
          const uint32_t a2 = LoadU32(b2 + 66 + 4 * ib32);
          const uint32_t a3 = LoadU32(b3 + 66 + 4 * ib32);
          __m512i g01, g23;
          __mmask64 s01, s23;
          UnpackIq3XxsPair64(b0 + 2 + 8 * ib32, a0, b1 + 2 + 8 * ib32, a1, g01, s01);
          UnpackIq3XxsPair64(b2 + 2 + 8 * ib32, a2, b3 + 2 + 8 * ib32, a3, g23, s23);
          const float dl0 = d0 * static_cast<float>(2 * (a0 >> 28) + 1);
          const float dl1 = d1 * static_cast<float>(2 * (a1 >> 28) + 1);
          const float dl2 = d2 * static_cast<float>(2 * (a2 >> 28) + 1);
          const float dl3 = d3 * static_cast<float>(2 * (a3 >> 28) + 1);
          const __m512 base01 = CombinePs256(_mm256_set1_ps(dl0), _mm256_set1_ps(dl1));
          const __m512 base23 = CombinePs256(_mm256_set1_ps(dl2), _mm256_set1_ps(dl3));
          for (int m = 0; m < B; ++m) {
            const GgufQ8Block& qb = x_arr[m][i * 8 + ib32];
            const __m512 vqd = _mm512_set1_ps(qb.d);
            const __m512i x_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb.qs)));
            DpSignedPair64(g01, s01, x_dup, _mm512_mul_ps(base01, vqd), acc01[m]);
            DpSignedPair64(g23, s23, x_dup, _mm512_mul_ps(base23, vqd), acc23[m]);
          }
        }
      }
      for (int m = 0; m < B; ++m) Hsum4From512Pair(acc01[m], acc23[m], out_arr[m]);
      return true;
    }

    case kGgmlTypeIQ2_XXS: {
      const int nb = K / 256;
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 66;
        const uint8_t* b1 = r1 + i * 66;
        const uint8_t* b2 = r2 + i * 66;
        const uint8_t* b3 = r3 + i * 66;
        const float d0 = Fp16ToFloat(LoadU16(b0)) * 0.125f;
        const float d1 = Fp16ToFloat(LoadU16(b1)) * 0.125f;
        const float d2 = Fp16ToFloat(LoadU16(b2)) * 0.125f;
        const float d3 = Fp16ToFloat(LoadU16(b3)) * 0.125f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint8_t* p0 = b0 + 2 + 8 * ib32;
          const uint8_t* p1 = b1 + 2 + 8 * ib32;
          const uint8_t* p2 = b2 + 2 + 8 * ib32;
          const uint8_t* p3 = b3 + 2 + 8 * ib32;
          const uint32_t a0 = LoadU32(p0 + 4), a1 = LoadU32(p1 + 4), a2 = LoadU32(p2 + 4), a3 = LoadU32(p3 + 4);
          __m512i g01, g23;
          __mmask64 s01, s23;
          UnpackIq2XxsPair64(p0, a0, p1, a1, g01, s01);
          UnpackIq2XxsPair64(p2, a2, p3, a3, g23, s23);
          const __m512 base01 = CombinePs256(_mm256_set1_ps(d0 * static_cast<float>(2 * (a0 >> 28) + 1)),
                                             _mm256_set1_ps(d1 * static_cast<float>(2 * (a1 >> 28) + 1)));
          const __m512 base23 = CombinePs256(_mm256_set1_ps(d2 * static_cast<float>(2 * (a2 >> 28) + 1)),
                                             _mm256_set1_ps(d3 * static_cast<float>(2 * (a3 >> 28) + 1)));
          for (int m = 0; m < B; ++m) {
            const GgufQ8Block& qb = x_arr[m][i * 8 + ib32];
            const __m512 vqd = _mm512_set1_ps(qb.d);
            const __m512i x_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb.qs)));
            DpSignedPair64(g01, s01, x_dup, _mm512_mul_ps(base01, vqd), acc01[m]);
            DpSignedPair64(g23, s23, x_dup, _mm512_mul_ps(base23, vqd), acc23[m]);
          }
        }
      }
      for (int m = 0; m < B; ++m) Hsum4From512Pair(acc01[m], acc23[m], out_arr[m]);
      return true;
    }

    case kGgmlTypeIQ2_XS: {
      const int nb = K / 256;
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 74;
        const uint8_t* b1 = r1 + i * 74;
        const uint8_t* b2 = r2 + i * 74;
        const uint8_t* b3 = r3 + i * 74;
        const float d0 = Fp16ToFloat(LoadU16(b0)) * 0.125f;
        const float d1 = Fp16ToFloat(LoadU16(b1)) * 0.125f;
        const float d2 = Fp16ToFloat(LoadU16(b2)) * 0.125f;
        const float d3 = Fp16ToFloat(LoadU16(b3)) * 0.125f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          __m512i g01, g23;
          __mmask64 s01, s23;
          UnpackIq2XsPair64(b0 + 2 + 8 * ib32, b1 + 2 + 8 * ib32, g01, s01);
          UnpackIq2XsPair64(b2 + 2 + 8 * ib32, b3 + 2 + 8 * ib32, g23, s23);
          const uint8_t sc0 = b0[66 + ib32], sc1 = b1[66 + ib32], sc2 = b2[66 + ib32], sc3 = b3[66 + ib32];
          for (int m = 0; m < B; ++m) {
            const GgufQ8Block& qb = x_arr[m][i * 8 + ib32];
            const __m512i x_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb.qs)));
            DpSignedPair64(g01, s01, x_dup, Iq2SScaleVec512(d0 * qb.d, sc0, d1 * qb.d, sc1), acc01[m]);
            DpSignedPair64(g23, s23, x_dup, Iq2SScaleVec512(d2 * qb.d, sc2, d3 * qb.d, sc3), acc23[m]);
          }
        }
      }
      for (int m = 0; m < B; ++m) Hsum4From512Pair(acc01[m], acc23[m], out_arr[m]);
      return true;
    }

    case kGgmlTypeIQ4_NL: {
      const int nb = K / 32;
      const __m512i lut_u8 = _mm512_load_si512(kIq4NlU8Lut.table);
      const __m256i mask4 = _mm256_set1_epi8(0x0F);
      const __m512i zero = _mm512_setzero_si512();
      __m128 bsum4[B];
      for (int m = 0; m < B; ++m) bsum4[m] = _mm_setzero_ps();
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 18;
        const uint8_t* b1 = r1 + i * 18;
        const uint8_t* b2 = r2 + i * 18;
        const uint8_t* b3 = r3 + i * 18;
        if (i + 8 < nb && (i & 3) == 0) {
          _mm_prefetch(reinterpret_cast<const char*>(b0 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b1 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b2 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b3 + 144), _MM_HINT_T0);
        }
        const float d0 = Fp16ToFloat(LoadU16(b0));
        const float d1 = Fp16ToFloat(LoadU16(b1));
        const float d2 = Fp16ToFloat(LoadU16(b2));
        const float d3 = Fp16ToFloat(LoadU16(b3));
        const __m128 d4_v = _mm_setr_ps(d0, d1, d2, d3);
        const __m512 base01 = CombinePs256(_mm256_set1_ps(d0), _mm256_set1_ps(d1));
        const __m512 base23 = CombinePs256(_mm256_set1_ps(d2), _mm256_set1_ps(d3));
        const __m512i w01_u8 = UnpackIq4NlPair64U8(b0 + 2, b1 + 2, lut_u8, mask4);
        const __m512i w23_u8 = UnpackIq4NlPair64U8(b2 + 2, b3 + 2, lut_u8, mask4);
        for (int m = 0; m < B; ++m) {
          const GgufQ8Block& qb = x_arr[m][i];
          const __m512 vqd = _mm512_set1_ps(qb.d);
          const __m512i x_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb.qs)));
          acc01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w01_u8, x_dup)), _mm512_mul_ps(base01, vqd), acc01[m]);
          acc23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w23_u8, x_dup)), _mm512_mul_ps(base23, vqd), acc23[m]);
          bsum4[m] = _mm_fmadd_ps(d4_v, _mm_set1_ps(128.0f * qb.d * static_cast<float>(qb.bsum)), bsum4[m]);
        }
      }
      for (int m = 0; m < B; ++m) {
        Hsum4From512Pair(acc01[m], acc23[m], out_arr[m]);
        _mm_storeu_ps(out_arr[m], _mm_sub_ps(_mm_loadu_ps(out_arr[m]), bsum4[m]));
      }
      return true;
    }

    case kGgmlTypeIQ4_XS: {
      const int nb = K / 256;
      const __m512i lut_u8 = _mm512_load_si512(kIq4NlU8Lut.table);
      const __m256i mask4 = _mm256_set1_epi8(0x0F);
      const __m512i zero = _mm512_setzero_si512();
      __m128 bsum4[B];
      for (int m = 0; m < B; ++m) bsum4[m] = _mm_setzero_ps();
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 136;
        const uint8_t* b1 = r1 + i * 136;
        const uint8_t* b2 = r2 + i * 136;
        const uint8_t* b3 = r3 + i * 136;
        const float d0 = Fp16ToFloat(LoadU16(b0));
        const float d1 = Fp16ToFloat(LoadU16(b1));
        const float d2 = Fp16ToFloat(LoadU16(b2));
        const float d3 = Fp16ToFloat(LoadU16(b3));
        const uint16_t sh0 = LoadU16(b0 + 2), sh1 = LoadU16(b1 + 2), sh2 = LoadU16(b2 + 2), sh3 = LoadU16(b3 + 2);
        for (int ib = 0; ib < 8; ++ib) {
          const int ls0 = ((b0[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh0 >> (2 * ib)) & 3) << 4);
          const int ls1 = ((b1[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh1 >> (2 * ib)) & 3) << 4);
          const int ls2 = ((b2[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh2 >> (2 * ib)) & 3) << 4);
          const int ls3 = ((b3[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh3 >> (2 * ib)) & 3) << 4);
          const float dl0 = d0 * static_cast<float>(ls0 - 32);
          const float dl1 = d1 * static_cast<float>(ls1 - 32);
          const float dl2 = d2 * static_cast<float>(ls2 - 32);
          const float dl3 = d3 * static_cast<float>(ls3 - 32);
          const __m128 dl4_v = _mm_setr_ps(dl0, dl1, dl2, dl3);
          const __m512 base01 = CombinePs256(_mm256_set1_ps(dl0), _mm256_set1_ps(dl1));
          const __m512 base23 = CombinePs256(_mm256_set1_ps(dl2), _mm256_set1_ps(dl3));
          const __m512i w01_u8 = UnpackIq4NlPair64U8(b0 + 8 + ib * 16, b1 + 8 + ib * 16, lut_u8, mask4);
          const __m512i w23_u8 = UnpackIq4NlPair64U8(b2 + 8 + ib * 16, b3 + 8 + ib * 16, lut_u8, mask4);
          for (int m = 0; m < B; ++m) {
            const GgufQ8Block& qb = x_arr[m][i * 8 + ib];
            const __m512 vqd = _mm512_set1_ps(qb.d);
            const __m512i x_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb.qs)));
            acc01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w01_u8, x_dup)), _mm512_mul_ps(base01, vqd), acc01[m]);
            acc23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w23_u8, x_dup)), _mm512_mul_ps(base23, vqd), acc23[m]);
            bsum4[m] = _mm_fmadd_ps(dl4_v, _mm_set1_ps(128.0f * qb.d * static_cast<float>(qb.bsum)), bsum4[m]);
          }
        }
      }
      for (int m = 0; m < B; ++m) {
        Hsum4From512Pair(acc01[m], acc23[m], out_arr[m]);
        _mm_storeu_ps(out_arr[m], _mm_sub_ps(_mm_loadu_ps(out_arr[m]), bsum4[m]));
      }
      return true;
    }

    case kGgmlTypeQ2_0: {
      const int nb = K / 64;
      const __m512i mask2 = _mm512_set1_epi8(0x03);
      const __m512i zero = _mm512_setzero_si512();
      __m128 bsum4[B];
      for (int m = 0; m < B; ++m) bsum4[m] = _mm_setzero_ps();
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 18;
        const uint8_t* b1 = r1 + i * 18;
        const uint8_t* b2 = r2 + i * 18;
        const uint8_t* b3 = r3 + i * 18;
        const float d0 = Fp16ToFloat(LoadU16(b0));
        const float d1 = Fp16ToFloat(LoadU16(b1));
        const float d2 = Fp16ToFloat(LoadU16(b2));
        const float d3 = Fp16ToFloat(LoadU16(b3));
        const __m128 d4_v = _mm_setr_ps(d0, d1, d2, d3);
        const __m512 base01 = CombinePs256(_mm256_set1_ps(d0), _mm256_set1_ps(d1));
        const __m512 base23 = CombinePs256(_mm256_set1_ps(d2), _mm256_set1_ps(d3));
        const __m512i u01_0 = UnpackQ2_0Pair64U8(b0 + 2, b1 + 2, mask2);
        const __m512i u23_0 = UnpackQ2_0Pair64U8(b2 + 2, b3 + 2, mask2);
        const __m512i u01_1 = UnpackQ2_0Pair64U8(b0 + 10, b1 + 10, mask2);
        const __m512i u23_1 = UnpackQ2_0Pair64U8(b2 + 10, b3 + 10, mask2);
        for (int m = 0; m < B; ++m) {
          const GgufQ8Block& q0 = x_arr[m][2 * i + 0];
          const GgufQ8Block& q1 = x_arr[m][2 * i + 1];
          const __m512i x0_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0.qs)));
          const __m512i x1_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1.qs)));
          acc01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, u01_0, x0_dup)), _mm512_mul_ps(base01, _mm512_set1_ps(q0.d)), acc01[m]);
          acc23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, u23_0, x0_dup)), _mm512_mul_ps(base23, _mm512_set1_ps(q0.d)), acc23[m]);
          acc01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, u01_1, x1_dup)), _mm512_mul_ps(base01, _mm512_set1_ps(q1.d)), acc01[m]);
          acc23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, u23_1, x1_dup)), _mm512_mul_ps(base23, _mm512_set1_ps(q1.d)), acc23[m]);
          const float qb = q0.d * static_cast<float>(q0.bsum) + q1.d * static_cast<float>(q1.bsum);
          bsum4[m] = _mm_fmadd_ps(d4_v, _mm_set1_ps(qb), bsum4[m]);
        }
      }
      for (int m = 0; m < B; ++m) {
        Hsum4From512Pair(acc01[m], acc23[m], out_arr[m]);
        _mm_storeu_ps(out_arr[m], _mm_sub_ps(_mm_loadu_ps(out_arr[m]), bsum4[m]));
      }
      return true;
    }

    default:
      return false;
  }
}

// Prefetches slice `i` of the next rows: `per` lines of p0/p1 into L1 and `per2` lines of p2 into L2.
MOE_PACKED_AVX512_INLINE void PrefetchRowSlice(const RowPrefetch* pf, int i, int lines, int per, int lines2,
                                               int per2) noexcept {
  const int l0 = i * per;
  const int l1 = lines < l0 + per ? lines : l0 + per;
  for (int l = l0; l < l1; ++l) {
    if (pf->p0 != nullptr) _mm_prefetch(reinterpret_cast<const char*>(pf->p0) + (static_cast<size_t>(l) << 6), _MM_HINT_T0);
    if (pf->p1 != nullptr) _mm_prefetch(reinterpret_cast<const char*>(pf->p1) + (static_cast<size_t>(l) << 6), _MM_HINT_T0);
  }
  const int m0 = i * per2;
  const int m1 = lines2 < m0 + per2 ? lines2 : m0 + per2;
  for (int l = m0; l < m1; ++l) {
    _mm_prefetch(reinterpret_cast<const char*>(pf->p2) + (static_cast<size_t>(l) << 6), _MM_HINT_T1);
  }
}

// 8-row simultaneous 512-bit ZMM VNNI kernel for R == 1 or R == 2 (~90% of cold decode expert groups):
// holds 4 * B <= 8 ZMM accumulators (acc01, acc23, acc45, acc67) in zmm0..zmm31 with zero spills,
// halving activation loads and keeping both Zen 5 512-bit VNNI execution pipes saturated.
template <int B>
ORT_MOE_PACKED_CPU_KERNEL bool VecDotRow8xQ8BatchTplAvx512(
    int type,
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    const uint8_t* r4, const uint8_t* r5, const uint8_t* r6, const uint8_t* r7,
    const GgufQ8Block* const (&x_arr)[B],
    int K,
    float* const (&out_arr)[B],
    const RowPrefetch* pf) noexcept {
  const int blocks = type == kGgmlTypeIQ4_NL ? K / 32 : K / 256;
  const int prefetch_lines = pf != nullptr && pf->bytes > 0 ? (pf->bytes + 63) >> 6 : 0;
  // Compute the next-row prefetch stride once; MSVC leaves the division inside each block loop otherwise.
  const int lines_per_block = blocks > 0 && prefetch_lines > 0 ? (prefetch_lines + blocks - 1) / blocks : 0;
  const int prefetch_lines2 = pf != nullptr && pf->p2 != nullptr && pf->bytes2 > 0 ? (pf->bytes2 + 63) >> 6 : 0;
  const int lines_per_block2 = blocks > 0 && prefetch_lines2 > 0 ? (prefetch_lines2 + blocks - 1) / blocks : 0;
  __m512 acc01[B], acc23[B], acc45[B], acc67[B];
  for (int m = 0; m < B; ++m) {
    acc01[m] = _mm512_setzero_ps();
    acc23[m] = _mm512_setzero_ps();
    acc45[m] = _mm512_setzero_ps();
    acc67[m] = _mm512_setzero_ps();
  }

  switch (type) {
    case kGgmlTypeIQ2_S: {
      const int nb = K / 256;
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 82;
        const uint8_t* b1 = r1 + i * 82;
        const uint8_t* b2 = r2 + i * 82;
        const uint8_t* b3 = r3 + i * 82;
        const uint8_t* b4 = r4 + i * 82;
        const uint8_t* b5 = r5 + i * 82;
        const uint8_t* b6 = r6 + i * 82;
        const uint8_t* b7 = r7 + i * 82;
        PrefetchRowSlice(pf, i, prefetch_lines, lines_per_block, prefetch_lines2, lines_per_block2);
        if (i + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(b0 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b1 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b2 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b3 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b4 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b5 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b6 + 164), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b7 + 164), _MM_HINT_T0);
        }
        const float d0 = Fp16ToFloat(LoadU16(b0)) * 0.125f;
        const float d1 = Fp16ToFloat(LoadU16(b1)) * 0.125f;
        const float d2 = Fp16ToFloat(LoadU16(b2)) * 0.125f;
        const float d3 = Fp16ToFloat(LoadU16(b3)) * 0.125f;
        const float d4 = Fp16ToFloat(LoadU16(b4)) * 0.125f;
        const float d5 = Fp16ToFloat(LoadU16(b5)) * 0.125f;
        const float d6 = Fp16ToFloat(LoadU16(b6)) * 0.125f;
        const float d7 = Fp16ToFloat(LoadU16(b7)) * 0.125f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          __m512i g01, g23, g45, g67;
          __mmask64 s01, s23, s45, s67;
          UnpackIq2SPair64(b0 + 2 + 4 * ib32, b0 + 34 + 4 * ib32, b0[66 + ib32],
                           b1 + 2 + 4 * ib32, b1 + 34 + 4 * ib32, b1[66 + ib32], g01, s01);
          UnpackIq2SPair64(b2 + 2 + 4 * ib32, b2 + 34 + 4 * ib32, b2[66 + ib32],
                           b3 + 2 + 4 * ib32, b3 + 34 + 4 * ib32, b3[66 + ib32], g23, s23);
          UnpackIq2SPair64(b4 + 2 + 4 * ib32, b4 + 34 + 4 * ib32, b4[66 + ib32],
                           b5 + 2 + 4 * ib32, b5 + 34 + 4 * ib32, b5[66 + ib32], g45, s45);
          UnpackIq2SPair64(b6 + 2 + 4 * ib32, b6 + 34 + 4 * ib32, b6[66 + ib32],
                           b7 + 2 + 4 * ib32, b7 + 34 + 4 * ib32, b7[66 + ib32], g67, s67);
          const uint8_t sc0 = b0[74 + ib32], sc1 = b1[74 + ib32];
          const uint8_t sc2 = b2[74 + ib32], sc3 = b3[74 + ib32];
          const uint8_t sc4 = b4[74 + ib32], sc5 = b5[74 + ib32];
          const uint8_t sc6 = b6[74 + ib32], sc7 = b7[74 + ib32];
          for (int m = 0; m < B; ++m) {
            const GgufQ8Block& qb = x_arr[m][i * 8 + ib32];
            const __m512i x_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb.qs)));
            DpSignedPair64(g01, s01, x_dup, Iq2SScaleVec512(d0 * qb.d, sc0, d1 * qb.d, sc1), acc01[m]);
            DpSignedPair64(g23, s23, x_dup, Iq2SScaleVec512(d2 * qb.d, sc2, d3 * qb.d, sc3), acc23[m]);
            DpSignedPair64(g45, s45, x_dup, Iq2SScaleVec512(d4 * qb.d, sc4, d5 * qb.d, sc5), acc45[m]);
            DpSignedPair64(g67, s67, x_dup, Iq2SScaleVec512(d6 * qb.d, sc6, d7 * qb.d, sc7), acc67[m]);
          }
        }
      }
      for (int m = 0; m < B; ++m) {
        Hsum4From512Pair(acc01[m], acc23[m], out_arr[m] + 0);
        Hsum4From512Pair(acc45[m], acc67[m], out_arr[m] + 4);
      }
      return true;
    }

    case kGgmlTypeIQ3_XXS: {
      const int nb = K / 256;
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 98;
        const uint8_t* b1 = r1 + i * 98;
        const uint8_t* b2 = r2 + i * 98;
        const uint8_t* b3 = r3 + i * 98;
        const uint8_t* b4 = r4 + i * 98;
        const uint8_t* b5 = r5 + i * 98;
        const uint8_t* b6 = r6 + i * 98;
        const uint8_t* b7 = r7 + i * 98;
        PrefetchRowSlice(pf, i, prefetch_lines, lines_per_block, prefetch_lines2, lines_per_block2);
        if (i + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(b0 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b1 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b2 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b3 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b4 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b5 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b6 + 196), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b7 + 196), _MM_HINT_T0);
        }
        const float d0 = Fp16ToFloat(LoadU16(b0)) * 0.25f;
        const float d1 = Fp16ToFloat(LoadU16(b1)) * 0.25f;
        const float d2 = Fp16ToFloat(LoadU16(b2)) * 0.25f;
        const float d3 = Fp16ToFloat(LoadU16(b3)) * 0.25f;
        const float d4 = Fp16ToFloat(LoadU16(b4)) * 0.25f;
        const float d5 = Fp16ToFloat(LoadU16(b5)) * 0.25f;
        const float d6 = Fp16ToFloat(LoadU16(b6)) * 0.25f;
        const float d7 = Fp16ToFloat(LoadU16(b7)) * 0.25f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t a0 = LoadU32(b0 + 66 + 4 * ib32);
          const uint32_t a1 = LoadU32(b1 + 66 + 4 * ib32);
          const uint32_t a2 = LoadU32(b2 + 66 + 4 * ib32);
          const uint32_t a3 = LoadU32(b3 + 66 + 4 * ib32);
          const uint32_t a4 = LoadU32(b4 + 66 + 4 * ib32);
          const uint32_t a5 = LoadU32(b5 + 66 + 4 * ib32);
          const uint32_t a6 = LoadU32(b6 + 66 + 4 * ib32);
          const uint32_t a7 = LoadU32(b7 + 66 + 4 * ib32);
          __m512i g01, g23, g45, g67;
          __mmask64 s01, s23, s45, s67;
          UnpackIq3XxsPair64(b0 + 2 + 8 * ib32, a0, b1 + 2 + 8 * ib32, a1, g01, s01);
          UnpackIq3XxsPair64(b2 + 2 + 8 * ib32, a2, b3 + 2 + 8 * ib32, a3, g23, s23);
          UnpackIq3XxsPair64(b4 + 2 + 8 * ib32, a4, b5 + 2 + 8 * ib32, a5, g45, s45);
          UnpackIq3XxsPair64(b6 + 2 + 8 * ib32, a6, b7 + 2 + 8 * ib32, a7, g67, s67);
          const __m512 base01 = CombinePs256(_mm256_set1_ps(d0 * static_cast<float>(2 * (a0 >> 28) + 1)),
                                             _mm256_set1_ps(d1 * static_cast<float>(2 * (a1 >> 28) + 1)));
          const __m512 base23 = CombinePs256(_mm256_set1_ps(d2 * static_cast<float>(2 * (a2 >> 28) + 1)),
                                             _mm256_set1_ps(d3 * static_cast<float>(2 * (a3 >> 28) + 1)));
          const __m512 base45 = CombinePs256(_mm256_set1_ps(d4 * static_cast<float>(2 * (a4 >> 28) + 1)),
                                             _mm256_set1_ps(d5 * static_cast<float>(2 * (a5 >> 28) + 1)));
          const __m512 base67 = CombinePs256(_mm256_set1_ps(d6 * static_cast<float>(2 * (a6 >> 28) + 1)),
                                             _mm256_set1_ps(d7 * static_cast<float>(2 * (a7 >> 28) + 1)));
          for (int m = 0; m < B; ++m) {
            const GgufQ8Block& qb = x_arr[m][i * 8 + ib32];
            const __m512 vqd = _mm512_set1_ps(qb.d);
            const __m512i x_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb.qs)));
            DpSignedPair64(g01, s01, x_dup, _mm512_mul_ps(base01, vqd), acc01[m]);
            DpSignedPair64(g23, s23, x_dup, _mm512_mul_ps(base23, vqd), acc23[m]);
            DpSignedPair64(g45, s45, x_dup, _mm512_mul_ps(base45, vqd), acc45[m]);
            DpSignedPair64(g67, s67, x_dup, _mm512_mul_ps(base67, vqd), acc67[m]);
          }
        }
      }
      for (int m = 0; m < B; ++m) {
        Hsum4From512Pair(acc01[m], acc23[m], out_arr[m] + 0);
        Hsum4From512Pair(acc45[m], acc67[m], out_arr[m] + 4);
      }
      return true;
    }

    case kGgmlTypeIQ4_NL: {
      const int nb = K / 32;
      const __m512i lut_u8 = _mm512_load_si512(kIq4NlU8Lut.table);
      const __m256i mask4 = _mm256_set1_epi8(0x0F);
      const __m512i zero = _mm512_setzero_si512();
      __m256 bsum8[B];
      for (int m = 0; m < B; ++m) bsum8[m] = _mm256_setzero_ps();
      for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = r0 + i * 18;
        const uint8_t* b1 = r1 + i * 18;
        const uint8_t* b2 = r2 + i * 18;
        const uint8_t* b3 = r3 + i * 18;
        const uint8_t* b4 = r4 + i * 18;
        const uint8_t* b5 = r5 + i * 18;
        const uint8_t* b6 = r6 + i * 18;
        const uint8_t* b7 = r7 + i * 18;
        PrefetchRowSlice(pf, i, prefetch_lines, lines_per_block, prefetch_lines2, lines_per_block2);
        if (i + 8 < nb && (i & 3) == 0) {
          _mm_prefetch(reinterpret_cast<const char*>(b0 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b1 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b2 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b3 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b4 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b5 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b6 + 144), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(b7 + 144), _MM_HINT_T0);
        }
        const __m256 d8_v = _mm256_cvtph_ps(_mm_setr_epi16(
            static_cast<short>(LoadU16(b0)), static_cast<short>(LoadU16(b1)),
            static_cast<short>(LoadU16(b2)), static_cast<short>(LoadU16(b3)),
            static_cast<short>(LoadU16(b4)), static_cast<short>(LoadU16(b5)),
            static_cast<short>(LoadU16(b6)), static_cast<short>(LoadU16(b7))));
        const __m512i w01_u8 = UnpackIq4NlPair64U8(b0 + 2, b1 + 2, lut_u8, mask4);
        const __m512i w23_u8 = UnpackIq4NlPair64U8(b2 + 2, b3 + 2, lut_u8, mask4);
        const __m512i w45_u8 = UnpackIq4NlPair64U8(b4 + 2, b5 + 2, lut_u8, mask4);
        const __m512i w67_u8 = UnpackIq4NlPair64U8(b6 + 2, b7 + 2, lut_u8, mask4);
        for (int m = 0; m < B; ++m) {
          const GgufQ8Block& qb = x_arr[m][i];
          const __m256 scales = _mm256_mul_ps(d8_v, _mm256_set1_ps(qb.d));
          const __m512i x_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb.qs)));
          acc01[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w01_u8, x_dup)),
                                     BroadcastScalePair<0>(scales), acc01[m]);
          acc23[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w23_u8, x_dup)),
                                     BroadcastScalePair<2>(scales), acc23[m]);
          acc45[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w45_u8, x_dup)),
                                     BroadcastScalePair<4>(scales), acc45[m]);
          acc67[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w67_u8, x_dup)),
                                     BroadcastScalePair<6>(scales), acc67[m]);
          bsum8[m] = _mm256_fmadd_ps(d8_v, _mm256_set1_ps(128.0f * qb.d * static_cast<float>(qb.bsum)), bsum8[m]);
        }
      }
      for (int m = 0; m < B; ++m) {
        Hsum4From512Pair(acc01[m], acc23[m], out_arr[m] + 0);
        Hsum4From512Pair(acc45[m], acc67[m], out_arr[m] + 4);
        _mm256_storeu_ps(out_arr[m], _mm256_sub_ps(_mm256_loadu_ps(out_arr[m]), bsum8[m]));
      }
      return true;
    }

    default:
      return false;
  }
}

}  // namespace

ORT_MOE_PACKED_CPU_KERNEL
void ConvertActRowToFloatAvx512(const uint16_t* src, bool is_bf16, int count, float* dst, int* out_nnz) noexcept {
  int nnz = 0;
  int i = 0;
  const __m512 zero_ps = _mm512_setzero_ps();
  if (is_bf16) {
    for (; i + 16 <= count; i += 16) {
      const __m256i bf = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
      const __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16));
      _mm512_storeu_ps(dst + i, vf);
      nnz += static_cast<int>(_mm_popcnt_u32(static_cast<uint32_t>(_mm512_cmp_ps_mask(vf, zero_ps, _CMP_NEQ_UQ))));
    }
    for (; i < count; ++i) {
      const float v = Bf16ToFloat(src[i]);
      dst[i] = v;
      nnz += (v != 0.0f);
    }
  } else {
    for (; i + 16 <= count; i += 16) {
      const __m256i fh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
      const __m512 vf = _mm512_cvtph_ps(fh);
      _mm512_storeu_ps(dst + i, vf);
      nnz += static_cast<int>(_mm_popcnt_u32(static_cast<uint32_t>(_mm512_cmp_ps_mask(vf, zero_ps, _CMP_NEQ_UQ))));
    }
    for (; i < count; ++i) {
      const float v = Fp16ToFloat(src[i]);
      dst[i] = v;
      nnz += (v != 0.0f);
    }
  }
  if (out_nnz != nullptr) *out_nnz = nnz;
}

namespace {

MOE_PACKED_AVX512_INLINE __m512 RoundBf16NearestEven512(__m512 v) noexcept {
  const __m512i bits = _mm512_castps_si512(v);
  const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
  const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
  const __m512i rounded = _mm512_and_si512(_mm512_add_epi32(bits, bias), _mm512_set1_epi32(static_cast<int>(0xFFFF0000u)));
  const __mmask16 nan_mask = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
  return _mm512_mask_mov_ps(_mm512_castsi512_ps(rounded), nan_mask, v);
}

// Rounds to the activation type (kAct 1: BF16, 2: FP16), as the GPU path rounds scaled weights.
template <int kAct>
MOE_PACKED_AVX512_INLINE __m512 RoundActivation512(__m512 v) noexcept {
  if constexpr (kAct == 1) {
    return RoundBf16NearestEven512(v);
  } else {
    return _mm512_cvtph_ps(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  }
}

MOE_PACKED_AVX512_INLINE __m512 FastExp512(__m512 x) noexcept {
  x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0f)), _mm512_set1_ps(-88.0f));
  const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
  const __m512 z = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(z, _mm512_set1_ps(0.693145751953125f), x);
  r = _mm512_fnmadd_ps(z, _mm512_set1_ps(1.428606765330187045e-6f), r);
  __m512 p = _mm512_set1_ps(1.9875691500e-4f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
  p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
  return _mm512_scalef_ps(p, z);
}

// SwiGLU on 16 lanes with the inputs and the result rounded to the activation type, as the CUDA kernels store them.
template <bool kBf16>
MOE_PACKED_AVX512_INLINE __m512 SwiGLURound16(__m512 gate, __m512 up) noexcept {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 neg_zero = _mm512_set1_ps(-0.0f);
  if constexpr (kBf16) {
    const __m512 gv = RoundBf16NearestEven512(gate);
    const __m512 uv = RoundBf16NearestEven512(up);
    const __m512 denom = _mm512_add_ps(one, FastExp512(_mm512_xor_ps(gv, neg_zero)));
    return RoundBf16NearestEven512(_mm512_mul_ps(uv, _mm512_div_ps(gv, denom)));
  } else {
    const __m512 gv = _mm512_cvtph_ps(_mm512_cvtps_ph(gate, _MM_FROUND_TO_NEAREST_INT));
    const __m512 uv = _mm512_cvtph_ps(_mm512_cvtps_ph(up, _MM_FROUND_TO_NEAREST_INT));
    const __m512 silu = _mm512_div_ps(gv, _mm512_add_ps(one, FastExp512(_mm512_xor_ps(gv, neg_zero))));
    return _mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_mul_ps(uv, silu), _MM_FROUND_TO_NEAREST_INT));
  }
}

}  // namespace

ORT_MOE_PACKED_CPU_KERNEL
void SwiGLURoundActAvx512(const float* gate, const float* up, bool is_bf16, int count, float* out) noexcept {
  int i = 0;
  if (is_bf16) {
    for (; i + 16 <= count; i += 16) {
      _mm512_storeu_ps(out + i, SwiGLURound16<true>(_mm512_loadu_ps(gate + i), _mm512_loadu_ps(up + i)));
    }
  } else {
    for (; i + 16 <= count; i += 16) {
      _mm512_storeu_ps(out + i, SwiGLURound16<false>(_mm512_loadu_ps(gate + i), _mm512_loadu_ps(up + i)));
    }
  }
  if (i < count) {
    const __mmask16 m = static_cast<__mmask16>((1u << (count - i)) - 1u);
    const __m512 g = _mm512_maskz_loadu_ps(m, gate + i);
    const __m512 u = _mm512_maskz_loadu_ps(m, up + i);
    _mm512_mask_storeu_ps(out + i, m, is_bf16 ? SwiGLURound16<true>(g, u) : SwiGLURound16<false>(g, u));
  }
}

namespace {

// tanh(x) for x in [0, 9] as the rational approximation used by Eigen and MLAS (a few ulp, exact near zero).
MOE_PACKED_AVX512_INLINE __m512 TanhNonNeg512(__m512 x) noexcept {
  x = _mm512_min_ps(x, _mm512_set1_ps(9.0f));
  const __m512 x2 = _mm512_mul_ps(x, x);
  __m512 p = _mm512_set1_ps(-2.76076847742355e-16f);
  p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(2.00018790482477e-13f));
  p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(-8.60467152213735e-11f));
  p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(5.12229709037114e-08f));
  p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.48572235717979e-05f));
  p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(6.37261928875436e-04f));
  p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(4.89352455891786e-03f));
  p = _mm512_mul_ps(p, x);
  __m512 q = _mm512_set1_ps(1.19825839466702e-06f);
  q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(1.18534705686654e-04f));
  q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(2.26843463243900e-03f));
  q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(4.89352518554385e-03f));
  return _mm512_div_ps(p, q);
}

// relu(c * tanh(g / c))^2 (or relu(g)^2 when c == 0) rounded to the activation type. tanh is odd and increasing, so
// clamping g at zero first gives the same result as clamping the soft-capped value.
template <bool kBf16>
MOE_PACKED_AVX512_INLINE __m512 Relu2SoftcapRound16(__m512 gate, float softcap, float inv_softcap) noexcept {
  __m512 g = _mm512_max_ps(gate, _mm512_setzero_ps());
  if (softcap > 0.0f) {
    g = _mm512_mul_ps(_mm512_set1_ps(softcap), TanhNonNeg512(_mm512_mul_ps(g, _mm512_set1_ps(inv_softcap))));
  }
  const __m512 sq = _mm512_mul_ps(g, g);
  if constexpr (kBf16) {
    return RoundBf16NearestEven512(sq);
  } else {
    return _mm512_cvtph_ps(_mm512_cvtps_ph(sq, _MM_FROUND_TO_NEAREST_INT));
  }
}

}  // namespace

ORT_MOE_PACKED_CPU_KERNEL
void Relu2SoftcapRoundActAvx512(const float* gate, bool is_bf16, int count, float softcap, float* out) noexcept {
  const float inv_softcap = softcap > 0.0f ? 1.0f / softcap : 0.0f;
  int i = 0;
  if (is_bf16) {
    for (; i + 16 <= count; i += 16) {
      _mm512_storeu_ps(out + i, Relu2SoftcapRound16<true>(_mm512_loadu_ps(gate + i), softcap, inv_softcap));
    }
  } else {
    for (; i + 16 <= count; i += 16) {
      _mm512_storeu_ps(out + i, Relu2SoftcapRound16<false>(_mm512_loadu_ps(gate + i), softcap, inv_softcap));
    }
  }
  if (i < count) {
    const __mmask16 m = static_cast<__mmask16>((1u << (count - i)) - 1u);
    const __m512 g = _mm512_maskz_loadu_ps(m, gate + i);
    _mm512_mask_storeu_ps(out + i, m,
                          is_bf16 ? Relu2SoftcapRound16<true>(g, softcap, inv_softcap)
                                  : Relu2SoftcapRound16<false>(g, softcap, inv_softcap));
  }
}

namespace {

alignas(64) constexpr float kE2M1Values[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// The E2M1 codes of 64 consecutive columns (32 bytes of an N-packed row, two columns a byte, the even one in the low
// nibble) as four vectors in column order.
MOE_PACKED_AVX512_INLINE void DecodeNPacked64(const uint8_t* p, __m512 lut, __m512* w) noexcept {
  const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i lo = _mm256_and_si256(q, m4);
  const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
  const __m256i a = _mm256_unpacklo_epi8(lo, hi);  // columns 0-15 | 32-47
  const __m256i b = _mm256_unpackhi_epi8(lo, hi);  // columns 16-31 | 48-63
  w[0] = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(a)), lut);
  w[1] = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(b)), lut);
  w[2] = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(a, 1)), lut);
  w[3] = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(b, 1)), lut);
}

// V * 16 columns of R rows over all of K. `sc` holds the tile's E8M0 bytes ([V * 16, k_blocks], padded so a 4-byte
// gather at the last byte stays inside). kAct 0 adds each 32-row block up unscaled and applies its per-column scale
// once. kAct 1 and 2 scale and round each weight to BF16 / FP16 first, then store relu(c * tanh(x / c))^2 rounded the same.
template <int V, int R, int kAct>
MOE_PACKED_AVX512_INLINE void NPackedMxfp4Tile(const uint8_t* w, size_t row_bytes, const uint8_t* sc, int k_blocks,
                                               float global_scale, const float* const* x, float* const* out,
                                               float softcap) noexcept {
  const __m512 lut = _mm512_load_ps(kE2M1Values);
  const __m512 g = _mm512_set1_ps(global_scale);
  const __m512i lane_offsets = _mm512_mullo_epi32(
      _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32(k_blocks));
  __m512 acc[R][V];
  for (int r = 0; r < R; ++r) {
    for (int v = 0; v < V; ++v) acc[r][v] = _mm512_setzero_ps();
  }
  for (int kb = 0; kb < k_blocks; ++kb) {
    // The block's per-column scale 2^(code - 127) * g, with code 0 -> 2^-127 and 255 -> NaN as in the scalar LUT.
    // For relu2 (kAct != 0) the scale and each scaled weight round to the activation type before accumulating.
    __m512 scale[V];
    for (int v = 0; v < V; ++v) {
      const __m512i idx = _mm512_add_epi32(lane_offsets, _mm512_set1_epi32(16 * v * k_blocks + kb));
      const __m512i code = _mm512_and_si512(_mm512_i32gather_epi32(idx, sc, 1), _mm512_set1_epi32(0xff));
      __m512i bits = _mm512_slli_epi32(code, 23);
      bits = _mm512_mask_mov_epi32(bits, _mm512_cmpeq_epi32_mask(code, _mm512_setzero_si512()),
                                   _mm512_set1_epi32(0x00400000));
      bits = _mm512_mask_mov_epi32(bits, _mm512_cmpeq_epi32_mask(code, _mm512_set1_epi32(255)),
                                   _mm512_set1_epi32(0x7fc00000));
      scale[v] = _mm512_mul_ps(_mm512_castsi512_ps(bits), g);
      if constexpr (kAct != 0) scale[v] = RoundActivation512<kAct>(scale[v]);
    }
    __m512 part[R][V];
    for (int r = 0; r < R; ++r) {
      for (int v = 0; v < V; ++v) part[r][v] = _mm512_setzero_ps();
    }
    const uint8_t* wk = w + static_cast<size_t>(kb) * 32 * row_bytes;
    const int k0 = kb * 32;
    for (int kk = 0; kk < 32; ++kk, wk += row_bytes) {
      _mm_prefetch(reinterpret_cast<const char*>(wk + 16 * row_bytes), _MM_HINT_T0);
      __m512 xb[R];
      for (int r = 0; r < R; ++r) xb[r] = _mm512_set1_ps(x[r][k0 + kk]);
      for (int h = 0; h < V / 4; ++h) {
        __m512 wv[4];
        DecodeNPacked64(wk + 32 * h, lut, wv);
        if constexpr (kAct != 0) {
          for (int v = 0; v < 4; ++v) wv[v] = RoundActivation512<kAct>(_mm512_mul_ps(wv[v], scale[4 * h + v]));
        }
        for (int r = 0; r < R; ++r) {
          for (int v = 0; v < 4; ++v) part[r][4 * h + v] = _mm512_fmadd_ps(wv[v], xb[r], part[r][4 * h + v]);
        }
      }
    }
    for (int v = 0; v < V; ++v) {
      for (int r = 0; r < R; ++r) {
        acc[r][v] = kAct != 0 ? _mm512_add_ps(acc[r][v], part[r][v])
                              : _mm512_fmadd_ps(part[r][v], scale[v], acc[r][v]);
      }
    }
  }
  const float inv_softcap = softcap > 0.0f ? 1.0f / softcap : 0.0f;
  for (int r = 0; r < R; ++r) {
    for (int v = 0; v < V; ++v) {
      __m512 y = acc[r][v];
      if constexpr (kAct == 1) {
        y = Relu2SoftcapRound16<true>(RoundBf16NearestEven512(y), softcap, inv_softcap);
      } else if constexpr (kAct == 2) {
        y = Relu2SoftcapRound16<false>(_mm512_cvtph_ps(_mm512_cvtps_ph(y, _MM_FROUND_TO_NEAREST_INT)), softcap,
                                       inv_softcap);
      }
      _mm512_storeu_ps(out[r] + 16 * v, y);
    }
  }
}

template <int kAct>
void NPackedMxfp4Range(const uint8_t* weights, const uint8_t* scales, float global_scale, int k, int n,
                       const float* x, int rows, int x_ld, float* out, int out_ld, int n_begin, int n_end,
                       float softcap) noexcept {
  const int k_blocks = k / 32;
  const size_t row_bytes = static_cast<size_t>(n) / 2;
  // The tile's scale bytes, copied so the 4-byte gathers never read past the bank.
  constexpr int kLocalScaleBytes = 16384;
  alignas(64) uint8_t local_scales[kLocalScaleBytes + 64];
  const int max_width = 128 * k_blocks <= kLocalScaleBytes ? 128 : 64;
  for (int c0 = n_begin; c0 < n_end;) {
    const int width = (n_end - c0 >= max_width) ? max_width : 64;
    std::memcpy(local_scales, scales + static_cast<size_t>(c0) * k_blocks, static_cast<size_t>(width) * k_blocks);
    const uint8_t* w = weights + c0 / 2;
    for (int r0 = 0; r0 < rows;) {
      const float* xr[2] = {x + static_cast<size_t>(r0) * x_ld, x + static_cast<size_t>(r0 + 1) * x_ld};
      float* yr[2] = {out + static_cast<size_t>(r0) * out_ld + (c0 - n_begin),
                      out + static_cast<size_t>(r0 + 1) * out_ld + (c0 - n_begin)};
      if (rows - r0 >= 2) {
        // Two rows keep 64 columns in registers; a 128-column tile runs as two halves.
        for (int h = 0; h < width; h += 64) {
          const float* xh[2] = {xr[0], xr[1]};
          float* yh[2] = {yr[0] + h, yr[1] + h};
          NPackedMxfp4Tile<4, 2, kAct>(w + h / 2, row_bytes, local_scales + static_cast<size_t>(h) * k_blocks,
                                       k_blocks, global_scale, xh, yh, softcap);
        }
        r0 += 2;
      } else {
        if (width == 128) {
          NPackedMxfp4Tile<8, 1, kAct>(w, row_bytes, local_scales, k_blocks, global_scale, xr, yr, softcap);
        } else {
          NPackedMxfp4Tile<4, 1, kAct>(w, row_bytes, local_scales, k_blocks, global_scale, xr, yr, softcap);
        }
        r0 += 1;
      }
    }
    c0 += width;
  }
}

}  // namespace

ORT_MOE_PACKED_CPU_KERNEL
void Mxfp4NPackedGemvAvx512(const uint8_t* weights, const uint8_t* scales, float global_scale, int k, int n,
                            const float* x, int rows, int x_ld, float* out, int out_ld, int n_begin,
                            int n_end) noexcept {
  NPackedMxfp4Range<0>(weights, scales, global_scale, k, n, x, rows, x_ld, out, out_ld, n_begin, n_end, 0.0f);
}

ORT_MOE_PACKED_CPU_KERNEL
void Mxfp4NPackedRelu2Avx512(const uint8_t* weights, const uint8_t* scales, float global_scale, int k, int n,
                             const float* x, int rows, int x_ld, float* out, int out_ld, int n_begin, int n_end,
                             float softcap, bool is_bf16) noexcept {
  if (is_bf16) {
    NPackedMxfp4Range<1>(weights, scales, global_scale, k, n, x, rows, x_ld, out, out_ld, n_begin, n_end, softcap);
  } else {
    NPackedMxfp4Range<2>(weights, scales, global_scale, k, n, x, rows, x_ld, out, out_ld, n_begin, n_end, softcap);
  }
}

ORT_MOE_PACKED_CPU_KERNEL
void QuantizeRowQ8Avx512(const float* x, int K, GgufQ8Block* out_q8) noexcept {
  const int nb = K / 32;
  const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  int b = 0;
  for (; b + 2 <= nb; b += 2) {
    const __m512 v0 = _mm512_loadu_ps(x + (b + 0) * 32 + 0);
    const __m512 v1 = _mm512_loadu_ps(x + (b + 0) * 32 + 16);
    const __m512 v2 = _mm512_loadu_ps(x + (b + 1) * 32 + 0);
    const __m512 v3 = _mm512_loadu_ps(x + (b + 1) * 32 + 16);
    const __m512 a0 = _mm512_max_ps(_mm512_and_ps(v0, sign_mask), _mm512_and_ps(v1, sign_mask));
    const __m512 a1 = _mm512_max_ps(_mm512_and_ps(v2, sign_mask), _mm512_and_ps(v3, sign_mask));
    const float max0 = _mm512_reduce_max_ps(a0);
    const float max1 = _mm512_reduce_max_ps(a1);

    auto finish_one = [&](const __m512& lo16, const __m512& hi16, float mabs, GgufQ8Block* blk) {
      if (!(mabs > 0.0f)) {
        blk->d = 0.0f;
        blk->bsum = 0;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(blk->qs), _mm256_setzero_si256());
        return;
      }
      const float d = mabs / 127.0f;
      const float id = 127.0f / mabs;
      __m512 s_lo, s_hi;
      if (id <= FLT_MAX) {
        const __m512 vid = _mm512_set1_ps(id);
        s_lo = _mm512_mul_ps(lo16, vid);
        s_hi = _mm512_mul_ps(hi16, vid);
      } else {
        const __m512 vm = _mm512_set1_ps(mabs);
        const __m512 c127 = _mm512_set1_ps(127.0f);
        s_lo = _mm512_mul_ps(_mm512_div_ps(lo16, vm), c127);
        s_hi = _mm512_mul_ps(_mm512_div_ps(hi16, vm), c127);
      }
      const __m512i q_lo = _mm512_cvtps_epi32(s_lo);
      const __m512i q_hi = _mm512_cvtps_epi32(s_hi);
      const __m256i p01 = _mm256_packs_epi32(_mm512_castsi512_si256(q_lo), _mm512_extracti32x8_epi32(q_lo, 1));
      const __m256i p23 = _mm256_packs_epi32(_mm512_castsi512_si256(q_hi), _mm512_extracti32x8_epi32(q_hi, 1));
      const __m256i p8_raw = _mm256_max_epi8(_mm256_packs_epi16(p01, p23), _mm256_set1_epi8(-127));
      const __m256i qs_i8 = _mm256_permutevar8x32_epi32(p8_raw, perm);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(blk->qs), qs_i8);
      const __m256i sad = _mm256_sad_epu8(_mm256_xor_si256(qs_i8, _mm256_set1_epi8(-128)), _mm256_setzero_si256());
      const __m128i sad128 = _mm_add_epi64(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
      blk->d = d;
      blk->bsum = static_cast<int32_t>(_mm_cvtsi128_si64(sad128) + _mm_extract_epi64(sad128, 1) - 4096);
    };
    finish_one(v0, v1, max0, out_q8 + b + 0);
    finish_one(v2, v3, max1, out_q8 + b + 1);
  }
  for (; b < nb; ++b) {
    QuantizeRowQ8Avx2(x + b * 32, 32, out_q8 + b);
  }
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRowQ8Avx512(int type, const uint8_t* row, const GgufQ8Block* x_q8, int K, float* out) noexcept {
  float out4[4];
  const GgufQ8Block* x_arr[1] = {x_q8};
  float* out_arr[1] = {out4};
  if (!VecDotRow4xQ8BatchTplAvx512<1>(type, row, row, row, row, x_arr, K, out_arr)) {
    return false;
  }
  *out = out4[0];
  return true;
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRow4xQ8Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                         const GgufQ8Block* x_q8, int K, float* out4) noexcept {
  const GgufQ8Block* x_arr[1] = {x_q8};
  float* out_arr[1] = {out4};
  return VecDotRow4xQ8BatchTplAvx512<1>(type, r0, r1, r2, r3, x_arr, K, out_arr);
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRow4xQ8Batch2Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               const GgufQ8Block* x_qa, const GgufQ8Block* x_qb,
                               int K, float* out4_a, float* out4_b) noexcept {
  const GgufQ8Block* x_arr[2] = {x_qa, x_qb};
  float* out_arr[2] = {out4_a, out4_b};
  return VecDotRow4xQ8BatchTplAvx512<2>(type, r0, r1, r2, r3, x_arr, K, out_arr);
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRow8xQ8Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                         const uint8_t* r4, const uint8_t* r5, const uint8_t* r6, const uint8_t* r7,
                         const GgufQ8Block* x_q8, int K, float* out8, const RowPrefetch* pf) noexcept {
  const GgufQ8Block* x_arr[1] = {x_q8};
  float* out_arr[1] = {out8};
  return VecDotRow8xQ8BatchTplAvx512<1>(type, r0, r1, r2, r3, r4, r5, r6, r7, x_arr, K, out_arr, pf);
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRow8xQ8Batch2Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               const uint8_t* r4, const uint8_t* r5, const uint8_t* r6, const uint8_t* r7,
                               const GgufQ8Block* x_qa, const GgufQ8Block* x_qb,
                               int K, float* out8_a, float* out8_b, const RowPrefetch* pf) noexcept {
  const GgufQ8Block* x_arr[2] = {x_qa, x_qb};
  float* out_arr[2] = {out8_a, out8_b};
  return VecDotRow8xQ8BatchTplAvx512<2>(type, r0, r1, r2, r3, r4, r5, r6, r7, x_arr, K, out_arr, pf);
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRow4xQ8Batch4Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               const GgufQ8Block* x_qa, const GgufQ8Block* x_qb,
                               const GgufQ8Block* x_qc, const GgufQ8Block* x_qd,
                               int K, float* out4_a, float* out4_b, float* out4_c, float* out4_d) noexcept {
  const GgufQ8Block* x_arr[4] = {x_qa, x_qb, x_qc, x_qd};
  float* out_arr[4] = {out4_a, out4_b, out4_c, out4_d};
  return VecDotRow4xQ8BatchTplAvx512<4>(type, r0, r1, r2, r3, x_arr, K, out_arr);
}

ORT_MOE_PACKED_CPU_KERNEL
bool VecDotRow4xQ8Batch8Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               const GgufQ8Block* const* x8, int K, float* const* out8) noexcept {
  const GgufQ8Block* x_arr[8] = {x8[0], x8[1], x8[2], x8[3], x8[4], x8[5], x8[6], x8[7]};
  float* out_arr[8] = {out8[0], out8[1], out8[2], out8[3], out8[4], out8[5], out8[6], out8[7]};
  return VecDotRow4xQ8BatchTplAvx512<8>(type, r0, r1, r2, r3, x_arr, K, out_arr);
}

}  // namespace moe_packed_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#if defined(MOE_PACKED_POP_AVX512_CLANG_TARGET)
#pragma clang attribute pop
#undef MOE_PACKED_POP_AVX512_CLANG_TARGET
#endif

#if defined(MOE_PACKED_POP_AVX512_GCC_TARGET)
#pragma GCC pop_options
#undef MOE_PACKED_POP_AVX512_GCC_TARGET
#endif

#endif  // ORT_MOE_PACKED_CPU_X86_64
