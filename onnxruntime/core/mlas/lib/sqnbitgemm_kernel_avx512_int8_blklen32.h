#pragma once
#include <algorithm>
#include <cassert>
#include <utility>

#include "qnbitgemm.h"
#include "sqnbitgemm_kernel_avx_common.h"
#include "sqnbitgemm_kernel_avx2_int8_blklen32.h"
#include "sqnbitgemm_kernel_avx512_int8_blklen64.h"

MLAS_DECLSPEC_ALIGN(static const uint32_t MasksAvx512BlkLen32[48], 64) = {
    0x00000000, 0x00000000, 0x00000002, 0x00000002, 0x00000000, 0x00000000, 0x00000002, 0x00000002,
    0x00000001, 0x00000001, 0x00000003, 0x00000003, 0x00000001, 0x00000001, 0x00000003, 0x00000003,
    0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff,
    0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff,
    0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00,
    0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00
};

static MLAS_FORCEINLINE void
load_4blk_4b_packed_blklen32(const std::byte* QuantBDataPtr, __m512i& bv0_64_epi8, __m512i& bv1_64_epi8)
{
    // | v0 v64 | v1 v65 | ... | v62 v126 | v63 v127 |
    const __m512i bv_packed = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr));
    const __m512i low_mask = _mm512_set1_epi8(0x0F);
    bv0_64_epi8 = _mm512_and_si512(bv_packed, low_mask);                          // 0~63
    bv1_64_epi8 = _mm512_srli_epi16(_mm512_sub_epi8(bv_packed, bv0_64_epi8), 4);  // 64~127
}

static const uint32_t index_array[16] = {0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 3, 3, 1, 1, 3, 3};

static MLAS_FORCEINLINE void
accumulate_blklen32_r1c1blk4_avx512(
  const __m512i& av0_64_epi8,
  const __m512i& av1_64_epi8,
  const std::byte* QuantBDataPtr,
  const float* scale_a,
  const float* scale_b,
  __m512& acc0)
{
    __m512i bv0_64_epi8, bv1_64_epi8;
    load_4blk_4b_packed_blklen32(QuantBDataPtr, bv0_64_epi8, bv1_64_epi8);

    const __m128 scale_b_ps = _mm_loadu_ps(scale_b);  // 0123
    {
        const __m128 scale_a0_ps = _mm_loadu_ps(scale_a);  // 0123
        const __m128 scale_a0b_ps = _mm_mul_ps(scale_b_ps, scale_a0_ps);
        __m512 scale_a0b_16_ps = _mm512_broadcast_f32x4(scale_a0b_ps);  // 0123012301230123

        __m512i idx = _mm512_set_epi32(3, 3, 1, 1, 3, 3, 1, 1, 2, 2, 0, 0, 2, 2, 0, 0);
        // __m512i idx = _mm512_loadu_epi8(&index_array[0]);
        scale_a0b_16_ps = _mm512_permutexvar_ps(idx, scale_a0b_16_ps);  // 0022002211331133

        const __m512i dot0_32_epi16 = _mm512_maddubs_epi16(bv0_64_epi8, av0_64_epi8);  // 0~0,1~1
        const __m512i dot1_32_epi16 = _mm512_maddubs_epi16(bv1_64_epi8, av1_64_epi8);  // 2~2,3~3

        const __m512i t1 = _mm512_unpacklo_epi64(dot0_32_epi16, dot1_32_epi16);  // 00002222000022221111333311113333
        const __m512i t2 = _mm512_unpackhi_epi64(dot0_32_epi16, dot1_32_epi16);  // 00002222000022221111333311113333
        const __m512i sum_32_epi16 = _mm512_add_epi16(t1, t2);                   // 00002222000022221111333311113333
        const __m512i one_32_epi16 = generate_ones_32_epi16();
        const __m512i sum_16_epi32 = _mm512_madd_epi16(one_32_epi16, sum_32_epi16);  // 0022002211331133
        const __m512 sum_16_ps = _mm512_cvtepi32_ps(sum_16_epi32);
        acc0 = _mm512_fmadd_ps(sum_16_ps, scale_a0b_16_ps, acc0);
    }
}

static MLAS_FORCEINLINE void
accumulate_blklen32_r2c1blk4_avx512(
    const __m512i& av00_64_epi8,
    const __m512i& av01_64_epi8,
    const __m512i& av10_64_epi8,
    const __m512i& av11_64_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_a1,
    const float* scale_b,
    __m512& acc0,
    __m512& acc1
)
{
    __m512i bv0_64_epi8, bv1_64_epi8;
    load_2blk_4b_packed_blklen64(QuantBDataPtr, bv0_64_epi8, bv1_64_epi8);

    const __m128 scale_b_ps = _mm_loadu_ps(scale_b); // 0123
    {
        const __m128 scale_a0_ps = _mm_loadu_ps(scale_a0);  // 0123
        const __m128 scale_a0b_ps = _mm_mul_ps(scale_b_ps, scale_a0_ps);
        __m512 scale_a0b_16_ps = _mm512_broadcast_f32x4(scale_a0b_ps);  // 0123012301230123

        __m512i idx = _mm512_set_epi32(3, 3, 1, 1, 3, 3, 1, 1, 2, 2, 0, 0, 2, 2, 0, 0);
        // __m512i idx = _mm512_loadu_epi8(&index_array[0]);
        scale_a0b_16_ps = _mm512_permutexvar_ps(idx, scale_a0b_16_ps);  // 0022002211331133

        const __m512i dot0_32_epi16 = _mm512_maddubs_epi16(bv0_64_epi8, av00_64_epi8);  // 0~0,1~1
        const __m512i dot1_32_epi16 = _mm512_maddubs_epi16(bv1_64_epi8, av01_64_epi8);  // 2~2,3~3

        const __m512i t1 = _mm512_unpacklo_epi64(dot0_32_epi16, dot1_32_epi16);  // 00002222000022221111333311113333
        const __m512i t2 = _mm512_unpackhi_epi64(dot0_32_epi16, dot1_32_epi16);  // 00002222000022221111333311113333
        const __m512i sum_32_epi16 = _mm512_add_epi16(t1, t2);                   // 00002222000022221111333311113333
        const __m512i one_32_epi16 = generate_ones_32_epi16();
        const __m512i sum_16_epi32 = _mm512_madd_epi16(one_32_epi16, sum_32_epi16);  // 0022002211331133
        const __m512 sum_16_ps = _mm512_cvtepi32_ps(sum_16_epi32);
        acc0 = _mm512_fmadd_ps(sum_16_ps, scale_a0b_16_ps, acc0);
    }
    {
        const __m128 scale_a1_ps = _mm_loadu_ps(scale_a1);  // 0123
        const __m128 scale_a1b_ps = _mm_mul_ps(scale_b_ps, scale_a1_ps);
        __m512 scale_a1b_16_ps = _mm512_broadcast_f32x4(scale_a1b_ps);  // 0123012301230123

        __m512i idx = _mm512_set_epi32(3, 3, 1, 1, 3, 3, 1, 1, 2, 2, 0, 0, 2, 2, 0, 0);
        // __m512i idx = _mm512_loadu_epi8(&index_array[0]);
        scale_a1b_16_ps = _mm512_permutexvar_ps(idx, scale_a1b_16_ps);  // 0022002211331133

        const __m512i dot0_32_epi16 = _mm512_maddubs_epi16(bv0_64_epi8, av10_64_epi8);  // 0~0,1~1
        const __m512i dot1_32_epi16 = _mm512_maddubs_epi16(bv1_64_epi8, av11_64_epi8);  // 2~2,3~3

        const __m512i t1 = _mm512_unpacklo_epi64(dot0_32_epi16, dot1_32_epi16);  // 00002222000022221111333311113333
        const __m512i t2 = _mm512_unpackhi_epi64(dot0_32_epi16, dot1_32_epi16);  // 00002222000022221111333311113333
        const __m512i sum_32_epi16 = _mm512_add_epi16(t1, t2);                   // 00002222000022221111333311113333
        const __m512i one_32_epi16 = generate_ones_32_epi16();
        const __m512i sum_16_epi32 = _mm512_madd_epi16(one_32_epi16, sum_32_epi16);  // 0022002211331133
        const __m512 sum_16_ps = _mm512_cvtepi32_ps(sum_16_epi32);
        acc1 = _mm512_fmadd_ps(sum_16_ps, scale_a1b_16_ps, acc1);
    }
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r1c1blk4_avx512(
    const __m512i& av00_64_epi8,
    const __m512i& av01_64_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_b,
    __m512& acc0
)
{
    const __m512i bv0_64_epi8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr));
    const __m512i bv1_64_epi8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr + 64));
    const __m512i low_mask = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32 + 16));
    const __m512i high_mask = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32 + 32));
    const __m512i bv0_low_64_epi8 = _mm512_and_si512(bv0_64_epi8, low_mask);
    const __m512i bv0_high_64_epi8 = _mm512_and_si512(bv0_64_epi8, high_mask);
    const __m512i bv1_low_64_epi8 = _mm512_and_si512(bv1_64_epi8, low_mask);
    const __m512i bv1_high_64_epi8 = _mm512_and_si512(bv1_64_epi8, high_mask);

    const __m128 scale_b_ps = _mm_loadu_ps(scale_b); // 0123
    const __m512i idx = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32));
    const __m512i one_32_epi16 = generate_ones_32_epi16();

    // row 0
    const __m128 scale_a0_ps = _mm_loadu_ps(scale_a0); // 0123
    const __m128 scale_a0b_ps = _mm_mul_ps(scale_b_ps, scale_a0_ps);
    __m512 scale_a0b_16_ps = _mm512_insertf32x4(_mm512_setzero_ps(), scale_a0b_ps, 0);

    scale_a0b_16_ps = _mm512_permutexvar_ps(idx, scale_a0b_16_ps); // 00220022 11331133

    const __m512i dot00_low_32_epi16 = _mm512_maddubs_epi16(bv0_low_64_epi8, av00_64_epi8);
    const __m512i dot00_high_32_epi16 = _mm512_maddubs_epi16(bv0_high_64_epi8, av00_64_epi8);
    const __m512i dot01_low_32_epi16 = _mm512_maddubs_epi16(bv1_low_64_epi8, av01_64_epi8);
    const __m512i dot01_high_32_epi16 = _mm512_maddubs_epi16(bv1_high_64_epi8, av01_64_epi8);

    const __m512i dot00_low_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot00_low_32_epi16); // 00000000 11111111
    const __m512i dot00_high_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot00_high_32_epi16);
    const __m512i dot01_low_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot01_low_32_epi16); // 22222222 33333333
    const __m512i dot01_high_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot01_high_32_epi16);

    const __m512i dot00_16_epi32 = _mm512_add_epi32(dot00_low_16_epi32, dot00_high_16_epi32);
    const __m512i dot01_16_epi32 = _mm512_add_epi32(dot01_low_16_epi32, dot01_high_16_epi32);

    const __m512i t01 = _mm512_unpacklo_epi64(dot00_16_epi32, dot01_16_epi32); // 00220022 11331133
    const __m512i t02 = _mm512_unpackhi_epi64(dot00_16_epi32, dot01_16_epi32);
    const __m512i sum0_16_epi32 = _mm512_add_epi32(t01, t02);

    const __m512 sum0_16_ps = _mm512_cvtepi32_ps(sum0_16_epi32);
    acc0 = _mm512_fmadd_ps(sum0_16_ps, scale_a0b_16_ps, acc0);
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r2c1blk4_avx512(
    const __m512i& av00_64_epi8,
    const __m512i& av01_64_epi8,
    const __m512i& av10_64_epi8,
    const __m512i& av11_64_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_a1,
    const float* scale_b,
    __m512& acc0,
    __m512& acc1
)
{
    const __m512i bv0_64_epi8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr));
    const __m512i bv1_64_epi8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr + 64));
    const __m512i low_mask = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32 + 16));
    const __m512i high_mask = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32 + 32));
    const __m512i bv0_low_64_epi8 = _mm512_and_si512(bv0_64_epi8, low_mask);
    const __m512i bv0_high_64_epi8 = _mm512_and_si512(bv0_64_epi8, high_mask);
    const __m512i bv1_low_64_epi8 = _mm512_and_si512(bv1_64_epi8, low_mask);
    const __m512i bv1_high_64_epi8 = _mm512_and_si512(bv1_64_epi8, high_mask);

    const __m128 scale_b_ps = _mm_loadu_ps(scale_b); // 0123
    const __m512i idx = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32));
    const __m512i one_32_epi16 = generate_ones_32_epi16();

    // row 0
    const __m128 scale_a0_ps = _mm_loadu_ps(scale_a0); // 0123
    const __m128 scale_a0b_ps = _mm_mul_ps(scale_b_ps, scale_a0_ps);
    __m512 scale_a0b_16_ps = _mm512_insertf32x4(_mm512_setzero_ps(), scale_a0b_ps, 0);

    scale_a0b_16_ps = _mm512_permutexvar_ps(idx, scale_a0b_16_ps); // 00220022 11331133

    const __m512i dot00_low_32_epi16 = _mm512_maddubs_epi16(bv0_low_64_epi8, av00_64_epi8);
    const __m512i dot00_high_32_epi16 = _mm512_maddubs_epi16(bv0_high_64_epi8, av00_64_epi8);
    const __m512i dot01_low_32_epi16 = _mm512_maddubs_epi16(bv1_low_64_epi8, av01_64_epi8);
    const __m512i dot01_high_32_epi16 = _mm512_maddubs_epi16(bv1_high_64_epi8, av01_64_epi8);

    const __m512i dot00_low_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot00_low_32_epi16); // 00000000 11111111
    const __m512i dot00_high_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot00_high_32_epi16);
    const __m512i dot01_low_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot01_low_32_epi16); // 22222222 33333333
    const __m512i dot01_high_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot01_high_32_epi16);

    const __m512i dot00_16_epi32 = _mm512_add_epi32(dot00_low_16_epi32, dot00_high_16_epi32);
    const __m512i dot01_16_epi32 = _mm512_add_epi32(dot01_low_16_epi32, dot01_high_16_epi32);

    const __m512i t01 = _mm512_unpacklo_epi64(dot00_16_epi32, dot01_16_epi32); // 00220022 11331133
    const __m512i t02 = _mm512_unpackhi_epi64(dot00_16_epi32, dot01_16_epi32);
    const __m512i sum0_16_epi32 = _mm512_add_epi32(t01, t02);

    const __m512 sum0_16_ps = _mm512_cvtepi32_ps(sum0_16_epi32);
    acc0 = _mm512_fmadd_ps(sum0_16_ps, scale_a0b_16_ps, acc0);

    // row 1
    const __m128 scale_a1_ps = _mm_loadu_ps(scale_a1); // 0123
    const __m128 scale_a1b_ps = _mm_mul_ps(scale_b_ps, scale_a1_ps);
    __m512 scale_a1b_16_ps = _mm512_insertf32x4(_mm512_setzero_ps(), scale_a1b_ps, 0);

    scale_a1b_16_ps = _mm512_permutexvar_ps(idx, scale_a1b_16_ps); // 00220022 11331133

    const __m512i dot10_low_32_epi16 = _mm512_maddubs_epi16(bv0_low_64_epi8, av10_64_epi8);
    const __m512i dot10_high_32_epi16 = _mm512_maddubs_epi16(bv0_high_64_epi8, av10_64_epi8);
    const __m512i dot11_low_32_epi16 = _mm512_maddubs_epi16(bv1_low_64_epi8, av11_64_epi8);
    const __m512i dot11_high_32_epi16 = _mm512_maddubs_epi16(bv1_high_64_epi8, av11_64_epi8);

    const __m512i dot10_low_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot10_low_32_epi16); // 00000000 11111111
    const __m512i dot10_high_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot10_high_32_epi16);
    const __m512i dot11_low_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot11_low_32_epi16); // 22222222 33333333
    const __m512i dot11_high_16_epi32 = _mm512_madd_epi16(one_32_epi16, dot11_high_32_epi16);

    const __m512i dot10_16_epi32 = _mm512_add_epi32(dot10_low_16_epi32, dot10_high_16_epi32);
    const __m512i dot11_16_epi32 = _mm512_add_epi32(dot11_low_16_epi32, dot11_high_16_epi32);

    const __m512i t11 = _mm512_unpacklo_epi64(dot10_16_epi32, dot11_16_epi32); // 00220022 11331133
    const __m512i t12 = _mm512_unpackhi_epi64(dot10_16_epi32, dot11_16_epi32);
    const __m512i sum1_16_epi32 = _mm512_add_epi32(t11, t12);

    const __m512 sum1_16_ps = _mm512_cvtepi32_ps(sum1_16_epi32);
    acc1 = _mm512_fmadd_ps(sum1_16_ps, scale_a1b_16_ps, acc1);
}

static MLAS_FORCEINLINE void
accumulate_blklen32_r1c1blk4_avx512vnni(
    const __m512i& av0_64_epi8,
    const __m512i& av1_64_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a,
    const float* scale_b,
    __m512& acc0
)
{
    __m512i bv0_64_epi8, bv1_64_epi8;
    load_4blk_4b_packed_blklen32(QuantBDataPtr, bv0_64_epi8, bv1_64_epi8);

    const __m128 scale_b_ps = _mm_loadu_ps(scale_b);  // 0123
    {
        const __m128 scale_a0_ps = _mm_loadu_ps(scale_a);  // 0123
        const __m128 scale_a0b_ps = _mm_mul_ps(scale_b_ps, scale_a0_ps);
        __m512 scale_a0b_16_ps = _mm512_broadcast_f32x4(scale_a0b_ps);  // 0123012301230123

        __m512i idx = _mm512_set_epi32(3, 3, 1, 1, 3, 3, 1, 1, 2, 2, 0, 0, 2, 2, 0, 0);
        //__m512i idx = _mm512_loadu_epi8(&index_array[0]);
        scale_a0b_16_ps = _mm512_permutexvar_ps(idx, scale_a0b_16_ps);  // 0022002211331133

        const __m512i dot0_16_epi32 = _mm512_dpbusd_epi32(_mm512_setzero_epi32(), bv0_64_epi8, av0_64_epi8);  // 0000000011111111
        const __m512i dot1_16_epi32 = _mm512_dpbusd_epi32(_mm512_setzero_epi32(), bv1_64_epi8, av1_64_epi8);  // 2222222233333333

        const __m512i t1_16_epi32 = _mm512_unpacklo_epi64(dot0_16_epi32, dot1_16_epi32);  // 0022002211331133
        const __m512i t2_16_epi32 = _mm512_unpackhi_epi64(dot0_16_epi32, dot1_16_epi32);  // 0022002211331133
        const __m512i sum_16_epi32 = _mm512_add_epi32(t1_16_epi32, t2_16_epi32);          // 0022002211331133
        const __m512 sum_16_ps = _mm512_cvtepi32_ps(sum_16_epi32);
        acc0 = _mm512_fmadd_ps(sum_16_ps, scale_a0b_16_ps, acc0);
    }
}

static MLAS_FORCEINLINE void
accumulate_blklen32_r2c1blk4_avx512vnni(
    const __m512i& av00_64_epi8,
    const __m512i& av01_64_epi8,
    const __m512i& av10_64_epi8,
    const __m512i& av11_64_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_a1,
    const float* scale_b,
    __m512& acc0,
    __m512& acc1
)
{
    __m512i bv0_64_epi8, bv1_64_epi8;
    load_2blk_4b_packed_blklen64(QuantBDataPtr, bv0_64_epi8, bv1_64_epi8);
    __m512i idx = _mm512_set_epi32(3, 3, 1, 1, 3, 3, 1, 1, 2, 2, 0, 0, 2, 2, 0, 0);
    //__m512i idx = _mm512_loadu_epi8(&index_array[0]);

    const __m128 scale_b_ps = _mm_loadu_ps(scale_b);  // 0123
    {
        const __m128 scale_a0_ps = _mm_loadu_ps(scale_a0);  // 0123
        const __m128 scale_a0b_ps = _mm_mul_ps(scale_b_ps, scale_a0_ps);
        __m512 scale_a0b_16_ps = _mm512_broadcast_f32x4(scale_a0b_ps);  // 0123012301230123

        scale_a0b_16_ps = _mm512_permutexvar_ps(idx, scale_a0b_16_ps);  // 0022002211331133

        const __m512i dot0_16_epi32 = _mm512_dpbusd_epi32(_mm512_setzero_epi32(), bv0_64_epi8, av00_64_epi8);  // 0000000011111111
        const __m512i dot1_16_epi32 = _mm512_dpbusd_epi32(_mm512_setzero_epi32(), bv1_64_epi8, av01_64_epi8);  // 2222222233333333

        const __m512i t1_16_epi32 = _mm512_unpacklo_epi64(dot0_16_epi32, dot1_16_epi32);  // 0022002211331133
        const __m512i t2_16_epi32 = _mm512_unpackhi_epi64(dot0_16_epi32, dot1_16_epi32);  // 0022002211331133
        const __m512i sum_16_epi32 = _mm512_add_epi32(t1_16_epi32, t2_16_epi32);          // 0022002211331133
        const __m512 sum_16_ps = _mm512_cvtepi32_ps(sum_16_epi32);
        acc0 = _mm512_fmadd_ps(sum_16_ps, scale_a0b_16_ps, acc0);
    }
    {
        const __m128 scale_a1_ps = _mm_loadu_ps(scale_a1);  // 0123
        const __m128 scale_a1b_ps = _mm_mul_ps(scale_b_ps, scale_a1_ps);
        __m512 scale_a1b_16_ps = _mm512_broadcast_f32x4(scale_a1b_ps);  // 0123012301230123

        scale_a1b_16_ps = _mm512_permutexvar_ps(idx, scale_a1b_16_ps);  // 0022002211331133

        const __m512i dot0_32_epi16 = _mm512_dpbusd_epi32(_mm512_setzero_epi32(), bv0_64_epi8, av10_64_epi8);  // 0000000011111111
        const __m512i dot1_32_epi16 = _mm512_dpbusd_epi32(_mm512_setzero_epi32(), bv1_64_epi8, av11_64_epi8);  // 2222222233333333

        const __m512i t1_16_epi32 = _mm512_unpacklo_epi64(dot0_32_epi16, dot1_32_epi16);  // 0022002211331133
        const __m512i t2_16_epi32 = _mm512_unpackhi_epi64(dot0_32_epi16, dot1_32_epi16);  // 0022002211331133
        const __m512i sum_16_epi32 = _mm512_add_epi32(t1_16_epi32, t2_16_epi32);          // 0022002211331133
        const __m512 sum_16_ps = _mm512_cvtepi32_ps(sum_16_epi32);
        acc1 = _mm512_fmadd_ps(sum_16_ps, scale_a1b_16_ps, acc1);
    }
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r1c1blk4_avx512vnni(
    const __m512i& av00_64_epi8,
    const __m512i& av01_64_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_b,
    __m512& acc0
)
{
    __m512i bv0_64_epi8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr));
    __m512i bv1_64_epi8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr + 64));
    __m512i idx = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32));

    const __m128 scale_b_ps = _mm_loadu_ps(scale_b);  // 0123

    const __m128 scale_a0_ps = _mm_loadu_ps(scale_a0);  // 0123
    const __m128 scale_a0b_ps = _mm_mul_ps(scale_b_ps, scale_a0_ps);
    __m512 scale_a0b_16_ps = _mm512_insertf32x4(_mm512_setzero_ps(), scale_a0b_ps, 0);

    scale_a0b_16_ps = _mm512_permutexvar_ps(idx, scale_a0b_16_ps);  // 0022002211331133

    const __m512i dot0_16_epi32 = _mm512_dpbusd_epi32(_mm512_setzero_epi32(), bv0_64_epi8, av00_64_epi8);  // 0000000011111111
    const __m512i dot1_16_epi32 = _mm512_dpbusd_epi32(_mm512_setzero_epi32(), bv1_64_epi8, av01_64_epi8);  // 2222222233333333

    const __m512i t1_16_epi32 = _mm512_unpacklo_epi64(dot0_16_epi32, dot1_16_epi32);  // 0022002211331133
    const __m512i t2_16_epi32 = _mm512_unpackhi_epi64(dot0_16_epi32, dot1_16_epi32);  // 0022002211331133
    const __m512i sum_16_epi32 = _mm512_add_epi32(t1_16_epi32, t2_16_epi32);          // 0022002211331133
    const __m512 sum_16_ps = _mm512_cvtepi32_ps(sum_16_epi32);
    acc0 = _mm512_fmadd_ps(sum_16_ps, scale_a0b_16_ps, acc0);
}

MLAS_FORCEINLINE void
accumulate_1blk_dot_avx512vnni(const __m256i& av_32_epi8, const __m256i& bv_32_epi8, const float& combined_scale, __m256& acc)
{
    __m256i sum_8_epi32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), bv_32_epi8, av_32_epi8);
    const __m256 sum_ps = _mm256_cvtepi32_ps(sum_8_epi32);
    acc = _mm256_fmadd_ps(sum_ps, _mm256_set1_ps(combined_scale), acc);
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r2c1blk4_avx512vnni(
    const __m512i& av00_64_epi8,
    const __m512i& av01_64_epi8,
    const __m512i& av10_64_epi8,
    const __m512i& av11_64_epi8,
    const std::byte* QuantBDataPtr,
    const __m128& scale_a0_ps,
    const __m128& scale_a1_ps,
    const float* scale_b,
    const __m512i& idx,
    __m512& acc0,
    __m512& acc1
)
{
    const __m512i bv0_64_epi8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr));
    const __m512i bv1_64_epi8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr + 64));
    const __m128 scale_b_ps = _mm_loadu_ps(scale_b);
    const __m512i zero = _mm512_setzero_si512();

    // row 0
    {
        const __m512 scale_a0b_16_ps =
            _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(_mm_mul_ps(scale_b_ps, scale_a0_ps)));
        const __m512i dot0 = _mm512_dpbusd_epi32(zero, bv0_64_epi8, av00_64_epi8);
        const __m512i dot1 = _mm512_dpbusd_epi32(zero, bv1_64_epi8, av01_64_epi8);
        const __m512i sum = _mm512_add_epi32(_mm512_unpacklo_epi64(dot0, dot1),
                                             _mm512_unpackhi_epi64(dot0, dot1));
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), scale_a0b_16_ps, acc0);
    }
    // row 1
    {
        const __m512 scale_a1b_16_ps =
            _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(_mm_mul_ps(scale_b_ps, scale_a1_ps)));
        const __m512i dot0 = _mm512_dpbusd_epi32(zero, bv0_64_epi8, av10_64_epi8);
        const __m512i dot1 = _mm512_dpbusd_epi32(zero, bv1_64_epi8, av11_64_epi8);
        const __m512i sum = _mm512_add_epi32(_mm512_unpacklo_epi64(dot0, dot1),
                                             _mm512_unpackhi_epi64(dot0, dot1));
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), scale_a1b_16_ps, acc1);
    }
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r4c1blk4_avx512vnni(
    const __m512i& av00, const __m512i& av01,
    const __m512i& av10, const __m512i& av11,
    const __m512i& av20, const __m512i& av21,
    const __m512i& av30, const __m512i& av31,
    const std::byte* QuantBDataPtr,
    const __m128& sa0, const __m128& sa1, const __m128& sa2, const __m128& sa3,
    const float* scale_b,
    const __m512i& idx,
    __m512& acc0, __m512& acc1, __m512& acc2, __m512& acc3
)
{
    const __m512i bv0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr));
    const __m512i bv1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantBDataPtr + 64));
    const __m128 sb = _mm_loadu_ps(scale_b);
    const __m512i zero = _mm512_setzero_si512();

    auto accum_row = [&](const __m512i& a0, const __m512i& a1, const __m128& sa, __m512& acc) {
        const __m512 sc = _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(_mm_mul_ps(sb, sa)));
        const __m512i d0 = _mm512_dpbusd_epi32(zero, bv0, a0);
        const __m512i d1 = _mm512_dpbusd_epi32(zero, bv1, a1);
        const __m512i s = _mm512_add_epi32(_mm512_unpacklo_epi64(d0, d1),
                                           _mm512_unpackhi_epi64(d0, d1));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), sc, acc);
    };

    accum_row(av00, av01, sa0, acc0);
    accum_row(av10, av11, sa1, acc1);
    accum_row(av20, av21, sa2, acc2);
    accum_row(av30, av31, sa3, acc3);
}

MLAS_FORCEINLINE void
Q8Int8GemmR4xC4BlkLen32Avx512Vnni(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth = 8;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows4 = 4;
    constexpr size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen32);
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = PerAccuBlk4 * BlkDataSizeInBytes;
    const __m512i idx = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32));

    assert(CountM % NRows4 == 0);
    assert(CountN % NCols4 == 0);

    for (size_t m = 0; m < CountM; m += NRows4) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        auto* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n += NCols4) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;
            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc[NRows4 * NCols4];
            for (size_t i = 0; i < NRows4 * NCols4; ++i) {
                acc[i] = _mm512_setzero_ps();
            }

            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av00 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr));
                const __m512i av01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 64));
                const __m512i av10 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + lda));
                const __m512i av11 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + lda + 64));
                const __m512i av20 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 2 * lda));
                const __m512i av21 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 2 * lda + 64));
                const __m512i av30 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 3 * lda));
                const __m512i av31 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 3 * lda + 64));

                const __m128 sa0 = _mm_loadu_ps(QuantAScalePtr);
                const __m128 sa1 = _mm_loadu_ps(QuantAScalePtr + BlockCountK);
                const __m128 sa2 = _mm_loadu_ps(QuantAScalePtr + 2 * BlockCountK);
                const __m128 sa3 = _mm_loadu_ps(QuantAScalePtr + 3 * BlockCountK);

                accumulate_q8_blklen32_r4c1blk4_avx512vnni(
                    av00, av01, av10, av11, av20, av21, av30, av31,
                    QuantBDataPtr, sa0, sa1, sa2, sa3, QuantBScalePtr, idx,
                    acc[0], acc[4], acc[8], acc[12]);
                accumulate_q8_blklen32_r4c1blk4_avx512vnni(
                    av00, av01, av10, av11, av20, av21, av30, av31,
                    QuantBDataPtr + StrideQuantBData, sa0, sa1, sa2, sa3, QuantBScalePtr + PerAccuBlk4, idx,
                    acc[1], acc[5], acc[9], acc[13]);
                accumulate_q8_blklen32_r4c1blk4_avx512vnni(
                    av00, av01, av10, av11, av20, av21, av30, av31,
                    QuantBDataPtr + 2 * StrideQuantBData, sa0, sa1, sa2, sa3, QuantBScalePtr + 2 * PerAccuBlk4, idx,
                    acc[2], acc[6], acc[10], acc[14]);
                accumulate_q8_blklen32_r4c1blk4_avx512vnni(
                    av00, av01, av10, av11, av20, av21, av30, av31,
                    QuantBDataPtr + 3 * StrideQuantBData, sa0, sa1, sa2, sa3, QuantBScalePtr + 3 * PerAccuBlk4, idx,
                    acc[3], acc[7], acc[11], acc[15]);

                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += StrideQuantBData * NCols4;
                QuantBScalePtr += PerAccuBlk4 * NCols4;
            }

            __m256 acc2[NRows4 * NCols4];
            for (size_t i = 0; i < NRows4 * NCols4; ++i) {
                acc2[i] = h_add_512(acc[i]);
            }

            for (; k_blks_remaining > 0; --k_blks_remaining) {
                const __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr));
                const __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr + lda));
                const __m256i av2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr + 2 * lda));
                const __m256i av3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr + 3 * lda));

                const float sa0 = *QuantAScalePtr;
                const float sa1 = *(QuantAScalePtr + BlockCountK);
                const float sa2 = *(QuantAScalePtr + 2 * BlockCountK);
                const float sa3 = *(QuantAScalePtr + 3 * BlockCountK);

                for (size_t c = 0; c < NCols4; ++c) {
                    const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantBDataPtr + c * BlkDataSizeInBytes));
                    const float sb = QuantBScalePtr[c];
                    accumulate_1blk_dot_avx512vnni(av0, bv, sa0 * sb, acc2[0 * NCols4 + c]);
                    accumulate_1blk_dot_avx512vnni(av1, bv, sa1 * sb, acc2[1 * NCols4 + c]);
                    accumulate_1blk_dot_avx512vnni(av2, bv, sa2 * sb, acc2[2 * NCols4 + c]);
                    accumulate_1blk_dot_avx512vnni(av3, bv, sa3 * sb, acc2[3 * NCols4 + c]);
                }

                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes * NCols4;
                QuantBScalePtr += NCols4;
            }

            __m128 acc_r0 = FoldAccumulators(acc2[0], acc2[1], acc2[2], acc2[3]);
            __m128 acc_r1 = FoldAccumulators(acc2[4], acc2[5], acc2[6], acc2[7]);
            __m128 acc_r2 = FoldAccumulators(acc2[8], acc2[9], acc2[10], acc2[11]);
            __m128 acc_r3 = FoldAccumulators(acc2[12], acc2[13], acc2[14], acc2[15]);
            if (BiasPtr != nullptr) {
                const __m128 bias_4_ps = _mm_loadu_ps(BiasPtr);
                acc_r0 = _mm_add_ps(acc_r0, bias_4_ps);
                acc_r1 = _mm_add_ps(acc_r1, bias_4_ps);
                acc_r2 = _mm_add_ps(acc_r2, bias_4_ps);
                acc_r3 = _mm_add_ps(acc_r3, bias_4_ps);
            }
            _mm_storeu_ps(SumPtr, acc_r0);
            _mm_storeu_ps(SumPtr + ldc, acc_r1);
            _mm_storeu_ps(SumPtr + 2 * ldc, acc_r2);
            _mm_storeu_ps(SumPtr + 3 * ldc, acc_r3);

            QuantBDataColPtr += NCols4 * BlockCountK * BlkDataSizeInBytes;
            QuantBScaleColPtr += NCols4 * BlockCountK;
            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

static MLAS_FORCEINLINE void
accumulate_q4_blklen32_r4c1blk4_avx512vnni(
    const __m512i& av00, const __m512i& av01,
    const __m512i& av10, const __m512i& av11,
    const __m512i& av20, const __m512i& av21,
    const __m512i& av30, const __m512i& av31,
    const std::byte* QuantBDataPtr,
    const __m128& sa0, const __m128& sa1, const __m128& sa2, const __m128& sa3,
    const float* scale_b,
    const __m512i& idx,
    __m512& acc0, __m512& acc1, __m512& acc2, __m512& acc3
)
{
    __m512i bv0, bv1;
    load_4blk_4b_packed_blklen32(QuantBDataPtr, bv0, bv1);
    const __m128 sb = _mm_loadu_ps(scale_b);
    const __m512i zero = _mm512_setzero_si512();

    auto accum_row = [&](const __m512i& a0, const __m512i& a1, const __m128& sa, __m512& acc) {
        const __m512 sc = _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(_mm_mul_ps(sb, sa)));
        const __m512i d0 = _mm512_dpbusd_epi32(zero, bv0, a0);
        const __m512i d1 = _mm512_dpbusd_epi32(zero, bv1, a1);
        const __m512i s = _mm512_add_epi32(_mm512_unpacklo_epi64(d0, d1),
                                           _mm512_unpackhi_epi64(d0, d1));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), sc, acc);
    };

    accum_row(av00, av01, sa0, acc0);
    accum_row(av10, av11, sa1, acc1);
    accum_row(av20, av21, sa2, acc2);
    accum_row(av30, av31, sa3, acc3);
}

MLAS_FORCEINLINE void
Q4Int8GemmR4xC4BlkLen32Avx512Vnni(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows4 = 4;
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = PerAccuBlk4 * BlkDataSizeInBytes16;
    const __m512i idx = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32));

    assert(CountM % NRows4 == 0);
    assert(CountN % NCols4 == 0);

    for (size_t m = 0; m < CountM; m += NRows4) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        auto* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n += NCols4) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;
            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc[NRows4 * NCols4];
            for (size_t i = 0; i < NRows4 * NCols4; ++i) {
                acc[i] = _mm512_setzero_ps();
            }

            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av00 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr));
                const __m512i av01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 64));
                const __m512i av10 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + lda));
                const __m512i av11 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + lda + 64));
                const __m512i av20 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 2 * lda));
                const __m512i av21 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 2 * lda + 64));
                const __m512i av30 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 3 * lda));
                const __m512i av31 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 3 * lda + 64));

                const __m128 sa0 = _mm_loadu_ps(QuantAScalePtr);
                const __m128 sa1 = _mm_loadu_ps(QuantAScalePtr + BlockCountK);
                const __m128 sa2 = _mm_loadu_ps(QuantAScalePtr + 2 * BlockCountK);
                const __m128 sa3 = _mm_loadu_ps(QuantAScalePtr + 3 * BlockCountK);

                accumulate_q4_blklen32_r4c1blk4_avx512vnni(
                    av00, av01, av10, av11, av20, av21, av30, av31,
                    QuantBDataPtr, sa0, sa1, sa2, sa3, QuantBScalePtr, idx,
                    acc[0], acc[4], acc[8], acc[12]);
                accumulate_q4_blklen32_r4c1blk4_avx512vnni(
                    av00, av01, av10, av11, av20, av21, av30, av31,
                    QuantBDataPtr + StrideQuantBData, sa0, sa1, sa2, sa3, QuantBScalePtr + PerAccuBlk4, idx,
                    acc[1], acc[5], acc[9], acc[13]);
                accumulate_q4_blklen32_r4c1blk4_avx512vnni(
                    av00, av01, av10, av11, av20, av21, av30, av31,
                    QuantBDataPtr + 2 * StrideQuantBData, sa0, sa1, sa2, sa3, QuantBScalePtr + 2 * PerAccuBlk4, idx,
                    acc[2], acc[6], acc[10], acc[14]);
                accumulate_q4_blklen32_r4c1blk4_avx512vnni(
                    av00, av01, av10, av11, av20, av21, av30, av31,
                    QuantBDataPtr + 3 * StrideQuantBData, sa0, sa1, sa2, sa3, QuantBScalePtr + 3 * PerAccuBlk4, idx,
                    acc[3], acc[7], acc[11], acc[15]);

                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += StrideQuantBData * NCols4;
                QuantBScalePtr += PerAccuBlk4 * NCols4;
            }

            __m256 acc2[NRows4 * NCols4];
            for (size_t i = 0; i < NRows4 * NCols4; ++i) {
                acc2[i] = h_add_512(acc[i]);
            }

            for (; k_blks_remaining > 0; --k_blks_remaining) {
                const __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr));
                const __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr + lda));
                const __m256i av2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr + 2 * lda));
                const __m256i av3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr + 3 * lda));

                const float sa0 = *QuantAScalePtr;
                const float sa1 = *(QuantAScalePtr + BlockCountK);
                const float sa2 = *(QuantAScalePtr + 2 * BlockCountK);
                const float sa3 = *(QuantAScalePtr + 3 * BlockCountK);

                for (size_t c = 0; c < NCols4; ++c) {
                    const __m128i bv_packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(QuantBDataPtr + c * BlkDataSizeInBytes16));
                    __m256i bv = _mm256_set_m128i(_mm_srli_epi16(bv_packed, 4), bv_packed);
                    bv = _mm256_and_si256(_mm256_set1_epi8(0x0F), bv);
                    const float sb = QuantBScalePtr[c];
                    accumulate_1blk_dot_avx512vnni(av0, bv, sa0 * sb, acc2[0 * NCols4 + c]);
                    accumulate_1blk_dot_avx512vnni(av1, bv, sa1 * sb, acc2[1 * NCols4 + c]);
                    accumulate_1blk_dot_avx512vnni(av2, bv, sa2 * sb, acc2[2 * NCols4 + c]);
                    accumulate_1blk_dot_avx512vnni(av3, bv, sa3 * sb, acc2[3 * NCols4 + c]);
                }

                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes16 * NCols4;
                QuantBScalePtr += NCols4;
            }

            __m128 acc_r0 = FoldAccumulators(acc2[0], acc2[1], acc2[2], acc2[3]);
            __m128 acc_r1 = FoldAccumulators(acc2[4], acc2[5], acc2[6], acc2[7]);
            __m128 acc_r2 = FoldAccumulators(acc2[8], acc2[9], acc2[10], acc2[11]);
            __m128 acc_r3 = FoldAccumulators(acc2[12], acc2[13], acc2[14], acc2[15]);
            if (BiasPtr != nullptr) {
                const __m128 bias_4_ps = _mm_loadu_ps(BiasPtr);
                acc_r0 = _mm_add_ps(acc_r0, bias_4_ps);
                acc_r1 = _mm_add_ps(acc_r1, bias_4_ps);
                acc_r2 = _mm_add_ps(acc_r2, bias_4_ps);
                acc_r3 = _mm_add_ps(acc_r3, bias_4_ps);
            }
            _mm_storeu_ps(SumPtr, acc_r0);
            _mm_storeu_ps(SumPtr + ldc, acc_r1);
            _mm_storeu_ps(SumPtr + 2 * ldc, acc_r2);
            _mm_storeu_ps(SumPtr + 3 * ldc, acc_r3);

            QuantBDataColPtr += NCols4 * BlockCountK * BlkDataSizeInBytes16;
            QuantBScaleColPtr += NCols4 * BlockCountK;
            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

// Fused M=1 symmetric 4-bit BlkLen=32 AVX-512 VNNI kernel:
// Fuses the -8.0f * sum_k(QuantBScale[n, k] * ABlockSum[k]) zero-point correction
// using the already-loaded QuantBScale, avoiding reading QuantBBlkSum from DRAM.
MLAS_FORCEINLINE void
Q4Int8GemmM1SymBlkLen32Avx512Vnni(
    const std::byte* QuantA,
    const float* QuantAScale,
    const float* ABlockSum,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    constexpr size_t PerAccuBlk4 = 4;

    const size_t multipleCols = CountN & ~size_t(3);
    const size_t remainingCols = CountN - multipleCols;

    const std::byte* QuantBDataColPtr = QuantBData;
    const float* QuantBScaleColPtr = QuantBScale;
    const float* BiasPtr = Bias;
    float* SumPtr = C;

    const __m512i idx = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32));
    const __m512i zero = _mm512_setzero_si512();
    const __m128 neg8 = _mm_set1_ps(-8.0f);

    for (size_t n = 0; n < multipleCols; n += NCols4) {
        const std::byte* QuantAPtr = QuantA;
        const float* QuantAScalePtr = QuantAScale;
        const float* ABlockSumPtr = ABlockSum;
        const std::byte* QuantBDataPtr = QuantBDataColPtr;
        const float* QuantBScalePtr = QuantBScaleColPtr;

        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        __m128 zp0 = _mm_setzero_ps();
        __m128 zp1 = _mm_setzero_ps();
        __m128 zp2 = _mm_setzero_ps();
        __m128 zp3 = _mm_setzero_ps();

        size_t k_blks_remaining = BlockCountK;
        for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
            const __m512i av0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr));
            const __m512i av1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 64));
            const __m128 sa = _mm_loadu_ps(QuantAScalePtr);
            const __m128 a_bs = _mm_loadu_ps(ABlockSumPtr);

            auto accum_col = [&](const std::byte* b_ptr, const float* sb_ptr, __m512& acc, __m128& zp_acc) {
                __m512i bv0, bv1;
                load_4blk_4b_packed_blklen32(b_ptr, bv0, bv1);
                const __m128 sb = _mm_loadu_ps(sb_ptr);
                zp_acc = _mm_fmadd_ps(sb, a_bs, zp_acc);
                const __m512 sc = _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(_mm_mul_ps(sb, sa)));
                const __m512i d0 = _mm512_dpbusd_epi32(zero, bv0, av0);
                const __m512i d1 = _mm512_dpbusd_epi32(zero, bv1, av1);
                const __m512i s = _mm512_add_epi32(_mm512_unpacklo_epi64(d0, d1),
                                                   _mm512_unpackhi_epi64(d0, d1));
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), sc, acc);
            };

            accum_col(QuantBDataPtr, QuantBScalePtr, acc0, zp0);
            accum_col(QuantBDataPtr + PerAccuBlk4 * BlkDataSizeInBytes16, QuantBScalePtr + PerAccuBlk4, acc1, zp1);
            accum_col(QuantBDataPtr + 2 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantBScalePtr + 2 * PerAccuBlk4, acc2, zp2);
            accum_col(QuantBDataPtr + 3 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantBScalePtr + 3 * PerAccuBlk4, acc3, zp3);

            QuantAPtr += BlkLen32 * PerAccuBlk4;
            QuantAScalePtr += PerAccuBlk4;
            ABlockSumPtr += PerAccuBlk4;
            QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk4 * NCols4;
            QuantBScalePtr += PerAccuBlk4 * NCols4;
        }

        __m256 acc2_0 = h_add_512(acc0);
        __m256 acc2_1 = h_add_512(acc1);
        __m256 acc2_2 = h_add_512(acc2);
        __m256 acc2_3 = h_add_512(acc3);

        // Horizontally fold [zp0, zp1, zp2, zp3] into one 4-lane vector [sum(zp0), sum(zp1), sum(zp2), sum(zp3)].
        __m128 zp_01 = _mm_hadd_ps(zp0, zp1);
        __m128 zp_23 = _mm_hadd_ps(zp2, zp3);
        __m128 zp_sum4 = _mm_hadd_ps(zp_01, zp_23);

        while (k_blks_remaining-- > 0) {
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr));
            const float sa0 = *QuantAScalePtr;
            zp_sum4 = _mm_fmadd_ps(_mm_loadu_ps(QuantBScalePtr), _mm_broadcast_ss(ABlockSumPtr), zp_sum4);

            auto accum_tail = [&](const std::byte* b_ptr, float scale, __m256& acc2) {
                const __m128i bv_packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_ptr));
                __m256i bv = _mm256_set_m128i(_mm_srli_epi16(bv_packed, 4), bv_packed);
                bv = _mm256_and_si256(_mm256_set1_epi8(0x0F), bv);
                accumulate_1blk_dot_avx512vnni(av, bv, scale, acc2);
            };
            accum_tail(QuantBDataPtr, sa0 * QuantBScalePtr[0], acc2_0);
            accum_tail(QuantBDataPtr + BlkDataSizeInBytes16, sa0 * QuantBScalePtr[1], acc2_1);
            accum_tail(QuantBDataPtr + 2 * BlkDataSizeInBytes16, sa0 * QuantBScalePtr[2], acc2_2);
            accum_tail(QuantBDataPtr + 3 * BlkDataSizeInBytes16, sa0 * QuantBScalePtr[3], acc2_3);

            QuantAPtr += BlkLen32;
            QuantAScalePtr++;
            ABlockSumPtr++;
            QuantBDataPtr += BlkDataSizeInBytes16 * NCols4;
            QuantBScalePtr += NCols4;
        }

        __m128 acc_r0 = FoldAccumulators(acc2_0, acc2_1, acc2_2, acc2_3);
        acc_r0 = _mm_fmadd_ps(zp_sum4, neg8, acc_r0);
        if (BiasPtr != nullptr) {
            acc_r0 = _mm_add_ps(acc_r0, _mm_loadu_ps(BiasPtr));
        }
        _mm_storeu_ps(SumPtr, acc_r0);

        QuantBDataColPtr += NCols4 * BlockCountK * BlkDataSizeInBytes16;
        QuantBScaleColPtr += NCols4 * BlockCountK;
        BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
        SumPtr += NCols4;
    }

    for (size_t n = 0; n < remainingCols; ++n) {
        const std::byte* QuantAPtr = QuantA;
        const float* QuantAScalePtr = QuantAScale;
        const float* ABlockSumPtr = ABlockSum;
        const std::byte* QuantBDataPtr = QuantBDataColPtr;
        const float* QuantBScalePtr = QuantBScaleColPtr;

        __m512 acc0 = _mm512_setzero_ps();
        float zp_sum = 0.0f;
        size_t k_blks_remaining = BlockCountK;
        for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
            const __m512i av0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr));
            const __m512i av1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(QuantAPtr + 64));
            zp_sum += QuantBScalePtr[0] * ABlockSumPtr[0] + QuantBScalePtr[1] * ABlockSumPtr[1] +
                      QuantBScalePtr[2] * ABlockSumPtr[2] + QuantBScalePtr[3] * ABlockSumPtr[3];
            accumulate_blklen32_r1c1blk4_avx512vnni(av0, av1, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0);

            QuantAPtr += BlkLen32 * PerAccuBlk4;
            QuantAScalePtr += PerAccuBlk4;
            ABlockSumPtr += PerAccuBlk4;
            QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk4;
            QuantBScalePtr += PerAccuBlk4;
        }
        __m256 acc2 = h_add_512(acc0);
        while (k_blks_remaining-- > 0) {
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantAPtr));
            zp_sum += QuantBScalePtr[0] * ABlockSumPtr[0];
            const __m128i bv_packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(QuantBDataPtr));
            __m256i bv = _mm256_set_m128i(_mm_srli_epi16(bv_packed, 4), bv_packed);
            bv = _mm256_and_si256(_mm256_set1_epi8(0x0F), bv);
            accumulate_1blk_dot_avx512vnni(av, bv, (*QuantAScalePtr) * QuantBScalePtr[0], acc2);
            QuantAPtr += BlkLen32;
            QuantAScalePtr++;
            ABlockSumPtr++;
            QuantBDataPtr += BlkDataSizeInBytes16;
            QuantBScalePtr++;
        }
        float val = hsum_float_8(acc2) - 8.0f * zp_sum;
        if (BiasPtr != nullptr) {
            val += *BiasPtr++;
        }
        *SumPtr++ = val;
        QuantBDataColPtr += BlockCountK * BlkDataSizeInBytes16;
        QuantBScaleColPtr += BlockCountK;
    }
}

template <bool vnni>
static MLAS_FORCEINLINE void
accumulate_blklen32_r1c1blk1_avx512(
    const __m256i& av00_32_epi8,
    const std::byte* QuantBDataPtr,
    const float& combined_scale00,
    __m256& acc0
)
{
    if constexpr (vnni) {
        // | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
        const __m128i bv_packed0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(QuantBDataPtr));
        __m256i bv_32_epi8 = _mm256_set_m128i(_mm_srli_epi16(bv_packed0, 4), bv_packed0);
        bv_32_epi8 = _mm256_and_si256(_mm256_set1_epi8(0x0F), bv_32_epi8);
        accumulate_1blk_dot_avx512vnni(av00_32_epi8, bv_32_epi8, combined_scale00, acc0);
    } else {
        accumulate_blklen32_r1c1blk1_avx2<false>(av00_32_epi8, QuantBDataPtr, combined_scale00, acc0);
    }
}

template <bool vnni>
static MLAS_FORCEINLINE void
accumulate_blklen32_r2c1blk1_avx512(
    const __m256i& av00_32_epi8,
    const __m256i& av10_32_epi8,
    const std::byte* QuantBDataPtr,
    const float& combined_scale00,
    const float& combined_scale10,
    __m256& acc0,
    __m256& acc1
)
{
    if constexpr (vnni) {
        // | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
        const __m128i bv_packed0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(QuantBDataPtr));
        __m256i bv_32_epi8 = _mm256_set_m128i(_mm_srli_epi16(bv_packed0, 4), bv_packed0);
        bv_32_epi8 = _mm256_and_si256(_mm256_set1_epi8(0x0F), bv_32_epi8);

        accumulate_1blk_dot_avx512vnni(av00_32_epi8, bv_32_epi8, combined_scale00, acc0);
        accumulate_1blk_dot_avx512vnni(av10_32_epi8, bv_32_epi8, combined_scale10, acc1);
    } else {
        accumulate_blklen32_r2c1blk1_avx2<false>(av00_32_epi8, av10_32_epi8, QuantBDataPtr, combined_scale00, combined_scale10, acc0, acc1);
    }
}

template <bool vnni>
static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r1c1blk1_avx512(
    const __m256i& av00_32_epi8,
    const std::byte* QuantBDataPtr,
    float combined_scale00,
    __m256& acc0
)
{
    if constexpr (vnni) {
        const __m256i bv_32_epi8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantBDataPtr));
        accumulate_1blk_dot_avx512vnni(av00_32_epi8, bv_32_epi8, combined_scale00, acc0);
    } else {
        accumulate_q8_blklen32_r1c1blk1_avx2<false>(av00_32_epi8, QuantBDataPtr, combined_scale00, acc0);
    }
}

template <bool vnni>
static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r2c1blk1_avx512(
    const __m256i& av00_32_epi8,
    const __m256i& av10_32_epi8,
    const std::byte* QuantBDataPtr,
    float combined_scale00,
    float combined_scale10,
    __m256& acc0,
    __m256& acc1
)
{
    if constexpr (vnni) {
        const __m256i bv_32_epi8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(QuantBDataPtr));
        accumulate_1blk_dot_avx512vnni(av00_32_epi8, bv_32_epi8, combined_scale00, acc0);
        accumulate_1blk_dot_avx512vnni(av10_32_epi8, bv_32_epi8, combined_scale10, acc1);
    } else {
        accumulate_q8_blklen32_r2c1blk1_avx2<false>(av00_32_epi8, av10_32_epi8, QuantBDataPtr, combined_scale00, combined_scale10, acc0, acc1);
    }
}

template <bool vnni>
MLAS_FORCEINLINE void
Q4Int8GemmR2xC4BlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);

    // process 2 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = PerAccuBlk4 * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    //const size_t StrideQuantBScale = BlockCountK;

    assert(CountM % NRows2 == 0);
    assert(CountN % NCols4 == 0);

    for (size_t m = 0; m < CountM; m += NRows2) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        auto* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n += NCols4) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;

            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc[NCols4 * NRows2] = {
                _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
                _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
            };

            size_t k_blks_remaining = BlockCountK;
            // process 2 blks of 64 4b weights a time
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av_00_epi8 = _mm512_loadu_si512((const __m512i*)QuantAPtr);
                const __m512i av_01_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + 64));
                const __m512i av_10_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + lda));
                const __m512i av_11_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + lda + 64));

                if constexpr (vnni) {
                    accumulate_blklen32_r2c1blk4_avx512vnni(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8,
                        QuantBDataPtr, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr,
                        acc[0], acc[NCols4]
                    );
                    accumulate_blklen32_r2c1blk4_avx512vnni(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + StrideQuantBData,
                        QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + PerAccuBlk4,
                        acc[1], acc[NCols4 + 1]
                    );
                    accumulate_blklen32_r2c1blk4_avx512vnni(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8,
                        QuantBDataPtr + 2 * StrideQuantBData, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 2 * PerAccuBlk4,
                        acc[2], acc[NCols4 + 2]
                    );
                    accumulate_blklen32_r2c1blk4_avx512vnni(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8,
                        QuantBDataPtr + 3 * StrideQuantBData, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 3 * PerAccuBlk4,
                        acc[3], acc[NCols4 + 3]
                    );
                } else {
                    accumulate_blklen32_r2c1blk4_avx512(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8,
                        QuantBDataPtr, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr,
                        acc[0], acc[NCols4]
                    );
                    accumulate_blklen32_r2c1blk4_avx512(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + StrideQuantBData,
                        QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + PerAccuBlk4,
                        acc[1], acc[NCols4 + 1]
                    );
                    accumulate_blklen32_r2c1blk4_avx512(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8,
                        QuantBDataPtr + 2 * StrideQuantBData, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 2 * PerAccuBlk4,
                        acc[2], acc[NCols4 + 2]
                    );
                    accumulate_blklen32_r2c1blk4_avx512(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8,
                        QuantBDataPtr + 3 * StrideQuantBData, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 3 * PerAccuBlk4,
                        acc[3], acc[NCols4 + 3]
                    );
                }

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += StrideQuantBData * NCols4;
                QuantBScalePtr += PerAccuBlk4 * NCols4;
            }  // k_blks_remaining

            __m256 acc2[NCols4 * NRows2] = {
                h_add_512(acc[0]),
                h_add_512(acc[1]),
                h_add_512(acc[2]),
                h_add_512(acc[3]),
                h_add_512(acc[4]),
                h_add_512(acc[5]),
                h_add_512(acc[6]),
                h_add_512(acc[7])
            };

            while (k_blks_remaining-- > 0) {
                // load A
                const std::byte* QuantABlk0 = QuantAPtr;
                const __m256i av_00_epi8 = _mm256_loadu_si256((const __m256i*)QuantABlk0);
                const __m256i av_10_epi8 = _mm256_loadu_si256((const __m256i*)(QuantABlk0 + lda));

                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_a10 = *(QuantAScalePtr + BlockCountK);

                {
                    // Col0
                    const float scale_00 = scale_a00 * (QuantBScalePtr)[0];
                    const float scale_10 = scale_a10 * (QuantBScalePtr)[0];
                    accumulate_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr, scale_00, scale_10, acc2[0], acc2[NCols4]);
                }

                {
                    // Col1
                    const float scale_00 = scale_a00 * (QuantBScalePtr + 1)[0];
                    const float scale_10 = scale_a10 * (QuantBScalePtr + 1)[0];
                    accumulate_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr + BlkDataSizeInBytes16, scale_00, scale_10, acc2[1], acc2[NCols4 + 1]);
                }

                {
                    // Col2
                    const float scale_00 = scale_a00 * (QuantBScalePtr + 2)[0];
                    const float scale_10 = scale_a10 * (QuantBScalePtr + 2)[0];
                    accumulate_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr + 2 * BlkDataSizeInBytes16, scale_00, scale_10, acc2[2], acc2[NCols4 + 2]);
                }

                {
                    // Col3
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 3)[0];
                    const float& scale_10 = scale_a10 * (QuantBScalePtr + 3)[0];
                    accumulate_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr + 3 * BlkDataSizeInBytes16, scale_00, scale_10, acc2[3], acc2[NCols4 + 3]);
                }
                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes16 * NCols4;
                QuantBScalePtr += NCols4;
            }  // k_blks_remaining

            __m128 acc_r0 = FoldAccumulators(acc2[0], acc2[1], acc2[2], acc2[3]);
            __m128 acc_r1 = FoldAccumulators(acc2[NCols4 + 0], acc2[NCols4 + 1], acc2[NCols4 + 2], acc2[NCols4 + 3]);
            if (BiasPtr != nullptr) {
                const __m128 bias_4_ps = _mm_loadu_ps(BiasPtr);
                acc_r0 = _mm_add_ps(acc_r0, bias_4_ps);
                acc_r1 = _mm_add_ps(acc_r1, bias_4_ps);
            }
            _mm_storeu_ps(SumPtr, acc_r0);
            _mm_storeu_ps(SumPtr + ldc, acc_r1);

            // move to next NCols columns
            QuantBDataColPtr += NCols4 * BlockCountK * BlkDataSizeInBytes16;
            QuantBScaleColPtr += NCols4 * BlockCountK;

            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

template <bool vnni>
MLAS_FORCEINLINE void
Q8Int8GemmR2xC4BlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth = 8;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen32);
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = PerAccuBlk4 * BlkDataSizeInBytes;

    assert(CountM % NRows2 == 0);
    assert(CountN % NCols4 == 0);

    for (size_t m = 0; m < CountM; m += NRows2) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        auto* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n += NCols4) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;

            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc[NCols4 * NRows2] = {
                _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
                _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
            };

            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av_00_epi8 = _mm512_loadu_si512((const __m512i*)QuantAPtr);
                const __m512i av_01_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + 64));
                const __m512i av_10_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + lda));
                const __m512i av_11_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + lda + 64));

                if constexpr (vnni) {
                    const __m512i idx = _mm512_load_si512(reinterpret_cast<const __m512i*>(MasksAvx512BlkLen32));
                    const __m128 sa0 = _mm_loadu_ps(QuantAScalePtr);
                    const __m128 sa1 = _mm_loadu_ps(QuantAScalePtr + BlockCountK);
                    accumulate_q8_blklen32_r2c1blk4_avx512vnni(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr, sa0, sa1, QuantBScalePtr, idx, acc[0], acc[NCols4]);
                    accumulate_q8_blklen32_r2c1blk4_avx512vnni(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + StrideQuantBData, sa0, sa1, QuantBScalePtr + PerAccuBlk4, idx, acc[1], acc[NCols4 + 1]);
                    accumulate_q8_blklen32_r2c1blk4_avx512vnni(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 2 * StrideQuantBData, sa0, sa1, QuantBScalePtr + 2 * PerAccuBlk4, idx, acc[2], acc[NCols4 + 2]);
                    accumulate_q8_blklen32_r2c1blk4_avx512vnni(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 3 * StrideQuantBData, sa0, sa1, QuantBScalePtr + 3 * PerAccuBlk4, idx, acc[3], acc[NCols4 + 3]);
                } else {
                    accumulate_q8_blklen32_r2c1blk4_avx512(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc[0], acc[NCols4]);
                    accumulate_q8_blklen32_r2c1blk4_avx512(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + StrideQuantBData, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + PerAccuBlk4, acc[1], acc[NCols4 + 1]);
                    accumulate_q8_blklen32_r2c1blk4_avx512(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 2 * StrideQuantBData, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 2 * PerAccuBlk4, acc[2], acc[NCols4 + 2]);
                    accumulate_q8_blklen32_r2c1blk4_avx512(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 3 * StrideQuantBData, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 3 * PerAccuBlk4, acc[3], acc[NCols4 + 3]);
                }

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += StrideQuantBData * NCols4;
                QuantBScalePtr += PerAccuBlk4 * NCols4;
            }  // k_blks_remaining

            __m256 acc2[NCols4 * NRows2] = {
                h_add_512(acc[0]),
                h_add_512(acc[1]),
                h_add_512(acc[2]),
                h_add_512(acc[3]),
                h_add_512(acc[4]),
                h_add_512(acc[5]),
                h_add_512(acc[6]),
                h_add_512(acc[7])
            };

            for (; k_blks_remaining > 0; --k_blks_remaining) {
                // load A
                const __m256i av_00_epi8 = _mm256_loadu_si256((const __m256i*)QuantAPtr);
                const __m256i av_10_epi8 = _mm256_loadu_si256((const __m256i*)(QuantAPtr + lda));

                const float scale_a00 = *QuantAScalePtr;
                const float scale_a10 = *(QuantAScalePtr + BlockCountK);

                const float scale_00 = scale_a00 * (QuantBScalePtr)[0], scale_10 = scale_a10 * (QuantBScalePtr)[0];
                accumulate_q8_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr, scale_00, scale_10, acc2[0], acc2[NCols4]);

                const float scale_01 = scale_a00 * (QuantBScalePtr + 1)[0], scale_11 = scale_a10 * (QuantBScalePtr + 1)[0];
                accumulate_q8_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr + BlkDataSizeInBytes, scale_01, scale_11, acc2[1], acc2[NCols4 + 1]);

                const float scale_02 = scale_a00 * (QuantBScalePtr + 2)[0], scale_12 = scale_a10 * (QuantBScalePtr + 2)[0];
                accumulate_q8_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr + 2 * BlkDataSizeInBytes, scale_02, scale_12, acc2[2], acc2[NCols4 + 2]);

                const float scale_03 = scale_a00 * (QuantBScalePtr + 3)[0], scale_13 = scale_a10 * (QuantBScalePtr + 3)[0];
                accumulate_q8_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr + 3 * BlkDataSizeInBytes, scale_03, scale_13, acc2[3], acc2[NCols4 + 3]);

                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes * NCols4;
                QuantBScalePtr += NCols4;
            }  // k_blks_remaining

            __m128 acc_r0 = FoldAccumulators(acc2[0], acc2[1], acc2[2], acc2[3]);
            __m128 acc_r1 = FoldAccumulators(acc2[NCols4 + 0], acc2[NCols4 + 1], acc2[NCols4 + 2], acc2[NCols4 + 3]);
            if (BiasPtr != nullptr) {
                const __m128 bias_4_ps = _mm_loadu_ps(BiasPtr);
                acc_r0 = _mm_add_ps(acc_r0, bias_4_ps);
                acc_r1 = _mm_add_ps(acc_r1, bias_4_ps);
            }
            _mm_storeu_ps(SumPtr, acc_r0);
            _mm_storeu_ps(SumPtr + ldc, acc_r1);

            // move to next NCols columns
            QuantBDataColPtr += NCols4 * BlockCountK * BlkDataSizeInBytes;
            QuantBScaleColPtr += NCols4 * BlockCountK;

            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

template <bool vnni>
void MLAS_FORCEINLINE
Q4Int8GemmR2C1BlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);

    // process 2 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBScale = BlockCountK;

    assert(CountM % NRows2 == 0);
    assert(CountN < NCols4);

    for (size_t m = 0; m < CountM; m += NRows2) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        float* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n++) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;

            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();

            size_t k_blks_remaining = BlockCountK;
            // process 2 blks of 64 4b weights a time
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av_00_epi8 = _mm512_loadu_si512((const __m512i*)QuantAPtr);
                const __m512i av_01_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + 64));
                const __m512i av_10_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + lda));
                const __m512i av_11_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + lda + 64));

                if constexpr (vnni) {
                    accumulate_blklen32_r2c1blk4_avx512vnni(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr,
                        QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc0, acc1
                    );
                } else {
                    accumulate_blklen32_r2c1blk4_avx512(
                        av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr,
                        QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc0, acc1
                    );
                }

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            __m256 acc20 = h_add_512(acc0);
            __m256 acc21 = h_add_512(acc1);
            while (k_blks_remaining-- > 0) {
                // load A
                const std::byte* QuantABlk0 = QuantAPtr;
                const __m256i av_00_epi8 = _mm256_loadu_si256((const __m256i*)QuantABlk0);
                const __m256i av_10_epi8 = _mm256_loadu_si256((const __m256i*)(QuantABlk0 + lda));

                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_a10 = *(QuantAScalePtr + BlockCountK);

                const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                const float& scale_10 = scale_a10 * (QuantBScalePtr)[0];
                accumulate_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr, scale_00, scale_10, acc20, acc21);

                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes16;
                QuantBScalePtr++;
            }

            *SumPtr = hsum_float_8(acc20);
            *(SumPtr + ldc) = hsum_float_8(acc21);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
                *(SumPtr + ldc) += *BiasPtr;
            }

            // move to next column
            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += StrideQuantBScale;

            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

template <bool vnni>
void MLAS_FORCEINLINE
Q8Int8GemmR2C1BlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth = 8;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen32);
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = BlockCountK * BlkDataSizeInBytes;
    const size_t StrideQuantBScale = BlockCountK;

    assert(CountM % NRows2 == 0);
    assert(CountN < NCols4);

    for (size_t m = 0; m < CountM; m += NRows2) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        float* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n++) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;

            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();

            size_t k_blks_remaining = BlockCountK;
            // process 2 blks of 64 4b weights a time
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av_00_epi8 = _mm512_loadu_si512((const __m512i*)QuantAPtr);
                const __m512i av_01_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + 64));
                const __m512i av_10_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + lda));
                const __m512i av_11_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + lda + 64));

                if constexpr (vnni) {
                    accumulate_q8_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0);
                    accumulate_q8_blklen32_r1c1blk4_avx512vnni(av_10_epi8, av_11_epi8, QuantBDataPtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc1);
                } else {
                    accumulate_q8_blklen32_r2c1blk4_avx512(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc0, acc1);
                }

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            __m256 acc20 = h_add_512(acc0);
            __m256 acc21 = h_add_512(acc1);
            for (; k_blks_remaining > 0; --k_blks_remaining) {
                const __m256i av_00_epi8 = _mm256_loadu_si256((const __m256i*)QuantAPtr);
                const __m256i av_10_epi8 = _mm256_loadu_si256((const __m256i*)(QuantAPtr + lda));

                const float scale_a00 = *QuantAScalePtr;
                const float scale_a10 = *(QuantAScalePtr + BlockCountK);

                const float scale_00 = scale_a00 * (QuantBScalePtr)[0];
                const float scale_10 = scale_a10 * (QuantBScalePtr)[0];
                accumulate_q8_blklen32_r2c1blk1_avx512<vnni>(av_00_epi8, av_10_epi8, QuantBDataPtr, scale_00, scale_10, acc20, acc21);

                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes;
                QuantBScalePtr++;
            }

            *SumPtr = hsum_float_8(acc20);
            *(SumPtr + ldc) = hsum_float_8(acc21);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
                *(SumPtr + ldc) += *BiasPtr;
            }

            // move to next column
            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += StrideQuantBScale;

            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

template <bool vnni>
MLAS_FORCEINLINE void
Q4Int8GemmR1xC4BlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    [[maybe_unused]] constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);

    // process 2 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;
    //const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    //const size_t StrideQuantBScale = BlockCountK;

    assert(CountM < NRows2);
    assert(CountN % NCols4 == 0);

    for (size_t m = 0; m < CountM; m++) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        auto* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n += NCols4) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;

            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc[NCols4] = {
              _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
            };
            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av_00_epi8 = _mm512_loadu_si512((const __m512i*)QuantAPtr);
                const __m512i av_01_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + 64));

                if constexpr (vnni) {
                    accumulate_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc[0]);
                    accumulate_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr + PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + PerAccuBlk4, acc[1]);
                    accumulate_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + 2 * PerAccuBlk4, acc[2]);
                    accumulate_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + 3 * PerAccuBlk4, acc[3]);
                } else {
                    accumulate_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc[0]);
                    accumulate_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr + PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + PerAccuBlk4, acc[1]);
                    accumulate_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + 2 * PerAccuBlk4, acc[2]);
                    accumulate_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + 3 * PerAccuBlk4, acc[3]);
                }

                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk4 * NCols4;
                QuantBScalePtr += PerAccuBlk4 * NCols4;
            }

            __m256 acc2[NCols4] = {
                h_add_512(acc[0]), h_add_512(acc[1]), h_add_512(acc[2]), h_add_512(acc[3])
            };

            while (k_blks_remaining-- > 0) {
                // load A
                const std::byte* QuantABlk0 = QuantAPtr;
                const __m256i av_00_epi8 = _mm256_loadu_si256((const __m256i*)QuantABlk0);

                const float& scale_a00 = *QuantAScalePtr;
                {
                    const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                    accumulate_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr, scale_00, acc2[0]);
                }
                {
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 1)[0];
                    accumulate_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr + BlkDataSizeInBytes16, scale_00, acc2[1]);
                }
                {
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 2)[0];
                    accumulate_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr + 2 * BlkDataSizeInBytes16, scale_00, acc2[2]);
                }
                {
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 3)[0];
                    accumulate_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr + 3 * BlkDataSizeInBytes16, scale_00, acc2[3]);
                }

                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes16 * NCols4;
                QuantBScalePtr += NCols4;

            }

            __m128 acc_r0 = FoldAccumulators(acc2[0], acc2[1], acc2[2], acc2[3]);
            if (BiasPtr != nullptr) {
                acc_r0 = _mm_add_ps(acc_r0, _mm_loadu_ps(BiasPtr));
            }

            _mm_storeu_ps(SumPtr, acc_r0);

            // move to next NCols columns
            QuantBDataColPtr += NCols4 * BlockCountK * BlkDataSizeInBytes16;
            QuantBScaleColPtr += NCols4 * BlockCountK;
            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

template <bool vnni>
MLAS_FORCEINLINE void
Q8Int8GemmR1xC4BlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth = 8;
    constexpr size_t NCols4 = 4;
    [[maybe_unused]] constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen32);
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;

    assert(CountM < NRows2);
    assert(CountN % NCols4 == 0);

    for (size_t m = 0; m < CountM; m++) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        auto* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n += NCols4) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;

            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc[NCols4] = {
              _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()
            };
            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av_00_epi8 = _mm512_loadu_si512((const __m512i*)QuantAPtr);
                const __m512i av_01_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + 64));

                if constexpr (vnni) {
                    accumulate_q8_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc[0]);
                    accumulate_q8_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr + PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + PerAccuBlk4, acc[1]);
                    accumulate_q8_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + 2 * PerAccuBlk4, acc[2]);
                    accumulate_q8_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + 3 * PerAccuBlk4, acc[3]);
                } else {
                    accumulate_q8_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc[0]);
                    accumulate_q8_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr + PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + PerAccuBlk4, acc[1]);
                    accumulate_q8_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + 2 * PerAccuBlk4, acc[2]);
                    accumulate_q8_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * PerAccuBlk4 * BlkDataSizeInBytes16, QuantAScalePtr, QuantBScalePtr + 3 * PerAccuBlk4, acc[3]);
                }

                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk4 * NCols4;
                QuantBScalePtr += PerAccuBlk4 * NCols4;
            }

            __m256 acc2[NCols4] = {
                h_add_512(acc[0]), h_add_512(acc[1]), h_add_512(acc[2]), h_add_512(acc[3])
            };

            for (; k_blks_remaining > 0; --k_blks_remaining) {
                const __m256i av_00_epi8 = _mm256_loadu_si256((const __m256i*)QuantAPtr);
                const float scale_a00 = *QuantAScalePtr;

                const float scale_00 = scale_a00 * (QuantBScalePtr)[0];
                accumulate_q8_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr, scale_00, acc2[0]);

                const float scale_01 = scale_a00 * (QuantBScalePtr + 1)[0];
                accumulate_q8_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr + BlkDataSizeInBytes16, scale_01, acc2[1]);

                const float scale_02 = scale_a00 * (QuantBScalePtr + 2)[0];
                accumulate_q8_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr + 2 * BlkDataSizeInBytes16, scale_02, acc2[2]);

                const float scale_03 = scale_a00 * (QuantBScalePtr + 3)[0];
                accumulate_q8_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr + 3 * BlkDataSizeInBytes16, scale_03, acc2[3]);

                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes16 * NCols4;
                QuantBScalePtr += NCols4;
            }

            __m128 acc_r0 = FoldAccumulators(acc2[0], acc2[1], acc2[2], acc2[3]);
            if (BiasPtr != nullptr) {
                acc_r0 = _mm_add_ps(acc_r0, _mm_loadu_ps(BiasPtr));
            }

            _mm_storeu_ps(SumPtr, acc_r0);

            // move to next NCols columns
            QuantBDataColPtr += NCols4 * BlockCountK * BlkDataSizeInBytes16;
            QuantBScaleColPtr += NCols4 * BlockCountK;
            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

template <bool vnni>
MLAS_FORCEINLINE void
Q4Int8GemmR1xC1BlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    [[maybe_unused]] constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);

    // process 2 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBScale = BlockCountK;

    [[maybe_unused]] size_t QuantBZeroPointIdx = 0;  // track half byte increments with this index instead of a pointer
    assert(CountM < NRows2);
    assert(CountN < NCols4);

    for (size_t m = 0; m < CountM; m++) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        auto* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n++) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;
            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc0 = _mm512_setzero_ps();
            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av_00_epi8 = _mm512_loadu_si512((const __m512i*)QuantAPtr);
                const __m512i av_01_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + 64));

                if constexpr (vnni) {
                    accumulate_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0);
                }
                else {
                    accumulate_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0);
                }

                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            __m256 acc2 = h_add_512(acc0);
            while (k_blks_remaining-- > 0) {
                const __m256i av_00_epi8 = _mm256_loadu_si256((const __m256i*)QuantAPtr);

                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                accumulate_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr, scale_00, acc2);

                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes16;
                QuantBScalePtr++;
            }

            *SumPtr = hsum_float_8(acc2);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
            }

            // move to next column
            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += StrideQuantBScale;

            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

template <bool vnni>
MLAS_FORCEINLINE void
Q8Int8GemmR1xC1BlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth = 8;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    [[maybe_unused]] constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen32);
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = BlockCountK * BlkDataSizeInBytes;
    const size_t StrideQuantBScale = BlockCountK;

    assert(CountM < NRows2);
    assert(CountN < NCols4);

    for (size_t m = 0; m < CountM; m++) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        auto* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n++) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;
            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m512 acc0 = _mm512_setzero_ps();
            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m512i av_00_epi8 = _mm512_loadu_si512((const __m512i*)QuantAPtr);
                const __m512i av_01_epi8 = _mm512_loadu_si512((const __m512i*)(QuantAPtr + 64));

                if constexpr (vnni) {
                    accumulate_q8_blklen32_r1c1blk4_avx512vnni(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0);
                } else {
                    accumulate_q8_blklen32_r1c1blk4_avx512(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0);
                }

                QuantAPtr += BlkLen32 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            __m256 acc2 = h_add_512(acc0);
            for (; k_blks_remaining > 0; --k_blks_remaining) {
                const __m256i av_00_epi8 = _mm256_loadu_si256((const __m256i*)QuantAPtr);

                const float scale_a00 = *QuantAScalePtr;
                const float scale_00 = scale_a00 * (QuantBScalePtr)[0];
                accumulate_q8_blklen32_r1c1blk1_avx512<vnni>(av_00_epi8, QuantBDataPtr, scale_00, acc2);

                QuantAPtr += BlkLen32;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes;
                QuantBScalePtr++;
            }

            *SumPtr = hsum_float_8(acc2);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
            }

            // move to next column
            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += StrideQuantBScale;

            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

template<bool vnni>
MLAS_FORCEINLINE
size_t
MlasQ4Int8GemmKernelBlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;

    const size_t lda = BlockCountK * BlkLen32 * sizeof(int8_t);
    const size_t lda_scale = BlockCountK;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBScale = BlockCountK;

    [[maybe_unused]] size_t QuantBZeroPointIdx = 0;  // track half byte increments with this index instead of a pointer

    size_t remainingRows = CountM % NRows2;
    size_t multipleRows = CountM - remainingRows;
    size_t remainingCols = CountN % NCols4;
    size_t multipleCols = CountN - remainingCols;

    if (multipleRows > 0 && multipleCols > 0) {
        if constexpr (vnni) {
            const size_t rows4 = multipleRows & ~size_t(3);
            if (rows4 > 0) {
                Q4Int8GemmR4xC4BlkLen32Avx512Vnni(
                    QuantA,
                    QuantAScale,
                    QuantBData,
                    QuantBScale,
                    C,
                    rows4,
                    multipleCols,
                    BlockCountK,
                    Bias,
                    ldc
                );
            }
            if (multipleRows > rows4) {
                Q4Int8GemmR2xC4BlkLen32Avx512<vnni>(
                    QuantA + rows4 * lda,
                    QuantAScale + rows4 * lda_scale,
                    QuantBData,
                    QuantBScale,
                    C + rows4 * ldc,
                    multipleRows - rows4,
                    multipleCols,
                    BlockCountK,
                    Bias,
                    ldc
                );
            }
        } else {
            Q4Int8GemmR2xC4BlkLen32Avx512<vnni>(
                QuantA,
                QuantAScale,
                QuantBData,
                QuantBScale,
                C,
                multipleRows,
                multipleCols,
                BlockCountK,
                Bias,
                ldc
            );
        }
    }
    if (remainingCols > 0 && multipleRows > 0) {
        Q4Int8GemmR2C1BlkLen32Avx512<vnni>(
            QuantA,
            QuantAScale,
            QuantBData + multipleCols * StrideQuantBData,
            QuantBScale + multipleCols * StrideQuantBScale,
            C + multipleCols,
            multipleRows,
            remainingCols,
            BlockCountK,
            Bias ? Bias + multipleCols : nullptr,
            ldc);
    }

    if (remainingRows > 0 && multipleCols > 0) {
        Q4Int8GemmR1xC4BlkLen32Avx512<vnni>(
            QuantA + multipleRows * lda,
            QuantAScale + multipleRows * lda_scale,
            QuantBData,
            QuantBScale,
            C + multipleRows * ldc,
            remainingRows,
            multipleCols,
            BlockCountK,
            Bias,
            ldc);
    }

    if (remainingCols > 0 && remainingRows > 0) {
        Q4Int8GemmR1xC1BlkLen32Avx512<vnni>(
            QuantA + multipleRows * lda,
            QuantAScale + multipleRows * lda_scale,
            QuantBData + multipleCols * StrideQuantBData,
            QuantBScale + multipleCols * StrideQuantBScale,
            C + multipleRows * ldc + multipleCols,
            remainingRows,
            remainingCols,
            BlockCountK,
            Bias ? Bias + multipleCols : nullptr,
            ldc);
    }

    return CountM;
}

template<bool vnni>
MLAS_FORCEINLINE
size_t
MlasQ8Int8GemmKernelBlkLen32Avx512(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth = 8;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;

    const size_t lda = BlockCountK * BlkLen32 * sizeof(int8_t);
    const size_t lda_scale = BlockCountK;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen32);
    const size_t StrideQuantBScale = BlockCountK;

    size_t remainingRows = CountM % NRows2;
    size_t multipleRows = CountM - remainingRows;
    size_t remainingCols = CountN % NCols4;
    size_t multipleCols = CountN - remainingCols;

    if (multipleRows > 0 && multipleCols > 0) {
        if constexpr (vnni) {
            const size_t rows4 = multipleRows & ~size_t(3);
            if (rows4 > 0) {
                Q8Int8GemmR4xC4BlkLen32Avx512Vnni(
                    QuantA,
                    QuantAScale,
                    QuantBData,
                    QuantBScale,
                    C,
                    rows4,
                    multipleCols,
                    BlockCountK,
                    Bias,
                    ldc
                );
            }
            if (multipleRows > rows4) {
                Q8Int8GemmR2xC4BlkLen32Avx512<vnni>(
                    QuantA + rows4 * lda,
                    QuantAScale + rows4 * lda_scale,
                    QuantBData,
                    QuantBScale,
                    C + rows4 * ldc,
                    multipleRows - rows4,
                    multipleCols,
                    BlockCountK,
                    Bias,
                    ldc
                );
            }
        } else {
            Q8Int8GemmR2xC4BlkLen32Avx512<vnni>(
                QuantA,
                QuantAScale,
                QuantBData,
                QuantBScale,
                C,
                multipleRows,
                multipleCols,
                BlockCountK,
                Bias,
                ldc
            );
        }
    }
    if (remainingCols > 0 && multipleRows > 0) {
        Q8Int8GemmR2C1BlkLen32Avx512<vnni>(
            QuantA,
            QuantAScale,
            QuantBData + multipleCols * StrideQuantBData,
            QuantBScale + multipleCols * StrideQuantBScale,
            C + multipleCols,
            multipleRows,
            remainingCols,
            BlockCountK,
            Bias ? Bias + multipleCols : nullptr,
            ldc);
    }

    if (remainingRows > 0 && multipleCols > 0) {
        Q8Int8GemmR1xC4BlkLen32Avx512<vnni>(
            QuantA + multipleRows * lda,
            QuantAScale + multipleRows * lda_scale,
            QuantBData,
            QuantBScale,
            C + multipleRows * ldc,
            remainingRows,
            multipleCols,
            BlockCountK,
            Bias,
            ldc);
    }

    if (remainingCols > 0 && remainingRows > 0) {
        Q8Int8GemmR1xC1BlkLen32Avx512<vnni>(
            QuantA + multipleRows * lda,
            QuantAScale + multipleRows * lda_scale,
            QuantBData + multipleCols * StrideQuantBData,
            QuantBScale + multipleCols * StrideQuantBScale,
            C + multipleRows * ldc + multipleCols,
            remainingRows,
            remainingCols,
            BlockCountK,
            Bias ? Bias + multipleCols : nullptr,
            ldc);
    }

    return CountM;
}
