#pragma once
#include <algorithm>
#include <cassert>
#include <utility>

#include "qnbitgemm.h"
#include "sqnbitgemm_kernel_lasx_common.h"

MLAS_DECLSPEC_ALIGN(static const uint32_t MasksLasxBlkLen16[24], 32) = {
    0x00000000, 0x00000000, 0x00000002, 0x00000002, 0x00000001, 0x00000001, 0x00000003, 0x00000003,
    0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff,
    0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00
};

MLAS_FORCEINLINE __m256
load_and_broadcast_4_scale_2(const float* scale)
{
    // 3 2 1 0 3 2 1 0 (7)
    __m256 scale_2_4_ps = (__m256)lasx_xvldrepl_q(scale, 0);

    // 2 1 0 0 2 1 0 0 (1)
    __m256 scale_2_4_ps_shifted = (__m256)__lasx_xvbsll_v((__m256i)scale_2_4_ps, 4);

    // 3 2 1 0 2 1 0 0: (3) cross lane
    __m256 scale_2_4_ps_permutted = (__m256)__lasx_xvpermi_q((__m256i)scale_2_4_ps_shifted, (__m256i)scale_2_4_ps, 0x12);

    // in accumulate_r1_4blk_dot and accumulate_r2_4blk_dot
    // lasx_xvhadd_h inter leaved dot sum, resulting:
    // a31b31|a30b30|a11b11|a10b10|a21b21|a20b20|a01b01|a00b00
    // therefore we need weight to be:
    // 3 3 1 1 2 2 0 0 (1)
    return (__m256)__lasx_xvshuf4i_w((__m256i)scale_2_4_ps_permutted, 0b11110101);
}

MLAS_FORCEINLINE
__m256i
load_16_epi8_as_epi16(const std::byte* ablob)
{
    const __m128i av_epi8 = __lsx_vld(ablob, 0);
    __m256i av_epi16 = __lasx_xvsllwil_h_b(__lasx_xvpermi_d(__lasx_cast_128(av_epi8), 0xd8), 0);
    return av_epi16;
}

MLAS_FORCEINLINE void
accumulate_r1_4blk_dot(
  const __m256i& av0_32_epi8, const __m256i& av1_32_epi8,
  const __m256i& bv0_32_epi8, const __m256i& bv1_32_epi8,
  const float* scale_a, const float* scale_b,
  __m256& acc)
{
    const __m256i dot0_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_32_epi8, av0_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_32_epi8, av0_32_epi8));
    const __m256i dot1_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_32_epi8, av1_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_32_epi8, av1_32_epi8));
    const __m256i sum_16_inter_leaved_epi16 = lasx_xvhadd_h(dot0_16_epi16, dot1_16_epi16);

    const __m256i sum_8_inter_leaved_epi32 = __lasx_xvhaddw_w_h(sum_16_inter_leaved_epi16, sum_16_inter_leaved_epi16);
    const __m256 sum_8_inter_leaved_ps = __lasx_xvffint_s_w(sum_8_inter_leaved_epi32);

    // load 4 scales
    __m256 scale_a_4_ps = load_and_broadcast_4_scale_2(scale_a);
    __m256 scale_b_4_ps = load_and_broadcast_4_scale_2(scale_b);
    __m256 scale_8_ps = __lasx_xvfmul_s(scale_a_4_ps, scale_b_4_ps);
    acc = __lasx_xvfmadd_s(sum_8_inter_leaved_ps, scale_8_ps, acc);
}

MLAS_FORCEINLINE void
accumulate_r2_4blk_dot(
    const __m256i& av00_32_epi8, const __m256i& av01_32_epi8, const __m256i& av10_32_epi8, const __m256i& av11_32_epi8,
    const __m256i& bv0_32_epi8, const __m256i& bv1_32_epi8,
    const float* scale_a0, const float* scale_a1, const float* scale_b,
    __m256& acc0, __m256& acc1
)
{
    const __m256i dot0_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_32_epi8, av00_32_epi8));
    const __m256i dot1_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_32_epi8, av01_32_epi8));
    const __m256i sum_16_inter_leaved_epi16 = lasx_xvhadd_h(dot0_16_epi16, dot1_16_epi16);

    const __m256i sum_8_inter_leaved_epi32 = __lasx_xvhaddw_w_h(sum_16_inter_leaved_epi16, sum_16_inter_leaved_epi16);
    const __m256 sum_8_inter_leaved_ps = __lasx_xvffint_s_w(sum_8_inter_leaved_epi32);

    // load 4 scales
    __m256 scale_a0_4_ps = load_and_broadcast_4_scale_2(scale_a0);
    __m256 scale_b_4_ps = load_and_broadcast_4_scale_2(scale_b);
    __m256 scale_8_ps = __lasx_xvfmul_s(scale_a0_4_ps, scale_b_4_ps);
    acc0 = __lasx_xvfmadd_s(sum_8_inter_leaved_ps, scale_8_ps, acc0);

    const __m256i dot0_16_epi16_ = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_32_epi8, av10_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_32_epi8, av10_32_epi8));
    const __m256i dot1_16_epi16_ = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_32_epi8, av11_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_32_epi8, av11_32_epi8));
    const __m256i sum_16_inter_leaved_epi16_ = lasx_xvhadd_h(dot0_16_epi16_, dot1_16_epi16_);
    const __m256i sum_8_inter_leaved_epi32_ = __lasx_xvhaddw_w_h(sum_16_inter_leaved_epi16_, sum_16_inter_leaved_epi16_);
    const __m256 sum_inter_leaved_ps_ = __lasx_xvffint_s_w(sum_8_inter_leaved_epi32_);

    __m256 scale_a1_4_ps = load_and_broadcast_4_scale_2(scale_a1);
    scale_8_ps = __lasx_xvfmul_s(scale_a1_4_ps, scale_b_4_ps);
    acc1 = __lasx_xvfmadd_s(sum_inter_leaved_ps_, scale_8_ps, acc1);
}

static MLAS_FORCEINLINE __m256i
load_4b_packed_1blk_blklen16(const std::byte* QuantBDataPtr)
{
    // | 0 8 |...| 7 15 |
    const __m128i bv_packed_64 = __lsx_vinsgr2vr_d(__lsx_vldrepl_d(QuantBDataPtr, 0), 0, 1);
    const __m128i lower_8_epu8 = __lsx_vandi_b(bv_packed_64, 0xF);                                         // 0~7
    const __m128i upper_8_epu8 = __lsx_vbsll_v(__lsx_vandi_b(__lsx_vsrli_h(bv_packed_64, 4), 0x0F), 8);  // 8~15
    const __m256i bv_16_epu16 = __lasx_xvsllwil_h_b(
        __lasx_xvpermi_d(__lasx_cast_128(__lsx_vadd_b(upper_8_epu8, lower_8_epu8)), 0xd8),
        0
    ); // 0~15
    return bv_16_epu16;
}

static MLAS_FORCEINLINE void
load_4b_packed_4blk_blklen16(const std::byte* QuantBDataPtr, __m256i& bv0_32_epi8, __m256i& bv1_32_epi8)
{
    // | 0 8 |...| 7 15 | 16 24 |...| 23 31 ||| 32 40 |...| 39 47 | 48 56 |...| 55 63 |
    const __m256i bv_packed = __lasx_xvld(QuantBDataPtr, 0);
    // 0~7, 16~22, 32~39, 48~55
    __m256i bv0_32_epi8_ = __lasx_xvandi_b(bv_packed, 0x0F);
    // 8~15, 24~31, 40~47, 56~63: (1)
    __m256i bv1_32_epi8_ = __lasx_xvsrli_h(__lasx_xvsub_b(bv_packed, bv0_32_epi8_), 4);
    // 0~7, 32~39, 16~22, 48~55 <- cross lane (3)
    bv0_32_epi8_ = __lasx_xvpermi_d(bv0_32_epi8_, 0b11011000);
    // 40~47, 8~15, 56~63, 24~31 <- cross lane (3)
    bv1_32_epi8_ = __lasx_xvpermi_d(bv1_32_epi8_, 0b01110010);

    // 0~7, 8~15, 16~22, 24~31: (1)
    bv0_32_epi8 = __lasx_xvshuf4i_d(bv0_32_epi8_, bv1_32_epi8_, 0b00001100);

    // 40~47, 32~39, 56~63, 48~55: (1)
    bv1_32_epi8 = __lasx_xvshuf4i_d(bv0_32_epi8_, bv1_32_epi8_, 0b00000110);

    // 32~39, 40~47, 48~55, 56~63: (1)
    bv1_32_epi8 = __lasx_xvshuf4i_w(bv1_32_epi8, 0b01001110);
}

static MLAS_FORCEINLINE void
accumulate_blklen16_r2c1blk4_lasx(
    const __m256i& av00_32_epi8,
    const __m256i& av01_32_epi8,
    const __m256i& av10_32_epi8,
    const __m256i& av11_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_a1,
    const float* scale_b,
    __m256& acc0,
    __m256& acc1
)
{
    __m256i bv0_32_epi8, bv1_32_epi8;
    load_4b_packed_4blk_blklen16(QuantBDataPtr, bv0_32_epi8, bv1_32_epi8);
    accumulate_r2_4blk_dot(av00_32_epi8, av01_32_epi8, av10_32_epi8, av11_32_epi8, bv0_32_epi8, bv1_32_epi8,
      scale_a0, scale_a1, scale_b, acc0, acc1);
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen16_r1c1blk4_lasx(
    const __m256i& av00_32_epi8,
    const __m256i& av01_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_b,
    __m256& acc0
)
{
    // 00000000 00000000, 11111111 11111111
    const __m256i bv0_32_epi8 = __lasx_xvld(QuantBDataPtr, 0);
    // 22222222 22222222, 33333333 33333333
    const __m256i bv1_32_epi8 = __lasx_xvld(QuantBDataPtr + 32, 0);
    // 00 22, 11 33
    const __m256i scale_mask = __lasx_xvld(MasksLasxBlkLen16, 0);
    // 0123, 0123
    __m256 scale_b_4_ps = (__m256)lasx_xvldrepl_q(scale_b, 0);
    __m256 scale_a0_4_ps = (__m256)lasx_xvldrepl_q(scale_a0, 0);
    __m256 scale_a0b_4_ps = __lasx_xvfmul_s(scale_b_4_ps, scale_a0_4_ps);
    __m256 scale_a0b_4_shuffle_ps = (__m256)__lasx_xvshuf_w((__m256i)scale_mask, (__m256i)scale_a0b_4_ps, (__m256i)scale_a0b_4_ps);

    // 2 x i8 x i8 may be larger than i16
    const __m256i low_mask = __lasx_xvld(MasksLasxBlkLen16 + 8, 0);
    const __m256i high_mask = __lasx_xvld(MasksLasxBlkLen16 + 16, 0);

    // 00000000 00000000, 11111111 11111111
    const __m256i bv0_low_32_epi8 = __lasx_xvand_v(bv0_32_epi8, low_mask);
    const __m256i bv0_high_32_epi8 = __lasx_xvand_v(bv0_32_epi8, high_mask);
    const __m256i bv1_low_32_epi8 = __lasx_xvand_v(bv1_32_epi8, low_mask);
    const __m256i bv1_high_32_epi8 = __lasx_xvand_v(bv1_32_epi8, high_mask);
    // 0000 0000, 1111 1111
    const __m256i dot00_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_low_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_low_32_epi8, av00_32_epi8));
    const __m256i dot00_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_high_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_high_32_epi8, av00_32_epi8));
    const __m256i dot01_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_low_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_low_32_epi8, av01_32_epi8));
    const __m256i dot01_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_high_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_high_32_epi8, av01_32_epi8));
    // 00 00, 11 11
    const __m256i dot00_low_8_epi32 = __lasx_xvhaddw_w_h(dot00_low_16_epi16, dot00_low_16_epi16);
    const __m256i dot00_high_8_epi32 = __lasx_xvhaddw_w_h(dot00_high_16_epi16, dot00_high_16_epi16);
    const __m256i dot00_8_epi32 = __lasx_xvadd_w(dot00_low_8_epi32, dot00_high_8_epi32);
    // 22 22, 33 33
    const __m256i dot01_low_8_epi32 = __lasx_xvhaddw_w_h(dot01_low_16_epi16, dot01_low_16_epi16);
    const __m256i dot01_high_8_epi32 = __lasx_xvhaddw_w_h(dot01_high_16_epi16, dot01_high_16_epi16);
    const __m256i dot01_8_epi32 = __lasx_xvadd_w(dot01_low_8_epi32, dot01_high_8_epi32);
    // 00 22, 11 33
    const __m256i sum0_8_epi32 = lasx_xvhadd_w(dot00_8_epi32, dot01_8_epi32);
    __m256 sum0_8_ps = __lasx_xvffint_s_w(sum0_8_epi32);
    acc0 = __lasx_xvfmadd_s(sum0_8_ps, scale_a0b_4_shuffle_ps, acc0);

}

static MLAS_FORCEINLINE void
accumulate_q8_blklen16_r2c1blk4_lasx(
    const __m256i& av00_32_epi8,
    const __m256i& av01_32_epi8,
    const __m256i& av10_32_epi8,
    const __m256i& av11_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_a1,
    const float* scale_b,
    __m256& acc0,
    __m256& acc1
)
{
    // 00000000 00000000, 11111111 11111111
    const __m256i bv0_32_epi8 = __lasx_xvld(QuantBDataPtr, 0);
    // 22222222 22222222, 33333333 33333333
    const __m256i bv1_32_epi8 = __lasx_xvld(QuantBDataPtr + 32, 0);
    // 00 22, 11 33
    const __m256i scale_mask = __lasx_xvld(MasksLasxBlkLen16, 0);
    // 0123, 0123
    __m256 scale_b_4_ps = (__m256)lasx_xvldrepl_q(scale_b, 0);
    __m256 scale_a0_4_ps = (__m256)lasx_xvldrepl_q(scale_a0, 0);
    __m256 scale_a0b_4_ps = __lasx_xvfmul_s(scale_b_4_ps, scale_a0_4_ps);
    __m256 scale_a0b_4_shuffle_ps = (__m256)__lasx_xvshuf_w((__m256i)scale_mask, (__m256i)scale_a0b_4_ps, (__m256i)scale_a0b_4_ps);
    __m256 scale_a1_4_ps = (__m256)lasx_xvldrepl_q(scale_a1, 0);
    __m256 scale_a1b_4_ps = __lasx_xvfmul_s(scale_b_4_ps, scale_a1_4_ps);
    __m256 scale_a1b_4_shuffle_ps = (__m256)__lasx_xvshuf_w((__m256i)scale_mask, (__m256i)scale_a1b_4_ps, (__m256i)scale_a1b_4_ps);

    // 2 x i8 x i8 may be larger than i16
    const __m256i low_mask = __lasx_xvld(MasksLasxBlkLen16 + 8, 0);
    const __m256i high_mask = __lasx_xvld(MasksLasxBlkLen16 + 16, 0);

    // 00000000 00000000, 11111111 11111111
    const __m256i bv0_low_32_epi8 = __lasx_xvand_v(bv0_32_epi8, low_mask);
    const __m256i bv0_high_32_epi8 = __lasx_xvand_v(bv0_32_epi8, high_mask);
    const __m256i bv1_low_32_epi8 = __lasx_xvand_v(bv1_32_epi8, low_mask);
    const __m256i bv1_high_32_epi8 = __lasx_xvand_v(bv1_32_epi8, high_mask);

    // row 0
    // 0000 0000, 1111 1111
    const __m256i dot00_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_low_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_low_32_epi8, av00_32_epi8));
    const __m256i dot00_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_high_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_high_32_epi8, av00_32_epi8));
    const __m256i dot01_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_low_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_low_32_epi8, av01_32_epi8));
    const __m256i dot01_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_high_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_high_32_epi8, av01_32_epi8));
    // 00 00, 11 11
    const __m256i dot00_low_8_epi32 = __lasx_xvhaddw_w_h(dot00_low_16_epi16, dot00_low_16_epi16);
    const __m256i dot00_high_8_epi32 = __lasx_xvhaddw_w_h(dot00_high_16_epi16, dot00_high_16_epi16);
    const __m256i dot00_8_epi32 = __lasx_xvadd_w(dot00_low_8_epi32, dot00_high_8_epi32);
    // 22 22, 33 33
    const __m256i dot01_low_8_epi32 = __lasx_xvhaddw_w_h(dot01_low_16_epi16, dot01_low_16_epi16);
    const __m256i dot01_high_8_epi32 = __lasx_xvhaddw_w_h(dot01_high_16_epi16, dot01_high_16_epi16);
    const __m256i dot01_8_epi32 = __lasx_xvadd_w(dot01_low_8_epi32, dot01_high_8_epi32);
    // 00 22, 11 33
    const __m256i sum0_8_epi32 = lasx_xvhadd_w(dot00_8_epi32, dot01_8_epi32);
    __m256 sum0_8_ps = __lasx_xvffint_s_w(sum0_8_epi32);
    acc0 = __lasx_xvfmadd_s(sum0_8_ps, scale_a0b_4_shuffle_ps, acc0);

    // row 1
    const __m256i dot10_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_low_32_epi8, av10_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_low_32_epi8, av10_32_epi8));
    const __m256i dot10_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_high_32_epi8, av10_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_high_32_epi8, av10_32_epi8));
    const __m256i dot11_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_low_32_epi8, av11_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_low_32_epi8, av11_32_epi8));
    const __m256i dot11_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_high_32_epi8, av11_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_high_32_epi8, av11_32_epi8));

    const __m256i dot10_low_8_epi32 = __lasx_xvhaddw_w_h(dot10_low_16_epi16, dot10_low_16_epi16);
    const __m256i dot10_high_8_epi32 = __lasx_xvhaddw_w_h(dot10_high_16_epi16, dot10_high_16_epi16);
    const __m256i dot10_8_epi32 = __lasx_xvadd_w(dot10_low_8_epi32, dot10_high_8_epi32);

    const __m256i dot11_low_8_epi32 = __lasx_xvhaddw_w_h(dot11_low_16_epi16, dot11_low_16_epi16);
    const __m256i dot11_high_8_epi32 = __lasx_xvhaddw_w_h(dot11_high_16_epi16, dot11_high_16_epi16);
    const __m256i dot11_8_epi32 = __lasx_xvadd_w(dot11_low_8_epi32, dot11_high_8_epi32);

    const __m256i sum1_8_epi32 = lasx_xvhadd_w(dot10_8_epi32, dot11_8_epi32);
    __m256 sum1_8_ps = __lasx_xvffint_s_w(sum1_8_epi32);
    acc1 = __lasx_xvfmadd_s(sum1_8_ps, scale_a1b_4_shuffle_ps, acc1);
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen16_r1c1blk1_lasx(
    const __m128i& av00_16_epi8,
    const std::byte* QuantBDataPtr,
    float scale_a0b,
    __m256& acc0
)
{
    const __m128i bv0_16_epi8 = __lsx_vld(QuantBDataPtr, 0);
    __m256 scale_a0b_1_ps = lasx_set1_s(scale_a0b);

    const __m256i bv0_32_epi8 = __lasx_xvsllwil_hu_bu(__lasx_xvpermi_d(__lasx_cast_128(bv0_16_epi8), 0xd8), 0);
    const __m256i av00_32_epi8 = __lasx_xvsllwil_hu_bu(__lasx_xvpermi_d(__lasx_cast_128(av00_16_epi8), 0xd8), 0);
    const __m256i dot00_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_32_epi8, av00_32_epi8));
    const __m256i dot00_8_epi32 = __lasx_xvhaddw_w_h(dot00_16_epi16, dot00_16_epi16);
    __m256 sum0_8_ps = __lasx_xvffint_s_w(dot00_8_epi32);
    acc0 = __lasx_xvfmadd_s(sum0_8_ps, scale_a0b_1_ps, acc0);
}

static MLAS_FORCEINLINE void
accumulate_blklen16_r1c1blk4_lasx(
    const __m256i& av0_32_epi8,
    const __m256i& av1_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a,
    const float* scale_b,
    __m256& acc
)
{
    __m256i bv0_32_epi8, bv1_32_epi8;
    load_4b_packed_4blk_blklen16(QuantBDataPtr, bv0_32_epi8, bv1_32_epi8);
    accumulate_r1_4blk_dot(av0_32_epi8, av1_32_epi8, bv0_32_epi8, bv1_32_epi8, scale_a, scale_b, acc);
}

static MLAS_FORCEINLINE void
accumulate_blklen16_r2c1blk1_lasx(
    const __m256i& av0_32_epi8,
    const __m256i& av1_32_epi8,
    const std::byte* QuantBDataPtr,
    const float& combined_scale0,
    const float& combined_scale1,
    __m256& acc0,
    __m256& acc1
)
{
    const __m256i bv_16_epu16 = load_4b_packed_1blk_blklen16(QuantBDataPtr);

    __m256i prod_8_epi32 = __lasx_xvmaddwod_w_h(__lasx_xvmulwev_w_h(bv_16_epu16, av0_32_epi8), bv_16_epu16, av0_32_epi8);
    __m256 prod_8_ps = __lasx_xvffint_s_w(prod_8_epi32);
    acc0 = __lasx_xvfmadd_s(lasx_set1_s(combined_scale0), prod_8_ps, acc0);

    prod_8_epi32 = __lasx_xvmaddwod_w_h(__lasx_xvmulwev_w_h(bv_16_epu16, av1_32_epi8), bv_16_epu16, av1_32_epi8);
    prod_8_ps = __lasx_xvffint_s_w(prod_8_epi32);
    acc1 = __lasx_xvfmadd_s(lasx_set1_s(combined_scale1), prod_8_ps, acc1);
}

static MLAS_FORCEINLINE void
accumulate_blklen16_r1c1blk1_lasx(
    const __m256i& av_16_epi8,
    const std::byte* QuantBDataPtr,
    const float& combined_scale,
    __m256& acc
)
{
    // | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
    const __m256i bv_16_epu16 = load_4b_packed_1blk_blklen16(QuantBDataPtr);

    __m256i prod_8_epi32 = __lasx_xvmaddwod_w_h(__lasx_xvmulwev_w_h(bv_16_epu16, av_16_epi8), bv_16_epu16, av_16_epi8);
    __m256 prod_8_ps = __lasx_xvffint_s_w(prod_8_epi32);
    acc = __lasx_xvfmadd_s(lasx_set1_s(combined_scale), prod_8_ps, acc);
}

MLAS_FORCEINLINE void
Q4Int8GemmR2xC4BlkLen16Lasx(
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
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes8 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);

    // process 2 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen16;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);
    const size_t StrideQuantBScale = BlockCountK;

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

            __m256 acc[NCols4 * NRows2] = {
                (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0),
                (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0)
            };

            // process 4 blks of 64 4b weights a time
            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining > 3; k_blks_remaining -= PerAccuBlk4) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + 32, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);
                const __m256i av_11_epi8 = __lasx_xvld(QuantAPtr + lda + 32, 0);

                accumulate_blklen16_r2c1blk4_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr,
                  QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc[0], acc[NCols4]);
                accumulate_blklen16_r2c1blk4_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + StrideQuantBData,
                  QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + StrideQuantBScale, acc[1], acc[NCols4 + 1]);
                accumulate_blklen16_r2c1blk4_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 2 * StrideQuantBData,
                  QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 2 * StrideQuantBScale, acc[2], acc[NCols4 + 2]);
                accumulate_blklen16_r2c1blk4_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 3 * StrideQuantBData,
                  QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 3 * StrideQuantBScale, acc[3], acc[NCols4 + 3]);

                QuantAPtr += BlkLen16 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes8 * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            while (k_blks_remaining-- > 0) {
                const std::byte* QuantABlk0 = QuantAPtr;
                const __m256i av0_16_epi16 = load_16_epi8_as_epi16(QuantABlk0);
                const __m256i av1_16_epi16 = load_16_epi8_as_epi16(QuantABlk0 + lda);

                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_a10 = *(QuantAScalePtr + BlockCountK);

                {
                    const float scale_00 = scale_a00 * (QuantBScalePtr)[0];
                    const float scale_10 = scale_a10 * (QuantBScalePtr)[0];
                    accumulate_blklen16_r2c1blk1_lasx(av0_16_epi16, av1_16_epi16, QuantBDataPtr, scale_00, scale_10, acc[0], acc[NCols4]);
                }

                {
                    const float scale_00 = scale_a00 * (QuantBScalePtr + StrideQuantBScale)[0];
                    const float scale_10 = scale_a10 * (QuantBScalePtr + StrideQuantBScale)[0];
                    accumulate_blklen16_r2c1blk1_lasx(av0_16_epi16, av1_16_epi16, QuantBDataPtr + StrideQuantBData, scale_00, scale_10, acc[1], acc[NCols4 + 1]);
                }

                {
                    const float scale_00 = scale_a00 * (QuantBScalePtr + 2 * StrideQuantBScale)[0];
                    const float scale_10 = scale_a10 * (QuantBScalePtr + 2 * StrideQuantBScale)[0];
                    accumulate_blklen16_r2c1blk1_lasx(av0_16_epi16, av1_16_epi16, QuantBDataPtr + 2 * StrideQuantBData, scale_00, scale_10, acc[2], acc[NCols4 + 2]);
                }

                {
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 3 * StrideQuantBScale)[0];
                    const float& scale_10 = scale_a10 * (QuantBScalePtr + 3 * StrideQuantBScale)[0];
                    accumulate_blklen16_r2c1blk1_lasx(av0_16_epi16, av1_16_epi16, QuantBDataPtr + 3 * StrideQuantBData, scale_00, scale_10, acc[3], acc[NCols4 + 3]);
                }
                QuantAPtr += BlkLen16;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes8;
                QuantBScalePtr++;
            }

            __m128 acc_r0 = FoldAccumulators(acc[0], acc[1], acc[2], acc[3]);
            __m128 acc_r1 = FoldAccumulators(acc[NCols4 + 0], acc[NCols4 + 1], acc[NCols4 + 2], acc[NCols4 + 3]);
            if (BiasPtr != nullptr) {
                const __m128 bias_4_ps = (__m128)__lsx_vld(BiasPtr, 0);
                acc_r0 = __lsx_vfadd_s(acc_r0, bias_4_ps);
                acc_r1 = __lsx_vfadd_s(acc_r1, bias_4_ps);
            }
            __lsx_vst(acc_r0, SumPtr, 0);
            __lsx_vst(acc_r1, SumPtr + ldc, 0);

            // move to next NCols columns
            QuantBDataColPtr += NCols4 * StrideQuantBData;
            QuantBScaleColPtr += NCols4 * StrideQuantBScale;

            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

MLAS_FORCEINLINE void
Q8Int8GemmR2xC4BlkLen16Lasx(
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
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth = 8;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen16);
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen16;
    const size_t StrideQuantBDataCol = BlockCountK * BlkDataSizeInBytes;
    const size_t StrideQuantBData4 = BlkDataSizeInBytes * PerAccuBlk4;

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

            __m256 acc[NCols4 * NRows2] = {
                (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0),
                (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0)
            };

            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining > 3; k_blks_remaining -= PerAccuBlk4) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + 32, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);
                const __m256i av_11_epi8 = __lasx_xvld(QuantAPtr + lda + 32, 0);

                accumulate_q8_blklen16_r2c1blk4_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc[0], acc[NCols4]);
                accumulate_q8_blklen16_r2c1blk4_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + StrideQuantBData4, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + PerAccuBlk4, acc[1], acc[NCols4 + 1]);
                accumulate_q8_blklen16_r2c1blk4_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 2 * StrideQuantBData4, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 2 * PerAccuBlk4, acc[2], acc[NCols4 + 2]);
                accumulate_q8_blklen16_r2c1blk4_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 3 * StrideQuantBData4, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 3 * PerAccuBlk4, acc[3], acc[NCols4 + 3]);

                QuantAPtr += BlkLen16 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes * PerAccuBlk4 * NCols4;
                QuantBScalePtr += PerAccuBlk4 * NCols4;
            }

            for (; k_blks_remaining > 0; --k_blks_remaining) {
                const __m128i av_00_epi8 = __lsx_vld(QuantAPtr, 0);
                const __m128i av_10_epi8 = __lsx_vld(QuantAPtr + lda, 0);
                const float scale_a00 = *QuantAScalePtr;
                const float scale_a10 = *(QuantAScalePtr + BlockCountK);

                const float scale_b0 = *QuantBScalePtr;
                accumulate_q8_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr, scale_a00 * scale_b0, acc[0]);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_10_epi8, QuantBDataPtr, scale_a10 * scale_b0, acc[NCols4]);

                const float scale_b1 = *(QuantBScalePtr + 1);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + BlkDataSizeInBytes, scale_a00 * scale_b1, acc[1]);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_10_epi8, QuantBDataPtr + BlkDataSizeInBytes, scale_a10 * scale_b1, acc[NCols4 + 1]);

                const float scale_b2 = *(QuantBScalePtr + 2);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 2 * BlkDataSizeInBytes, scale_a00 * scale_b2, acc[2]);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_10_epi8, QuantBDataPtr + 2 * BlkDataSizeInBytes, scale_a10 * scale_b2, acc[NCols4 + 2]);

                const float scale_b3 = *(QuantBScalePtr + 3);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 3 * BlkDataSizeInBytes, scale_a00 * scale_b3, acc[3]);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_10_epi8, QuantBDataPtr + 3 * BlkDataSizeInBytes, scale_a10 * scale_b3, acc[NCols4 + 3]);

                QuantAPtr += BlkLen16;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes * NCols4;
                QuantBScalePtr+= NCols4;
            }

            __m128 acc_r0 = FoldAccumulators(acc[0], acc[1], acc[2], acc[3]);
            __m128 acc_r1 = FoldAccumulators(acc[NCols4 + 0], acc[NCols4 + 1], acc[NCols4 + 2], acc[NCols4 + 3]);
            if (BiasPtr != nullptr) {
                const __m128 bias_4_ps = (__m128)__lsx_vld(BiasPtr, 0);
                acc_r0 = __lsx_vfadd_s(acc_r0, bias_4_ps);
                acc_r1 = __lsx_vfadd_s(acc_r1, bias_4_ps);
            }
            __lsx_vst(acc_r0, SumPtr, 0);
            __lsx_vst(acc_r1, SumPtr + ldc, 0);

            // move to next NCols columns
            QuantBDataColPtr += NCols4 * StrideQuantBDataCol;
            QuantBScaleColPtr += NCols4 * BlockCountK;

            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

void MLAS_FORCEINLINE Q4Int8GemmR2xC1BlkLen16Lasx(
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
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth4 = 4;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes8 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);

    // process 4 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen16;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);
    const size_t StrideQuantBScale = BlockCountK;

    [[maybe_unused]] size_t QuantBZeroPointIdx = 0;  // track half byte increments with this index instead of a pointer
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

            __m256 acc0 = (__m256)__lasx_xvldi(0), acc1 = (__m256)__lasx_xvldi(0);

            // process 4 blks of 64 4b weights a time
            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const std::byte* QuantABlk00 = QuantAPtr;
                const std::byte* QuantABlk01 = QuantABlk00 + 32;
                const std::byte* QuantABlk10 = QuantAPtr + lda;
                const std::byte* QuantABlk11 = QuantABlk10 + 32;

                // load A:
                const __m256i av_00_epi8 = __lasx_xvld(QuantABlk00, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantABlk01, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantABlk10, 0);
                const __m256i av_11_epi8 = __lasx_xvld(QuantABlk11, 0);

                accumulate_blklen16_r2c1blk4_lasx(
                    av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr,
                    QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc0, acc1);

                // increment block pointers
                QuantAPtr += BlkLen16 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes8 * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            while (k_blks_remaining-- > 0) {
                // load A
                const std::byte* QuantABlk0 = QuantAPtr;
                const __m256i av0_16_epi16 = load_16_epi8_as_epi16(QuantABlk0);
                const __m256i av1_16_epi16 = load_16_epi8_as_epi16(QuantABlk0 + lda);

                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_a10 = *(QuantAScalePtr + BlockCountK);

                const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                const float& scale_10 = scale_a10 * (QuantBScalePtr)[0];
                accumulate_blklen16_r2c1blk1_lasx(av0_16_epi16, av1_16_epi16, QuantBDataPtr, scale_00, scale_10, acc0, acc1);

                QuantAPtr += BlkLen16;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes8;
                QuantBScalePtr++;
            }

            *SumPtr = hsum_float_8(acc0);
            *(SumPtr + ldc) = hsum_float_8(acc1);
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

void MLAS_FORCEINLINE
Q8Int8GemmR2xC1BlkLen16Lasx(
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
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth = 8;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen16);

    // process 4 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen16;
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

            __m256 acc0 = (__m256)__lasx_xvldi(0), acc1 = (__m256)__lasx_xvldi(0);

            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const std::byte* QuantABlk00 = QuantAPtr;
                const std::byte* QuantABlk01 = QuantABlk00 + 32;
                const std::byte* QuantABlk10 = QuantAPtr + lda;
                const std::byte* QuantABlk11 = QuantABlk10 + 32;

                // load A:
                const __m256i av_00_epi8 = __lasx_xvld(QuantABlk00, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantABlk01, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantABlk10, 0);
                const __m256i av_11_epi8 = __lasx_xvld(QuantABlk11, 0);

                accumulate_q8_blklen16_r2c1blk4_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc0, acc1);

                // increment block pointers
                QuantAPtr += BlkLen16 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            for (; k_blks_remaining > 0; --k_blks_remaining) {
                // load A
                const std::byte* QuantABlk0 = QuantAPtr;
                const __m128i av0_16_epi8 = __lsx_vld(QuantABlk0, 0);
                const __m128i av1_16_epi8 = __lsx_vld(QuantABlk0 + lda, 0);
                const float scale_a00 = *QuantAScalePtr;
                const float scale_a10 = *(QuantAScalePtr + BlockCountK);

                const float scale_b0 = *QuantBScalePtr;
                accumulate_q8_blklen16_r1c1blk1_lasx(av0_16_epi8, QuantBDataPtr, scale_a00 * scale_b0, acc0);
                accumulate_q8_blklen16_r1c1blk1_lasx(av1_16_epi8, QuantBDataPtr, scale_a10 * scale_b0, acc1);

                QuantAPtr += BlkLen16;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes;
                QuantBScalePtr++;
            }

            *SumPtr = hsum_float_8(acc0);
            *(SumPtr + ldc) = hsum_float_8(acc1);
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

MLAS_FORCEINLINE void
Q4Int8GemmR1xC4BlkLen16Lasx(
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
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    [[maybe_unused]] constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes8 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);

    // process 2 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen16;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);
    const size_t StrideQuantBScale = BlockCountK;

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

            __m256 acc[NCols4] = {(__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0)};

            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + 32, 0);

                accumulate_blklen16_r1c1blk4_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr,
                    QuantAScalePtr, QuantBScalePtr, acc[0]);
                accumulate_blklen16_r1c1blk4_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + StrideQuantBData,
                    QuantAScalePtr, QuantBScalePtr + StrideQuantBScale, acc[1]);
                accumulate_blklen16_r1c1blk4_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * StrideQuantBData,
                    QuantAScalePtr, QuantBScalePtr + 2 * StrideQuantBScale, acc[2]);
                accumulate_blklen16_r1c1blk4_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * StrideQuantBData,
                    QuantAScalePtr, QuantBScalePtr + 3 * StrideQuantBScale, acc[3]);
                // increment block pointers
                QuantAPtr += BlkLen16 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes8 * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            while (k_blks_remaining-- > 0) {
                const std::byte* QuantABlk0 = QuantAPtr;
                const __m256i av_00_epi8 = load_16_epi8_as_epi16(QuantABlk0);

                const float& scale_a00 = *QuantAScalePtr;
                {
                  // Col0
                    const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                  accumulate_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr, scale_00, acc[0]);
                }
                {
                    // Col1
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + StrideQuantBScale)[0];
                    accumulate_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + StrideQuantBData, scale_00, acc[1]);
                }
                {
                    // Col2
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 2 * StrideQuantBScale)[0];
                    accumulate_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 2 * StrideQuantBData, scale_00, acc[2]);
                }
                {
                    // Col3
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 3 * StrideQuantBScale)[0];
                    accumulate_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 3 * StrideQuantBData, scale_00, acc[3]);
                }
                QuantAPtr += BlkLen16;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes8;
                QuantBScalePtr++;
            }

            __m128 acc_r0 = FoldAccumulators(acc[0], acc[1], acc[2], acc[3]);
            if (BiasPtr != nullptr) {
                acc_r0 = __lsx_vfadd_s(acc_r0, (__m128)__lsx_vld(BiasPtr, 0));
            }

            __lsx_vst(acc_r0, SumPtr, 0);

            // move to next NCols columns
            QuantBDataColPtr += NCols4 * StrideQuantBData;
            QuantBScaleColPtr += NCols4 * StrideQuantBScale;
            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

MLAS_FORCEINLINE void
Q8Int8GemmR1xC4BlkLen16Lasx(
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
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth = 8;
    constexpr size_t NCols4 = 4;
    [[maybe_unused]] constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen16);

    // process 2 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen16;
    const size_t StrideQuantBDataCol = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen16);
    const size_t StrideQuantBData4 = BlkDataSizeInBytes * PerAccuBlk4;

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

            __m256 acc[NCols4] = {(__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0)};

            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + 32, 0);

                accumulate_q8_blklen16_r1c1blk4_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc[0]);
                accumulate_q8_blklen16_r1c1blk4_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + StrideQuantBData4, QuantAScalePtr, QuantBScalePtr + PerAccuBlk4, acc[1]);
                accumulate_q8_blklen16_r1c1blk4_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * StrideQuantBData4, QuantAScalePtr, QuantBScalePtr + 2 * PerAccuBlk4, acc[2]);
                accumulate_q8_blklen16_r1c1blk4_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * StrideQuantBData4, QuantAScalePtr, QuantBScalePtr + 3 * PerAccuBlk4, acc[3]);

                QuantAPtr += BlkLen16 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += StrideQuantBData4 * NCols4;
                QuantBScalePtr += PerAccuBlk4 * NCols4;
            }

            for (; k_blks_remaining > 0; --k_blks_remaining) {
                const __m128i av_00_epi8 = __lsx_vld(QuantAPtr, 0);
                const float scale_a00 = *QuantAScalePtr;

                const float scale_b0 = *QuantBScalePtr;
                accumulate_q8_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr, scale_a00 * scale_b0, acc[0]);

                const float scale_b1 = *(QuantBScalePtr + 1);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + BlkDataSizeInBytes, scale_a00 * scale_b1, acc[1]);

                const float scale_b2 = *(QuantBScalePtr + 2);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 2 * BlkDataSizeInBytes, scale_a00 * scale_b2, acc[2]);

                const float scale_b3 = *(QuantBScalePtr + 3);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 3 * BlkDataSizeInBytes, scale_a00 * scale_b3, acc[3]);

                QuantAPtr += BlkLen16;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes * NCols4;
                QuantBScalePtr += NCols4;
            }

            __m128 acc_r0 = FoldAccumulators(acc[0], acc[1], acc[2], acc[3]);
            if (BiasPtr != nullptr) {
                acc_r0 = __lsx_vfadd_s(acc_r0, (__m128)__lsx_vld(BiasPtr, 0));
            }

            __lsx_vst(acc_r0, SumPtr, 0);

            // move to next NCols columns
            QuantBDataColPtr += NCols4 * StrideQuantBDataCol;
            QuantBScaleColPtr += NCols4 * BlockCountK;
            BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
            SumPtr += NCols4;
        }
    }
}

MLAS_FORCEINLINE void
Q4Int8GemmR1xC1BlkLen16Lasx(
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
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth4 = 4;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    [[maybe_unused]] constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes8 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);

    // process 4 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen16;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);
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

            __m256 acc0 = (__m256)__lasx_xvldi(0);
            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + 32, 0);

                accumulate_blklen16_r1c1blk4_lasx(
                    av_00_epi8, av_01_epi8, QuantBDataPtr,
                    QuantAScalePtr, QuantBScalePtr, acc0);

                // increment block pointers
                QuantAPtr += BlkLen16 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes8 * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            while (k_blks_remaining-- > 0) {
                const __m256i av_16_epi16 = load_16_epi8_as_epi16(QuantAPtr);
                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                accumulate_blklen16_r1c1blk1_lasx(av_16_epi16, QuantBDataPtr, scale_00, acc0);

                QuantAPtr += BlkLen16;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes8;
                QuantBScalePtr++;
            }

             *SumPtr = hsum_float_8(acc0);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
            }

            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += StrideQuantBScale;
            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

MLAS_FORCEINLINE void
Q8Int8GemmR1xC1BlkLen16Lasx(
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
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth = 8;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    [[maybe_unused]] constexpr size_t NRows2 = 2;
    constexpr size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen16);

    // process 4 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk4 = 4;

    const size_t lda = BlockCountK * BlkLen16;
    const size_t StrideQuantBData = BlockCountK * BlkDataSizeInBytes;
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

            __m256 acc0 = (__m256)__lasx_xvldi(0);
            size_t k_blks_remaining = BlockCountK;
            for (; k_blks_remaining >= PerAccuBlk4; k_blks_remaining -= PerAccuBlk4) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + 32, 0);

                accumulate_q8_blklen16_r1c1blk4_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0);

                QuantAPtr += BlkLen16 * PerAccuBlk4;
                QuantAScalePtr += PerAccuBlk4;
                QuantBDataPtr += BlkDataSizeInBytes * PerAccuBlk4;
                QuantBScalePtr += PerAccuBlk4;
            }

            for (; k_blks_remaining > 0; --k_blks_remaining) {
                const __m128i av_16_epi8 = __lsx_vld(QuantAPtr, 0);
                const float scale_a00 = *QuantAScalePtr;

                const float scale_a0b = scale_a00 * (*QuantBScalePtr);
                accumulate_q8_blklen16_r1c1blk1_lasx(av_16_epi8, QuantBDataPtr, scale_a0b, acc0);

                QuantAPtr += BlkLen16;
                QuantAScalePtr++;
                QuantBDataPtr += BlkDataSizeInBytes;
                QuantBScalePtr++;
            }

             *SumPtr = hsum_float_8(acc0);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
            }

            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += StrideQuantBScale;
            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

MLAS_FORCEINLINE
    size_t
    MlasQ4Int8GemmKernelBlkLen16Lasx(
        const std::byte* QuantA,
        const float* QuantAScale,
        const std::byte* QuantBData,
        const float* QuantBScale,
        float* C,
        size_t CountM,
        size_t CountN,
        size_t /*CountK*/,
        size_t BlockCountK,
        const float* Bias,
        size_t ldc
    )
{
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;

    const size_t lda = BlockCountK * BlkLen16 * sizeof(int8_t);
    const size_t lda_scale = BlockCountK;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);
    const size_t StrideQuantBScale = BlockCountK;

    [[maybe_unused]] size_t QuantBZeroPointIdx = 0;  // track half byte increments with this index instead of a pointer

    size_t remainingRows = CountM % NRows2;
    size_t multipleRows = CountM - remainingRows;
    size_t remainingCols = CountN % NCols4;
    size_t multipleCols = CountN - remainingCols;

    if (multipleRows > 0 && multipleCols > 0) {
        Q4Int8GemmR2xC4BlkLen16Lasx(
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
    if (remainingCols > 0 && multipleRows > 0) {
        Q4Int8GemmR2xC1BlkLen16Lasx(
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
        Q4Int8GemmR1xC4BlkLen16Lasx(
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
        Q4Int8GemmR1xC1BlkLen16Lasx(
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

MLAS_FORCEINLINE
size_t
MlasQ8Int8GemmKernelBlkLen16Lasx(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t /*CountK*/,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth = 8;
    constexpr size_t NCols4 = 4;
    constexpr size_t NRows2 = 2;

    const size_t lda = BlockCountK * BlkLen16 * sizeof(int8_t);
    const size_t lda_scale = BlockCountK;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen16);
    const size_t StrideQuantBScale = BlockCountK;

    size_t remainingRows = CountM % NRows2;
    size_t multipleRows = CountM - remainingRows;
    size_t remainingCols = CountN % NCols4;
    size_t multipleCols = CountN - remainingCols;

    if (multipleRows > 0 && multipleCols > 0) {
        Q8Int8GemmR2xC4BlkLen16Lasx(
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

    if (remainingCols > 0 && multipleRows > 0) {
        Q8Int8GemmR2xC1BlkLen16Lasx(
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
        Q8Int8GemmR1xC4BlkLen16Lasx(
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
        Q8Int8GemmR1xC1BlkLen16Lasx(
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
