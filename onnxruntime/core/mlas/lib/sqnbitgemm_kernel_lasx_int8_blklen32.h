#pragma once
#include <algorithm>
#include <cassert>
#include <utility>

#include "qnbitgemm.h"
#include "sqnbitgemm_kernel_lasx_common.h"

MLAS_DECLSPEC_ALIGN(static const uint32_t MasksLasxBlkLen32[16], 32) = {
    0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff, 0x00ff00ff,
    0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00, 0xff00ff00
};

MLAS_FORCEINLINE void
accumulate_1blk_dot(const __m256i& av_32_epi8, const __m256i& bv_32_epi8,
  const float& combined_scale, __m256& acc)
{
    const __m256i dot_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv_32_epi8, av_32_epi8), __lasx_xvmulwev_h_bu_b(bv_32_epi8, av_32_epi8));
    const __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(dot_16_epi16, dot_16_epi16);
    const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);
    acc = __lasx_xvfmadd_s(sum_ps, lasx_set1_s(combined_scale), acc);
}

static MLAS_FORCEINLINE void
accumulate_blklen32_r2c1blk2_lasx(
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
    // | v0  v32 | v1  v33 | ... | v30 v62 | v31 v63 |
    const __m256i bv_packed = __lasx_xvld(QuantBDataPtr, 0);

    __m256i bv0_32_epi8 = __lasx_xvandi_b(bv_packed, 0x0F);  // 0~31
    // TODO: this (the second line below) is faster and does not keep low_mask in use.
    // const __m256i bv1_32_epi8 = __lasx_xvand_v(__lasx_xvsrli_h(bv_packed, 4), low_mask);
    __m256i bv1_32_epi8 = __lasx_xvsrli_h(__lasx_xvsub_b(bv_packed, bv0_32_epi8), 4);  // 32~63

    //{
        const __m256i dot0_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_32_epi8, av00_32_epi8));
        const __m256i dot1_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_32_epi8, av01_32_epi8));
        const __m256i sum_16_epi16 = lasx_xvhadd_h(dot0_16_epi16, dot1_16_epi16);

        const __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(sum_16_epi16, sum_16_epi16);
        const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);

        __m256 scale_a0_2_ps = (__m256)__lasx_xvldrepl_d(scale_a0, 0);
        __m256 scale_b_2_ps = (__m256)__lasx_xvldrepl_d(scale_b, 0);
        // 1 0 1 0 1 0 1 0 -> 1 1 0 0 1 1 0 0
        __m256 scale_8_ps = (__m256)__lasx_xvshuf4i_w((__m256i)__lasx_xvfmul_s(scale_a0_2_ps, scale_b_2_ps), LSX_SHUFFLE(1, 1, 0, 0));
        acc0 = __lasx_xvfmadd_s(sum_ps, scale_8_ps, acc0);
    //}
    //{
        const __m256i dot0_16_epi16_ = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_32_epi8, av10_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_32_epi8, av10_32_epi8));
        const __m256i dot1_16_epi16_ = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_32_epi8, av11_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_32_epi8, av11_32_epi8));
        const __m256i sum_16_epi16_ = lasx_xvhadd_h(dot0_16_epi16_, dot1_16_epi16_);
        const __m256i sum_8_epi32_ = __lasx_xvhaddw_w_h(sum_16_epi16_, sum_16_epi16_);
        const __m256 sum_ps_ = __lasx_xvffint_s_w(sum_8_epi32_);

        __m256 scale_a1_2_ps = (__m256)__lasx_xvldrepl_d(scale_a1, 0);
        __m256 scale_8_ps_ = (__m256)__lasx_xvshuf4i_w((__m256i)__lasx_xvfmul_s(scale_a1_2_ps, scale_b_2_ps), LSX_SHUFFLE(1, 1, 0, 0));
        acc1 = __lasx_xvfmadd_s(sum_ps_, scale_8_ps_, acc1);
    //}
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r1c1blk2_lasx(
    const __m256i& av00_32_epi8,
    const __m256i& av01_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_b,
    __m256& acc0
)
{
    const __m256i bv0_32_epi8 = __lasx_xvld(QuantBDataPtr, 0);
    const __m256i bv1_32_epi8 = __lasx_xvld(QuantBDataPtr + 32, 0);
    __m256 scale_b_2_ps = (__m256)__lasx_xvldrepl_d(scale_b, 0); // 01 01 01 01
    __m256 scale_a0_2_ps = (__m256)__lasx_xvldrepl_d(scale_a0, 0);
    __m256 scale_a0b_2_ps = __lasx_xvfmul_s(scale_b_2_ps, scale_a0_2_ps);
    __m256 scale0_8_ps = (__m256)__lasx_xvshuf4i_w((__m256i)scale_a0b_2_ps, LSX_SHUFFLE(1, 1, 0, 0)); // 00 11 00 11

    // 2 x i8 x i8 may be larger than i16
    const __m256i low_mask = __lasx_xvld(MasksLasxBlkLen32, 0);
    const __m256i high_mask = __lasx_xvld(MasksLasxBlkLen32 + 8, 0);

    const __m256i bv0_low_32_epi8 = __lasx_xvand_v(bv0_32_epi8, low_mask);
    const __m256i bv0_high_32_epi8 = __lasx_xvand_v(bv0_32_epi8, high_mask);
    const __m256i bv1_low_32_epi8 = __lasx_xvand_v(bv1_32_epi8, low_mask);
    const __m256i bv1_high_32_epi8 = __lasx_xvand_v(bv1_32_epi8, high_mask);

    const __m256i dot00_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_low_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_low_32_epi8, av00_32_epi8));
    const __m256i dot00_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_high_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_high_32_epi8, av00_32_epi8));
    const __m256i dot01_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_low_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_low_32_epi8, av01_32_epi8));
    const __m256i dot01_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_high_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_high_32_epi8, av01_32_epi8));

    const __m256i dot00_low_8_epi32 = __lasx_xvhaddw_w_h(dot00_low_16_epi16, dot00_low_16_epi16);
    const __m256i dot00_high_8_epi32 = __lasx_xvhaddw_w_h(dot00_high_16_epi16, dot00_high_16_epi16);
    const __m256i dot00_8_epi32 = __lasx_xvadd_w(dot00_low_8_epi32, dot00_high_8_epi32);

    const __m256i dot01_low_8_epi32 = __lasx_xvhaddw_w_h(dot01_low_16_epi16, dot01_low_16_epi16);
    const __m256i dot01_high_8_epi32 = __lasx_xvhaddw_w_h(dot01_high_16_epi16, dot01_high_16_epi16);
    const __m256i dot01_8_epi32 = __lasx_xvadd_w(dot01_low_8_epi32, dot01_high_8_epi32);

    const __m256i sum0_8_epi32 = lasx_xvhadd_w(dot00_8_epi32, dot01_8_epi32); // 00 11, 00 11
    __m256 sum0_8_ps = __lasx_xvffint_s_w(sum0_8_epi32);
    acc0 = __lasx_xvfmadd_s(sum0_8_ps, scale0_8_ps, acc0);
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r2c1blk2_lasx(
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
    const __m256i bv0_32_epi8 = __lasx_xvld(QuantBDataPtr, 0);
    const __m256i bv1_32_epi8 = __lasx_xvld(QuantBDataPtr + 32, 0);
    __m256 scale_b_2_ps = (__m256)__lasx_xvldrepl_d(scale_b, 0); // 01 01 01 01
    __m256 scale_a0_2_ps = (__m256)__lasx_xvldrepl_d(scale_a0, 0);
    __m256 scale_a0b_2_ps = __lasx_xvfmul_s(scale_b_2_ps, scale_a0_2_ps);
    __m256 scale0_8_ps = (__m256)__lasx_xvshuf4i_w((__m256i)scale_a0b_2_ps, LSX_SHUFFLE(1, 1, 0, 0)); // 00 11 00 11
    __m256 scale_a1_2_ps = (__m256)__lasx_xvldrepl_d(scale_a1, 0);
    __m256 scale_a1b_2_ps = __lasx_xvfmul_s(scale_b_2_ps, scale_a1_2_ps);
    __m256 scale1_8_ps = (__m256)__lasx_xvshuf4i_w((__m256i)scale_a1b_2_ps, LSX_SHUFFLE(1, 1, 0, 0)); // 00 11 00 11

    // 2 x i8 x i8 may be larger than i16
    const __m256i low_mask = __lasx_xvld(MasksLasxBlkLen32, 0);
    const __m256i high_mask = __lasx_xvld(MasksLasxBlkLen32 + 8, 0);

    const __m256i bv0_low_32_epi8 = __lasx_xvand_v(bv0_32_epi8, low_mask);
    const __m256i bv0_high_32_epi8 = __lasx_xvand_v(bv0_32_epi8, high_mask);
    const __m256i bv1_low_32_epi8 = __lasx_xvand_v(bv1_32_epi8, low_mask);
    const __m256i bv1_high_32_epi8 = __lasx_xvand_v(bv1_32_epi8, high_mask);

    // row 0
    const __m256i dot00_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_low_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_low_32_epi8, av00_32_epi8));
    const __m256i dot00_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_high_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_high_32_epi8, av00_32_epi8));
    const __m256i dot01_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_low_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_low_32_epi8, av01_32_epi8));
    const __m256i dot01_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_high_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_high_32_epi8, av01_32_epi8));

    const __m256i dot00_low_8_epi32 = __lasx_xvhaddw_w_h(dot00_low_16_epi16, dot00_low_16_epi16);
    const __m256i dot00_high_8_epi32 = __lasx_xvhaddw_w_h(dot00_high_16_epi16, dot00_high_16_epi16);
    const __m256i dot00_8_epi32 = __lasx_xvadd_w(dot00_low_8_epi32, dot00_high_8_epi32);

    const __m256i dot01_low_8_epi32 = __lasx_xvhaddw_w_h(dot01_low_16_epi16, dot01_low_16_epi16);
    const __m256i dot01_high_8_epi32 = __lasx_xvhaddw_w_h(dot01_high_16_epi16, dot01_high_16_epi16);
    const __m256i dot01_8_epi32 = __lasx_xvadd_w(dot01_low_8_epi32, dot01_high_8_epi32);

    const __m256i sum0_8_epi32 = lasx_xvhadd_w(dot00_8_epi32, dot01_8_epi32); // 00 11, 00 11
    __m256 sum0_8_ps = __lasx_xvffint_s_w(sum0_8_epi32);
    acc0 = __lasx_xvfmadd_s(sum0_8_ps, scale0_8_ps, acc0);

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

    const __m256i sum1_8_epi32 = lasx_xvhadd_w(dot10_8_epi32, dot11_8_epi32); // 00 11, 00 11
    __m256 sum1_8_ps = __lasx_xvffint_s_w(sum1_8_epi32);
    acc1 = __lasx_xvfmadd_s(sum1_8_ps, scale1_8_ps, acc1);
}

static MLAS_FORCEINLINE void
accumulate_blklen32_r1c1blk2_lasx(
    const __m256i& av00_32_epi8,
    const __m256i& av01_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a0,
    const float* scale_b,
    __m256& acc0
)
{
    // | v0  v32 | v1  v33 | ... | v30 v62 | v31 v63 |
    const __m256i bv_packed = __lasx_xvld(QuantBDataPtr, 0);
    __m256i bv0_32_epi8 = __lasx_xvandi_b(bv_packed, 0x0F);  // 0~31
    __m256i bv1_32_epi8 = __lasx_xvsrli_h(__lasx_xvsub_b(bv_packed, bv0_32_epi8), 4);  // 32~63

    const __m256i dot0_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_32_epi8, av00_32_epi8));
    const __m256i dot1_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv1_32_epi8, av01_32_epi8), __lasx_xvmulwev_h_bu_b(bv1_32_epi8, av01_32_epi8));
    const __m256i sum_16_epi16 = lasx_xvhadd_h(dot0_16_epi16, dot1_16_epi16);

    const __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(sum_16_epi16, sum_16_epi16);
    const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);

    __m256 scale_a0_2_ps = (__m256)__lasx_xvldrepl_d(scale_a0, 0);
    __m256 scale_b_2_ps = (__m256)__lasx_xvldrepl_d(scale_b, 0);
    // 1 0 1 0 1 0 1 0 -> 1 1 0 0 1 1 0 0
    __m256 scale_8_ps = (__m256)__lasx_xvshuf4i_w((__m256i)__lasx_xvfmul_s(scale_a0_2_ps, scale_b_2_ps), LSX_SHUFFLE(1, 1, 0, 0));
    acc0 = __lasx_xvfmadd_s(sum_ps, scale_8_ps, acc0);
}

static MLAS_FORCEINLINE void
accumulate_blklen32_r2c1blk1_lasx(
    const __m256i& av00_32_epi8,
    const __m256i& av10_32_epi8,
    const std::byte* QuantBDataPtr,
    const float& combined_scale00,
    const float& combined_scale10,
    __m256& acc0,
    __m256& acc1
)
{
    // | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
    const __m128i bv_packed0 = __lsx_vld(QuantBDataPtr, 0);
    __m256i bv_32_epi8 = __lasx_concat_128(bv_packed0, __lsx_vsrli_h(bv_packed0, 4));
    bv_32_epi8 = __lasx_xvandi_b(bv_32_epi8, 0x0F);

    accumulate_1blk_dot(av00_32_epi8, bv_32_epi8, combined_scale00, acc0);
    accumulate_1blk_dot(av10_32_epi8, bv_32_epi8, combined_scale10, acc1);
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r1c1blk1_lasx(
    const __m256i& av00_32_epi8,
    const std::byte* QuantBDataPtr,
    float combined_scale00,
    __m256& acc0
)
{
    const __m256i bv0_32_epi8 = __lasx_xvld(QuantBDataPtr, 0);

    // 2 x i8 x i8 may be larger than i16
    const __m256i low_mask = __lasx_xvld(MasksLasxBlkLen32, 0);
    const __m256i high_mask = __lasx_xvld(MasksLasxBlkLen32 + 8, 0);

    const __m256i bv0_low_32_epi8 = __lasx_xvand_v(bv0_32_epi8, low_mask);
    const __m256i bv0_high_32_epi8 = __lasx_xvand_v(bv0_32_epi8, high_mask);

    const __m256i dot00_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_low_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_low_32_epi8, av00_32_epi8));
    const __m256i dot00_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_high_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_high_32_epi8, av00_32_epi8));

    const __m256i dot00_low_8_epi32 = __lasx_xvhaddw_w_h(dot00_low_16_epi16, dot00_low_16_epi16);
    const __m256i dot00_high_8_epi32 = __lasx_xvhaddw_w_h(dot00_high_16_epi16, dot00_high_16_epi16);
    const __m256i dot00_8_epi32 = __lasx_xvadd_w(dot00_low_8_epi32, dot00_high_8_epi32);

    __m256 dot00_8_ps = __lasx_xvffint_s_w(dot00_8_epi32);
    acc0 = __lasx_xvfmadd_s(dot00_8_ps, lasx_set1_s(combined_scale00), acc0);
}

static MLAS_FORCEINLINE void
accumulate_q8_blklen32_r2c1blk1_lasx(
    const __m256i& av00_32_epi8,
    const __m256i& av10_32_epi8,
    const std::byte* QuantBDataPtr,
    float combined_scale00,
    float combined_scale10,
    __m256& acc0,
    __m256& acc1
)
{
    const __m256i bv0_32_epi8 = __lasx_xvld(QuantBDataPtr, 0);

    // 2 x i8 x i8 may be larger than i16
    const __m256i low_mask = __lasx_xvld(MasksLasxBlkLen32, 0);
    const __m256i high_mask = __lasx_xvld(MasksLasxBlkLen32 + 8, 0);

    const __m256i bv0_low_32_epi8 = __lasx_xvand_v(bv0_32_epi8, low_mask);
    const __m256i bv0_high_32_epi8 = __lasx_xvand_v(bv0_32_epi8, high_mask);

    // row 0
    const __m256i dot00_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_low_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_low_32_epi8, av00_32_epi8));
    const __m256i dot00_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_high_32_epi8, av00_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_high_32_epi8, av00_32_epi8));

    const __m256i dot00_low_8_epi32 = __lasx_xvhaddw_w_h(dot00_low_16_epi16, dot00_low_16_epi16);
    const __m256i dot00_high_8_epi32 = __lasx_xvhaddw_w_h(dot00_high_16_epi16, dot00_high_16_epi16);
    const __m256i dot00_8_epi32 = __lasx_xvadd_w(dot00_low_8_epi32, dot00_high_8_epi32);

    __m256 dot00_8_ps = __lasx_xvffint_s_w(dot00_8_epi32);
    acc0 = __lasx_xvfmadd_s(dot00_8_ps, lasx_set1_s(combined_scale00), acc0);

    // row 1
    const __m256i dot10_low_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_low_32_epi8, av10_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_low_32_epi8, av10_32_epi8));
    const __m256i dot10_high_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(bv0_high_32_epi8, av10_32_epi8), __lasx_xvmulwev_h_bu_b(bv0_high_32_epi8, av10_32_epi8));

    const __m256i dot10_low_8_epi32 = __lasx_xvhaddw_w_h(dot10_low_16_epi16, dot10_low_16_epi16);
    const __m256i dot10_high_8_epi32 = __lasx_xvhaddw_w_h(dot10_high_16_epi16, dot10_high_16_epi16);
    const __m256i dot10_8_epi32 = __lasx_xvadd_w(dot10_low_8_epi32, dot10_high_8_epi32);

    __m256 dot10_8_ps = __lasx_xvffint_s_w(dot10_8_epi32);
    acc1 = __lasx_xvfmadd_s(dot10_8_ps, lasx_set1_s(combined_scale10), acc1);
}


static MLAS_FORCEINLINE void
accumulate_blklen32_r1c1blk1_lasx(
    const __m256i& av00_32_epi8,
    const std::byte* QuantBDataPtr,
    const float& combined_scale00,
    __m256& acc0
)
{
    // | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
    const __m128i bv_packed0 = __lsx_vld(QuantBDataPtr, 0);
    __m256i bv_32_epi8 = __lasx_concat_128(bv_packed0, __lsx_vsrli_h(bv_packed0, 4));
    bv_32_epi8 = __lasx_xvandi_b(bv_32_epi8, 0x0F);

    accumulate_1blk_dot(av00_32_epi8, bv_32_epi8, combined_scale00, acc0);
}

MLAS_FORCEINLINE void
Q4Int8Gemm2x4x2BlkLen32Lasx(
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
    constexpr size_t PerAccuBlk2 = 2;

    const size_t lda = BlockCountK * BlkLen32;
    //const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    //const size_t StrideQuantBScale = BlockCountK;

    [[maybe_unused]] size_t QuantBZeroPointIdx = 0;  // track half byte increments with this index instead of a pointer
    assert(CountM % NRows2 == 0);
    assert(CountN % NCols4 == 0);
    const size_t StrideQuantBDataCol = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBData2 = 2 * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBData1 = 1 * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBScale2 = 2;
    const size_t StrideQuantBScale1 = 1;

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
            // process 2 blks of 64 4b weights a time
            for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
                // load A:
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);
                const __m256i av_11_epi8 = __lasx_xvld(QuantAPtr + lda + BlkLen32, 0);

                {
                    accumulate_blklen32_r2c1blk2_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc[0], acc[NCols4]);
                }
                {
                    accumulate_blklen32_r2c1blk2_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + StrideQuantBData2, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + StrideQuantBScale2, acc[1], acc[NCols4 + 1]);
                }

                {
                    accumulate_blklen32_r2c1blk2_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 2 * StrideQuantBData2, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 2 * StrideQuantBScale2, acc[2], acc[NCols4 + 2]);
                }

                {
                    accumulate_blklen32_r2c1blk2_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 3 * StrideQuantBData2, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 3 * StrideQuantBScale2, acc[3], acc[NCols4 + 3]);
                }

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk2;
                QuantAScalePtr += PerAccuBlk2;
                QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk2 * NCols4;
                QuantBScalePtr += PerAccuBlk2 * NCols4;
            }  // k_blks_remaining

            // TODO: use a loop in case PerAccuBlk2 is not 2.
            if (k_blks_remaining > 0) {
                // load A
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);

                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_a10 = *(QuantAScalePtr + BlockCountK);

                {
                    // Col0
                    const float scale_00 = scale_a00 * (QuantBScalePtr)[0];
                    const float scale_10 = scale_a10 * (QuantBScalePtr)[0];
                    accumulate_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr, scale_00, scale_10, acc[0], acc[NCols4]);
                }

                {
                    // Col1
                    const float scale_00 = scale_a00 * (QuantBScalePtr + StrideQuantBScale1)[0];
                    const float scale_10 = scale_a10 * (QuantBScalePtr + StrideQuantBScale1)[0];
                    accumulate_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr + StrideQuantBData1, scale_00, scale_10, acc[1], acc[NCols4 + 1]);
                }

                {
                    // Col2
                    const float scale_00 = scale_a00 * (QuantBScalePtr + 2 * StrideQuantBScale1)[0];
                    const float scale_10 = scale_a10 * (QuantBScalePtr + 2 * StrideQuantBScale1)[0];
                    accumulate_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr + 2 * StrideQuantBData1, scale_00, scale_10, acc[2], acc[NCols4 + 2]);
                }

                {
                    // Col3
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 3 * StrideQuantBScale1)[0];
                    const float& scale_10 = scale_a10 * (QuantBScalePtr + 3 * StrideQuantBScale1)[0];
                    accumulate_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr + 3 * StrideQuantBData1, scale_00, scale_10, acc[3], acc[NCols4 + 3]);
                }
            }  // k_blks_remaining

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

MLAS_FORCEINLINE void
Q8Int8GemmR2xC4BlkLen32Lasx(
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
    constexpr size_t PerAccuBlk2 = 2;

    assert(CountM % NRows2 == 0);
    assert(CountN % NCols4 == 0);

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBDataCol = BlockCountK * BlkDataSizeInBytes;
    const size_t StrideQuantBData2 = PerAccuBlk2 * BlkDataSizeInBytes;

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
            // process 2 blks of 64 4b weights a time
            for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
                // load A:
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);
                const __m256i av_11_epi8 = __lasx_xvld(QuantAPtr + lda + BlkLen32, 0);

                accumulate_q8_blklen32_r2c1blk2_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc[0], acc[NCols4]);
                accumulate_q8_blklen32_r2c1blk2_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + StrideQuantBData2, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + PerAccuBlk2, acc[1], acc[NCols4 + 1]);
                accumulate_q8_blklen32_r2c1blk2_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 2 * StrideQuantBData2, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 2 * PerAccuBlk2, acc[2], acc[NCols4 + 2]);
                accumulate_q8_blklen32_r2c1blk2_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr + 3 * StrideQuantBData2, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr + 3 * PerAccuBlk2, acc[3], acc[NCols4 + 3]);

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk2;
                QuantAScalePtr += PerAccuBlk2;
                QuantBDataPtr += StrideQuantBData2 * NCols4;
                QuantBScalePtr += PerAccuBlk2 * NCols4;
            }  // k_blks_remaining

            if (k_blks_remaining > 0) {
                // load A
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);

                float scale_a00 = *QuantAScalePtr;
                float scale_a10 = *(QuantAScalePtr + BlockCountK);

                float scale_00 = scale_a00 * (QuantBScalePtr)[0], scale_10 = scale_a10 * (QuantBScalePtr)[0];
                accumulate_q8_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr, scale_00, scale_10, acc[0], acc[NCols4]);

                float scale_01 = scale_a00 * (QuantBScalePtr + 1)[0], scale_11 = scale_a10 * (QuantBScalePtr + 1)[0];
                accumulate_q8_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr + BlkDataSizeInBytes, scale_01, scale_11, acc[1], acc[NCols4 + 1]);

                float scale_02 = scale_a00 * (QuantBScalePtr + 2)[0], scale_12 = scale_a10 * (QuantBScalePtr + 2)[0];
                accumulate_q8_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr + 2 * BlkDataSizeInBytes, scale_02, scale_12, acc[2], acc[NCols4 + 2]);

                float scale_03 = scale_a00 * (QuantBScalePtr + 3)[0], scale_13 = scale_a10 * (QuantBScalePtr + 3)[0];
                accumulate_q8_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr + 3 * BlkDataSizeInBytes, scale_03, scale_13, acc[3], acc[NCols4 + 3]);
            }  // k_blks_remaining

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

void MLAS_FORCEINLINE Q4Int8Gemm2xXBlkLen32Lasx(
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
    constexpr size_t PerAccuBlk2 = 2;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    //const size_t StrideQuantBScale = BlockCountK;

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

            size_t k_blks_remaining = BlockCountK;
            // process 2 blks of 64 4b weights a time
            for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);
                const __m256i av_11_epi8 = __lasx_xvld(QuantAPtr + lda + BlkLen32, 0);

                accumulate_blklen32_r2c1blk2_lasx(
                    av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr,
                    QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc0, acc1);

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk2;
                QuantAScalePtr += PerAccuBlk2;
                QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk2;
                QuantBScalePtr += PerAccuBlk2;
            }

            if (k_blks_remaining > 0) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);

                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_a10 = *(QuantAScalePtr + BlockCountK);

                const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                const float& scale_10 = scale_a10 * (QuantBScalePtr)[0];
                accumulate_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr, scale_00, scale_10, acc0, acc1);
            }

            *SumPtr = hsum_float_8(acc0);
            *(SumPtr + ldc) = hsum_float_8(acc1);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
                *(SumPtr + ldc) += *BiasPtr;
            }

            // move to next column
            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += BlockCountK;

            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

void MLAS_FORCEINLINE
Q8Int8GemmR2xC1BlkLen32Lasx(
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

    constexpr size_t PerAccuBlk2 = 2;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = BlockCountK * BlkDataSizeInBytes;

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
            // process 2 blks of 64 4b weights a time
            for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);
                const __m256i av_11_epi8 = __lasx_xvld(QuantAPtr + lda + BlkLen32, 0);

                accumulate_q8_blklen32_r2c1blk2_lasx(av_00_epi8, av_01_epi8, av_10_epi8, av_11_epi8, QuantBDataPtr, QuantAScalePtr, QuantAScalePtr + BlockCountK, QuantBScalePtr, acc0, acc1);

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk2;
                QuantAScalePtr += PerAccuBlk2;
                QuantBDataPtr += BlkDataSizeInBytes * PerAccuBlk2;
                QuantBScalePtr += PerAccuBlk2;
            }

            if (k_blks_remaining > 0) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_10_epi8 = __lasx_xvld(QuantAPtr + lda, 0);

                const float scale_a00 = *QuantAScalePtr;
                const float scale_a10 = *(QuantAScalePtr + BlockCountK);

                const float scale_00 = scale_a00 * (QuantBScalePtr)[0];
                const float scale_10 = scale_a10 * (QuantBScalePtr)[0];
                accumulate_q8_blklen32_r2c1blk1_lasx(av_00_epi8, av_10_epi8, QuantBDataPtr, scale_00, scale_10, acc0, acc1);
            }

            *SumPtr = hsum_float_8(acc0);
            *(SumPtr + ldc) = hsum_float_8(acc1);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
                *(SumPtr + ldc) += *BiasPtr;
            }

            // move to next column
            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += BlockCountK;

            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

MLAS_FORCEINLINE void
Q4Int8GemmXx4BlkLen32Lasx(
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
    constexpr size_t PerAccuBlk2 = 2;

    const size_t lda = BlockCountK * BlkLen32;
    //const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    //const size_t StrideQuantBScale = BlockCountK;

    assert(CountM < NRows2);
    assert(CountN % NCols4 == 0);
    const size_t StrideQuantBDataCol = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBData2 = 2 * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBData1 = 1 * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBScale2 = 2;
    const size_t StrideQuantBScale1 = 1;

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
            for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);

                {
                    accumulate_blklen32_r1c1blk2_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr,
                      QuantAScalePtr, QuantBScalePtr, acc[0]);
                }
                {
                    accumulate_blklen32_r1c1blk2_lasx(
                        av_00_epi8, av_01_epi8, QuantBDataPtr + StrideQuantBData2,
                        QuantAScalePtr, QuantBScalePtr + StrideQuantBScale2, acc[1]
                    );
                }
                {
                    accumulate_blklen32_r1c1blk2_lasx(
                        av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * StrideQuantBData2,
                        QuantAScalePtr, QuantBScalePtr + 2 * StrideQuantBScale2, acc[2]
                    );
                }
                {
                    accumulate_blklen32_r1c1blk2_lasx(
                        av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * StrideQuantBData2,
                        QuantAScalePtr, QuantBScalePtr + 3 * StrideQuantBScale2, acc[3]
                    );
                }
                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk2;
                QuantAScalePtr += PerAccuBlk2;
                QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk2 * NCols4;
                QuantBScalePtr += PerAccuBlk2 * NCols4;
            }

            // TODO: use a loop in case PerAccuBlk2 is not 2.
            if (k_blks_remaining > 0) {
                // load A
                const std::byte* QuantABlk0 = QuantAPtr;
                const __m256i av_00_epi8 = __lasx_xvld(QuantABlk0, 0);

                const float& scale_a00 = *QuantAScalePtr;
                {
                    // Col0
                    const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                    accumulate_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr, scale_00, acc[0]);
                }
                {
                    // Col1
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + StrideQuantBScale1)[0];
                    accumulate_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + StrideQuantBData1, scale_00, acc[1]);
                }
                {
                    // Col2
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 2 * StrideQuantBScale1)[0];
                    accumulate_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 2 * StrideQuantBData1, scale_00, acc[2]);
                }
                {
                    // Col3
                    const float& scale_00 = scale_a00 * (QuantBScalePtr + 3 * StrideQuantBScale1)[0];
                    accumulate_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 3 * StrideQuantBData1, scale_00, acc[3]);
                }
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
Q8Int8GemmR1xC4BlkLen32Lasx(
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
    constexpr size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen32);
    constexpr size_t PerAccuBlk2 = 2;

    assert(CountM < NRows2);
    assert(CountN % NCols4 == 0);

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBDataCol = BlockCountK * BlkDataSizeInBytes;
    const size_t StrideQuantBData2 = PerAccuBlk2 * BlkDataSizeInBytes;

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
            for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);

                accumulate_q8_blklen32_r1c1blk2_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc[0]);
                accumulate_q8_blklen32_r1c1blk2_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + StrideQuantBData2, QuantAScalePtr, QuantBScalePtr + PerAccuBlk2, acc[1]);
                accumulate_q8_blklen32_r1c1blk2_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * StrideQuantBData2, QuantAScalePtr, QuantBScalePtr + 2 * PerAccuBlk2, acc[2]);
                accumulate_q8_blklen32_r1c1blk2_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * StrideQuantBData2, QuantAScalePtr, QuantBScalePtr + 3 * PerAccuBlk2, acc[3]);

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk2;
                QuantAScalePtr += PerAccuBlk2;
                QuantBDataPtr += StrideQuantBData2 * NCols4;
                QuantBScalePtr += PerAccuBlk2 * NCols4;
            }

            if (k_blks_remaining > 0) {
                // load A
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const float scale_a00 = *QuantAScalePtr;

                const float scale_00 = scale_a00 * (QuantBScalePtr)[0];
                accumulate_q8_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr, scale_00, acc[0]);

                const float scale_01 = scale_a00 * (QuantBScalePtr + 1)[0];
                accumulate_q8_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + BlkDataSizeInBytes, scale_01, acc[1]);

                const float scale_02 = scale_a00 * (QuantBScalePtr + 2)[0];
                accumulate_q8_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 2 * BlkDataSizeInBytes, scale_02, acc[2]);

                const float scale_03 = scale_a00 * (QuantBScalePtr + 3)[0];
                accumulate_q8_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr + 3 * BlkDataSizeInBytes, scale_03, acc[3]);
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
Q4Int8GemmXxXBlkLen32Lasx(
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
    constexpr size_t PerAccuBlk2 = 2;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    //const size_t StrideQuantBScale = BlockCountK;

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
            for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);
                accumulate_blklen32_r1c1blk2_lasx(
                    av_00_epi8, av_01_epi8, QuantBDataPtr,
                    QuantAScalePtr, QuantBScalePtr, acc0
                );

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk2;
                QuantAScalePtr += PerAccuBlk2;
                QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk2;
                QuantBScalePtr += PerAccuBlk2;
            }

            // TODO: use a loop in case PerAccuBlk2 is not 2.
            if (k_blks_remaining > 0) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                accumulate_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr, scale_00, acc0);
            }

            *SumPtr = hsum_float_8(acc0);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
            }

            // move to next column
            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += BlockCountK;
            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

MLAS_FORCEINLINE void
Q8Int8GemmR1xC1BlkLen32Lasx(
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
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen32);
    constexpr size_t PerAccuBlk2 = 2;

    const size_t lda = BlockCountK * BlkLen32;
    const size_t StrideQuantBData = BlockCountK * BlkDataSizeInBytes16;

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
            for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);
                accumulate_q8_blklen32_r1c1blk2_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0);

                // increment block pointers
                QuantAPtr += BlkLen32 * PerAccuBlk2;
                QuantAScalePtr += PerAccuBlk2;
                QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk2;
                QuantBScalePtr += PerAccuBlk2;
            }

            if (k_blks_remaining > 0) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const float& scale_a00 = *QuantAScalePtr;
                const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                accumulate_q8_blklen32_r1c1blk1_lasx(av_00_epi8, QuantBDataPtr, scale_00, acc0);
            }

            *SumPtr = hsum_float_8(acc0);
            if (BiasPtr) {
                *SumPtr += *BiasPtr;
            }

            // move to next column
            QuantBDataColPtr += StrideQuantBData;
            QuantBScaleColPtr += BlockCountK;
            BiasPtr += BiasPtr != nullptr ? 1 : 0;
            SumPtr += 1;
        }
    }
}

MLAS_FORCEINLINE
    size_t
    MlasQ4Int8GemmKernelBlkLen32Lasx(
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
        Q4Int8Gemm2x4x2BlkLen32Lasx(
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
        Q4Int8Gemm2xXBlkLen32Lasx(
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
        Q4Int8GemmXx4BlkLen32Lasx(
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
        Q4Int8GemmXxXBlkLen32Lasx(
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
MlasQ8Int8GemmKernelBlkLen32Lasx(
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
        Q8Int8GemmR2xC4BlkLen32Lasx(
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
        Q8Int8GemmR2xC1BlkLen32Lasx(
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
        Q8Int8GemmR1xC4BlkLen32Lasx(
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
        Q8Int8GemmR1xC1BlkLen32Lasx(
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
