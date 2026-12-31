#pragma once
#include <algorithm>
#include <cassert>
#include <utility>

#include "qnbitgemm.h"
#include "sqnbitgemm_kernel_lasx_common.h"

template <bool HasZeroPoint>
static MLAS_FORCEINLINE void
accumulate_blklen32_r1c1blk1_zp_lasx(
    const __m256i& av_32_epi8,
    const std::byte* QuantBDataPtr,
    const float& combined_scale,
    const std::byte* QuantBZeroPointPtr,
    __m256& acc,
    const __m256i& low_mask
)
{
    // | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
    const __m128i bv_packed0 = __lsx_vld(QuantBDataPtr, 0);
    __m256i bv_32_epi8 = __lasx_concat_128(bv_packed0, __lsx_vsrli_h(bv_packed0, 4));
    bv_32_epi8 = __lasx_xvand_v(low_mask, bv_32_epi8);

    bv_32_epi8 = __lasx_xvsub_b(bv_32_epi8, __lasx_xvreplgr2vr_b(get_zp<HasZeroPoint>(true, QuantBZeroPointPtr)));

    __m256i t0 = __lasx_xvsigncov_b(bv_32_epi8, bv_32_epi8);
    __m256i t1 = __lasx_xvsigncov_b(bv_32_epi8, av_32_epi8);
    const __m256i dot_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));
    const __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(dot_16_epi16, dot_16_epi16);
    const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);
    acc = __lasx_xvfmadd_s(sum_ps, lasx_set1_s(combined_scale), acc);
}

static MLAS_FORCEINLINE void
accumulate_blklen32_r1c1blk2_zp_lasx(
    const __m256i& av0_32_epi8,
    const __m256i& av1_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a,
    const float* scale_b,
    const std::byte* QuantBZeroPointPtr,
    __m256& acc0,
    const __m256i& low_mask
)
{
    const __m256i bv_packed = __lasx_xvld(QuantBDataPtr, 0);
    __m256i bv0_32_epi8 = __lasx_xvand_v(bv_packed, low_mask);                        // 0~31
    __m256i bv1_32_epi8 = __lasx_xvand_v(__lasx_xvsrli_h(bv_packed, 4), low_mask);  // 32~63

    {
        bv0_32_epi8 = __lasx_xvsub_b(bv0_32_epi8, __lasx_xvreplgr2vr_b(get_zp<true>(true, QuantBZeroPointPtr)));
        const __m256 scale = lasx_set1_s(*(scale_a) * *(scale_b));
        __m256i t0 = __lasx_xvsigncov_b(bv0_32_epi8, bv0_32_epi8);
        __m256i t1 = __lasx_xvsigncov_b(bv0_32_epi8, av0_32_epi8);
        __m256i dot_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));
        __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(dot_16_epi16, dot_16_epi16);
        const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);
        acc0 = __lasx_xvfmadd_s(sum_ps, scale, acc0);
    }

    {
        bv1_32_epi8 = __lasx_xvsub_b(bv1_32_epi8, __lasx_xvreplgr2vr_b(get_zp<true>(false, QuantBZeroPointPtr)));
        const __m256 scale = lasx_set1_s(*(scale_a + 1) * *(scale_b + 1));
        __m256i t0 = __lasx_xvsigncov_b(bv1_32_epi8, bv1_32_epi8);
        __m256i t1 = __lasx_xvsigncov_b(bv1_32_epi8, av1_32_epi8);
        __m256i dot_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));
        __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(dot_16_epi16, dot_16_epi16);
        const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);
        acc0 = __lasx_xvfmadd_s(sum_ps, scale, acc0);
    }
}

static MLAS_FORCEINLINE void
accumulate_blklen32_r1c1blk2_zp_is_8_lasx(
    const __m256i& av0_32_epi8,
    const __m256i& av1_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a,
    const float* scale_b,
    __m256& acc0,
    const __m256i& low_mask,
    const __m256i& bzp8
)
{
  // accumulate_blklen32_r1c1blk2_zp_is_8_lasx is much faster than
  // accumulate_blklen32_r1c1blk2_zp_is_8_no_bc_lasx:
  // BlkBitWidth:4/BlkLen:32/M:1/N:2560/K:2560/Threads:8/Symmetric:1/HasBias:0/ComputeType:4
  // 36591 vs 40270 ns (the main is 51836 ns). both are not as good as main with genai.
    // TODO: consolidate with accumulate_blklen32_r1c1blk2_lasx using a zp8 template option
    // | v0 v32 | v1 v33 | ... | v30 v62 | v31 v63 |

    const __m256i bv_packed = __lasx_xvld(QuantBDataPtr, 0);
    __m256i bv0_32_epi8 = __lasx_xvand_v(bv_packed, low_mask);                          // 0~31
    __m256i bv1_32_epi8 = __lasx_xvand_v(__lasx_xvsrli_h(bv_packed, 4), low_mask);    // 32~63

    bv0_32_epi8 = __lasx_xvsub_b(bv0_32_epi8, bzp8);
    bv1_32_epi8 = __lasx_xvsub_b(bv1_32_epi8, bzp8);

    __m256i t0 = __lasx_xvsigncov_b(bv0_32_epi8, bv0_32_epi8);
    __m256i t1 = __lasx_xvsigncov_b(bv0_32_epi8, av0_32_epi8);
    __m256i dot0_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));

    t0 = __lasx_xvsigncov_b(bv1_32_epi8, bv1_32_epi8);
    t1 = __lasx_xvsigncov_b(bv1_32_epi8, av1_32_epi8);
    __m256i dot1_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));
    const __m256i sum_16_epi16 = lasx_xvhadd_h(dot0_16_epi16, dot1_16_epi16);

    const __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(sum_16_epi16, sum_16_epi16);
    const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);

    __m256 scale_a0_2_ps = (__m256)__lasx_xvldrepl_d(scale_a, 0);
    __m256 scale_b_2_ps = (__m256)__lasx_xvldrepl_d(scale_b, 0);
    // 1 0 1 0 1 0 1 0 -> 1 1 0 0 1 1 0 0
    __m256 scale_8_ps = (__m256)__lasx_xvshuf4i_w((__m256i)
        __lasx_xvfmul_s(scale_a0_2_ps, scale_b_2_ps), LSX_SHUFFLE(1, 1, 0, 0)
    );

    acc0 = __lasx_xvfmadd_s(sum_ps, scale_8_ps, acc0);
}

static MLAS_FORCEINLINE void
accumulate_blklen32_r1c1blk2_zp_is_8_no_bc_lasx(
    const __m256i& av0_32_epi8,
    const __m256i& av1_32_epi8,
    const __m256& scale_a0_8_ps,
    const __m256& scale_a1_8_ps,
    const std::byte* QuantBDataPtr,
    const float* scale_b,
    __m256& acc0,
    const __m256i& low_mask,
    const __m256i& bzp8
)
{
    // TODO: consolidate with accumulate_blklen32_r1c1blk2_lasx using a zp8 template option
    // | v0 v32 | v1 v33 | ... | v30 v62 | v31 v63 |
    const __m256i bv_packed = __lasx_xvld(QuantBDataPtr, 0);
    __m256i bv0_32_epi8 = __lasx_xvand_v(bv_packed, low_mask);                          // 0~31
    __m256i bv1_32_epi8 = __lasx_xvsrli_h(__lasx_xvsub_b(bv_packed, bv0_32_epi8), 4);  // 32~63

    bv0_32_epi8 = __lasx_xvsub_b(bv0_32_epi8, bzp8);
    bv1_32_epi8 = __lasx_xvsub_b(bv1_32_epi8, bzp8);

    {
        __m256i t0 = __lasx_xvsigncov_b(bv0_32_epi8, bv0_32_epi8);
        __m256i t1 = __lasx_xvsigncov_b(bv0_32_epi8, av0_32_epi8);
        __m256i dot0_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));
        __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(dot0_16_epi16, dot0_16_epi16);
        const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);

        const __m256 scale = __lasx_xvfmul_s(lasx_set1_s(*scale_b), scale_a0_8_ps);
        acc0 = __lasx_xvfmadd_s(sum_ps, scale, acc0);
    }
    {
        __m256i t0 = __lasx_xvsigncov_b(bv1_32_epi8, bv1_32_epi8);
        __m256i t1 = __lasx_xvsigncov_b(bv1_32_epi8, av1_32_epi8);
        __m256i dot0_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));
        __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(dot0_16_epi16, dot0_16_epi16);
        const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);

        const __m256 scale = __lasx_xvfmul_s(lasx_set1_s(*(scale_b + 1)), scale_a1_8_ps);
        acc0 = __lasx_xvfmadd_s(sum_ps, scale, acc0);
    }
}

template <bool HasZeroPoint>
MLAS_FORCEINLINE void
Q4Int8GemmM1C4BlkLen32Lasx(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);

    // process 2 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk2 = 2;

    //const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    //const size_t StrideQuantBScale = BlockCountK;

    assert(CountN % NCols4 == 0);

    const std::byte* QuantBDataColPtr = QuantBData;
    const float* QuantBScaleColPtr = QuantBScale;
    const std::byte* QuantBZeroPointColPtr = QuantBZeroPoint;
    const float* BiasPtr = Bias;
    auto* SumPtr = C;

    const __m256i low_mask = __lasx_xvrepli_b(0x0F);
    const size_t StrideQuantBDataCol = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBData2 = 2 * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBData1 = 1 * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBScale2 = 2;
    const size_t StrideQuantBScale1 = 1;
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);


    for (size_t n = 0; n < CountN; n += NCols4) {
        const std::byte* QuantAPtr = QuantA;
        const float* QuantAScalePtr = QuantAScale;

        const std::byte* QuantBDataPtr = QuantBDataColPtr;
        const float* QuantBScalePtr = QuantBScaleColPtr;
        const std::byte* QuantBZeroPointPtr = QuantBZeroPointColPtr;

        __m256 acc[NCols4] = {(__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0)};
        size_t k_blks_remaining = BlockCountK;
        for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
            const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
            const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);
            //const __m256 scale_a0_8_ps = lasx_set1_s(Q8BlkScale(QuantAPtr));
            //const __m256 scale_a1_8_ps = lasx_set1_s(Q8BlkScale(QuantAPtr + Q8BlkSize(BlkLen32)));

            //accumulate_blklen32_r1c1blk2_zp_is_8_no_bc_lasx(av_00_epi8, av_01_epi8, scale_a0_8_ps, scale_a1_8_ps, QuantBDataPtr, QuantBScalePtr, acc[0], low_mask, bzp8);
            //accumulate_blklen32_r1c1blk2_zp_is_8_no_bc_lasx(av_00_epi8, av_01_epi8, scale_a0_8_ps, scale_a1_8_ps, QuantBDataPtr + StrideQuantBData, QuantBScalePtr + StrideQuantBScale, acc[1], low_mask, bzp8);
            //accumulate_blklen32_r1c1blk2_zp_is_8_no_bc_lasx(av_00_epi8, av_01_epi8, scale_a0_8_ps, scale_a1_8_ps, QuantBDataPtr + 2 * StrideQuantBData, QuantBScalePtr + 2 * StrideQuantBScale, acc[2], low_mask, bzp8);
            //accumulate_blklen32_r1c1blk2_zp_is_8_no_bc_lasx(av_00_epi8, av_01_epi8, scale_a0_8_ps, scale_a1_8_ps, QuantBDataPtr + 3 * StrideQuantBData, QuantBScalePtr + 3 * StrideQuantBScale, acc[3], low_mask, bzp8);
            if constexpr (HasZeroPoint) {
                accumulate_blklen32_r1c1blk2_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, QuantBZeroPointPtr, acc[0], low_mask);
                accumulate_blklen32_r1c1blk2_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + StrideQuantBData2, QuantAScalePtr, QuantBScalePtr + StrideQuantBScale2, QuantBZeroPointPtr + StrideQuantBZeroPoint, acc[1], low_mask);
                accumulate_blklen32_r1c1blk2_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * StrideQuantBData2, QuantAScalePtr, QuantBScalePtr + 2 * StrideQuantBScale2, QuantBZeroPointPtr + 2 * StrideQuantBZeroPoint, acc[2], low_mask);
                accumulate_blklen32_r1c1blk2_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * StrideQuantBData2, QuantAScalePtr, QuantBScalePtr + 3 * StrideQuantBScale2, QuantBZeroPointPtr + 3 * StrideQuantBZeroPoint, acc[3], low_mask);

            } else {
                const __m256i bzp8 = __lasx_xvrepli_b(8);
                accumulate_blklen32_r1c1blk2_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc[0], low_mask, bzp8);
                accumulate_blklen32_r1c1blk2_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + StrideQuantBData2, QuantAScalePtr, QuantBScalePtr + StrideQuantBScale2, acc[1], low_mask, bzp8);
                accumulate_blklen32_r1c1blk2_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * StrideQuantBData2, QuantAScalePtr, QuantBScalePtr + 2 * StrideQuantBScale2, acc[2], low_mask, bzp8);
                accumulate_blklen32_r1c1blk2_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * StrideQuantBData2, QuantAScalePtr, QuantBScalePtr + 3 * StrideQuantBScale2, acc[3], low_mask, bzp8);
            }
            // increment block pointers
            QuantAPtr += BlkLen32 * PerAccuBlk2;
            QuantAScalePtr += PerAccuBlk2;
            QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk2 * NCols4;
            QuantBScalePtr += PerAccuBlk2 * NCols4;
            if constexpr (HasZeroPoint) {
                QuantBZeroPointPtr += 1;
            }
        }

        // TODO: use a loop in case PerAccuBlk2 is not 2.
        if (k_blks_remaining > 0) {
            // load A
            const std::byte* QuantABlk0 = QuantAPtr;
            const __m256i av_00_epi8 = __lasx_xvld(QuantABlk0, 0);
            const float& scale_a00 = *QuantAScalePtr;
            {
                const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
                accumulate_blklen32_r1c1blk1_zp_lasx<HasZeroPoint>(av_00_epi8, QuantBDataPtr, scale_00, QuantBZeroPointPtr, acc[0], low_mask);
            }
            {
                const float& scale_00 = scale_a00 * (QuantBScalePtr + StrideQuantBScale1)[0];
                accumulate_blklen32_r1c1blk1_zp_lasx<HasZeroPoint>(av_00_epi8, QuantBDataPtr + StrideQuantBData1, scale_00, QuantBZeroPointPtr + StrideQuantBZeroPoint, acc[1], low_mask);
            }
            {
                const float& scale_00 = scale_a00 * (QuantBScalePtr + 2 * StrideQuantBScale1)[0];
                accumulate_blklen32_r1c1blk1_zp_lasx<HasZeroPoint>(av_00_epi8, QuantBDataPtr + 2 * StrideQuantBData1, scale_00, QuantBZeroPointPtr + 2 * StrideQuantBZeroPoint, acc[2], low_mask);
            }
            {
                const float& scale_00 = scale_a00 * (QuantBScalePtr + 3 * StrideQuantBScale1)[0];
                accumulate_blklen32_r1c1blk1_zp_lasx<HasZeroPoint>(av_00_epi8, QuantBDataPtr + 3 * StrideQuantBData1, scale_00, QuantBZeroPointPtr + 3 * StrideQuantBZeroPoint, acc[3], low_mask);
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
        if constexpr (HasZeroPoint) {
            QuantBZeroPointColPtr += NCols4 * StrideQuantBZeroPoint;
        }

        BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
        SumPtr += NCols4;
    }
}

template <bool HasZeroPoint>
MLAS_FORCEINLINE void
Q4Int8GemmM1C1BlkLen32Lasx(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias
)
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    constexpr size_t BlkDataSizeInBytes16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);

    // process 2 blks of 64 4b weights a time
    constexpr size_t PerAccuBlk2 = 2;

    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBScale = BlockCountK;
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);

    [[maybe_unused]] size_t QuantBZeroPointIdx = 0;  // track half byte increments with this index instead of a pointer
    assert(CountN < NCols4);

    const std::byte* QuantBDataColPtr = QuantBData;
    const float* QuantBScaleColPtr = QuantBScale;
    const std::byte* QuantBZeroPointColPtr = QuantBZeroPoint;
    const float* BiasPtr = Bias;
    auto* SumPtr = C;

    const __m256i low_mask = __lasx_xvrepli_b(0x0F);
    [[maybe_unused]] const __m256i bzp8 = __lasx_xvrepli_b(8);
    for (size_t n = 0; n < CountN; n++) {
        const std::byte* QuantAPtr = QuantA;
        const float* QuantAScalePtr = QuantAScale;
        const std::byte* QuantBDataPtr = QuantBDataColPtr;
        const float* QuantBScalePtr = QuantBScaleColPtr;
        const std::byte* QuantBZeroPointPtr = QuantBZeroPointColPtr;

        __m256 acc0 = (__m256)__lasx_xvldi(0);
        size_t k_blks_remaining = BlockCountK;
        for (; k_blks_remaining > 1; k_blks_remaining -= PerAccuBlk2) {
            const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
            const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + BlkLen32, 0);
            //const __m256 scale_a0_8_ps = lasx_set1_s(Q8BlkScale(QuantAPtr));
            //const __m256 scale_a1_8_ps = lasx_set1_s(Q8BlkScale(QuantAPtr + Q8BlkSize(BlkLen32)));

            if constexpr (HasZeroPoint) {
                accumulate_blklen32_r1c1blk2_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, QuantBZeroPointPtr, acc0, low_mask);
            } else {
                accumulate_blklen32_r1c1blk2_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0, low_mask, bzp8);
            }

            // increment block pointers
            QuantAPtr += BlkLen32 * PerAccuBlk2;
            QuantAScalePtr += PerAccuBlk2;
            QuantBDataPtr += BlkDataSizeInBytes16 * PerAccuBlk2;
            QuantBScalePtr += PerAccuBlk2;
            if constexpr (HasZeroPoint) {
                QuantBZeroPointPtr += 1;
            }
        }

        // TODO: use a loop in case PerAccuBlk2 is not 2.
        if (k_blks_remaining > 0) {
            const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
            const float& scale_a00 = *QuantAScalePtr;
            const float& scale_00 = scale_a00 * (QuantBScalePtr)[0];
            accumulate_blklen32_r1c1blk1_zp_lasx<HasZeroPoint>(av_00_epi8, QuantBDataPtr, scale_00, QuantBZeroPointPtr, acc0, low_mask);
        }

        *SumPtr = hsum_float_8(acc0);
        if (BiasPtr) {
            *SumPtr += *BiasPtr;
        }

        // move to next column
        QuantBDataColPtr += StrideQuantBData;
        QuantBScaleColPtr += StrideQuantBScale;
        if constexpr (HasZeroPoint) {
            QuantBZeroPointColPtr += StrideQuantBZeroPoint;
        }

        BiasPtr += BiasPtr != nullptr ? 1 : 0;
        SumPtr += 1;
    }
}

template <bool HasZeroPoint>
MLAS_FORCEINLINE
void
MlasQ4Int8GemmM1KernelBlkLen32Lasx(
        const std::byte* QuantA,
        const float* QuantAScale,
        const std::byte* QuantBData,
        const float* QuantBScale,
        const std::byte* QuantBZeroPoint,
        float* C,
        size_t CountN,
        size_t BlockCountK,
        const float* Bias
    )
{
    constexpr size_t BlkLen32 = 32;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;

    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen32);
    const size_t StrideQuantBScale = BlockCountK;
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);

    size_t remainingCols = CountN % NCols4;
    size_t multipleCols = CountN - remainingCols;

    if (multipleCols > 0) {
        Q4Int8GemmM1C4BlkLen32Lasx<HasZeroPoint>(
            QuantA,
            QuantAScale,
            QuantBData,
            QuantBScale,
            QuantBZeroPoint,
            C,
            multipleCols,
            BlockCountK,
            Bias);
    }

    if (remainingCols > 0) {
        Q4Int8GemmM1C1BlkLen32Lasx<HasZeroPoint>(
            QuantA,
            QuantAScale,
            QuantBData + multipleCols * StrideQuantBData,
            QuantBScale + multipleCols * StrideQuantBScale,
            QuantBZeroPoint ? QuantBZeroPoint + multipleCols * StrideQuantBZeroPoint : nullptr,
            C + multipleCols,
            remainingCols,
            BlockCountK,
            Bias ? Bias + multipleCols : nullptr);
    }
}
