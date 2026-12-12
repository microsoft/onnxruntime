#pragma once
#include <algorithm>
#include <cassert>
#include <utility>

#include "qnbitgemm.h"
#include "sqnbitgemm_kernel_lasx_common.h"


static MLAS_FORCEINLINE void
accumulate_blklen64_r1c1blk1_zp_lasx(
    const __m256i& av00_32_epi8,
    const __m256i& av01_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a,
    const float* scale_b,
    const std::byte* QuantBZeroPointPtr,
    const bool is_lower_half_byte_zp,
    __m256& acc0
)
{
    // | v0  v32 | v1  v33 | ... | v30 v62 | v31 v63 |
    const __m256i bv_packed = __lasx_xvld(QuantBDataPtr, 0);
    __m256i bv0_32_epi8 = __lasx_xvandi_b(bv_packed, 0x0F);                          // 0, 1,...30, 31
    __m256i bv1_32_epi8 = __lasx_xvsrli_h(__lasx_xvsub_b(bv_packed, bv0_32_epi8), 4);  // 32, 33,...62, 63

    const __m256i bzp8 = __lasx_xvreplgr2vr_b(get_zp<true>(is_lower_half_byte_zp, QuantBZeroPointPtr));
    bv0_32_epi8 = __lasx_xvsub_b(bv0_32_epi8, bzp8);
    bv1_32_epi8 = __lasx_xvsub_b(bv1_32_epi8, bzp8);

    __m256i t0 = __lasx_xvsigncov_b(bv0_32_epi8, bv0_32_epi8);
    __m256i t1 = __lasx_xvsigncov_b(bv0_32_epi8, av00_32_epi8);
    const __m256i dot0_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));

    t0 = __lasx_xvsigncov_b(bv1_32_epi8, bv1_32_epi8);
    t1 = __lasx_xvsigncov_b(bv1_32_epi8, av01_32_epi8);
    const __m256i dot1_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));

    const __m256i sum_16_epi16 = lasx_xvhadd_h(dot0_16_epi16, dot1_16_epi16);

    const __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(sum_16_epi16, sum_16_epi16);
    const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);

    __m256 scale_a_8_ps = (__m256)__lasx_xvldrepl_w(scale_a, 0);
    __m256 scale_b_8_ps = (__m256)__lasx_xvldrepl_w(scale_b, 0);

    acc0 = __lasx_xvfmadd_s(sum_ps, __lasx_xvfmul_s(scale_a_8_ps, scale_b_8_ps), acc0);
}

static MLAS_FORCEINLINE void
accumulate_blklen64_r1c1blk1_zp_is_8_lasx(
    const __m256i& av00_32_epi8,
    const __m256i& av01_32_epi8,
    const std::byte* QuantBDataPtr,
    const float* scale_a,
    const float* scale_b,
    __m256& acc0,
    const __m256i& bzp8
)
{
    // | v0  v32 | v1  v33 | ... | v30 v62 | v31 v63 |
    const __m256i bv_packed = __lasx_xvld(QuantBDataPtr, 0);
    __m256i bv0_32_epi8 = __lasx_xvandi_b(bv_packed, 0x0F);                          // 0, 1,...30, 31
    __m256i bv1_32_epi8 = __lasx_xvsrli_h(__lasx_xvsub_b(bv_packed, bv0_32_epi8), 4);  // 32, 33,...62, 63

    bv0_32_epi8 = __lasx_xvsub_b(bv0_32_epi8, bzp8);
    bv1_32_epi8 = __lasx_xvsub_b(bv1_32_epi8, bzp8);

    __m256i t0 = __lasx_xvsigncov_b(bv0_32_epi8, bv0_32_epi8);
    __m256i t1 = __lasx_xvsigncov_b(bv0_32_epi8, av00_32_epi8);
    const __m256i dot0_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));

    t0 = __lasx_xvsigncov_b(bv1_32_epi8, bv1_32_epi8);
    t1 = __lasx_xvsigncov_b(bv1_32_epi8, av01_32_epi8);
    const __m256i dot1_16_epi16 = __lasx_xvsadd_h(__lasx_xvmulwod_h_bu_b(t0, t1), __lasx_xvmulwev_h_bu_b(t0, t1));

    const __m256i sum_16_epi16 = lasx_xvhadd_h(dot0_16_epi16, dot1_16_epi16);

    const __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(sum_16_epi16, sum_16_epi16);
    const __m256 sum_ps = __lasx_xvffint_s_w(sum_8_epi32);

    __m256 scale_a_8_ps = (__m256)__lasx_xvldrepl_w(scale_a, 0);
    __m256 scale_b_8_ps = (__m256)__lasx_xvldrepl_w(scale_b, 0);

    acc0 = __lasx_xvfmadd_s(sum_ps, __lasx_xvfmul_s(scale_a_8_ps, scale_b_8_ps), acc0);
}

template <bool HasZeroPoint>
MLAS_FORCEINLINE void
Q4Int8GemmM1C4BlkLen64Lasx(
    const size_t BlkLen,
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
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;
    constexpr size_t SubblkLen64 = 64;

    const size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen);
    const size_t PerBlkSubblkCount = BlkLen / SubblkLen64;
    const size_t SubblkDataSizeInBytes = BlkDataSizeInBytes / PerBlkSubblkCount;

    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen);
    const size_t StrideQuantBScale = BlockCountK;

    assert(CountN % NCols4 == 0);

    const std::byte* QuantBDataColPtr = QuantBData;
    const float* QuantBScaleColPtr = QuantBScale;
    const std::byte* QuantBZeroPointColPtr = QuantBZeroPoint;
    const float* BiasPtr = Bias;
    auto* SumPtr = C;

    const size_t StrideQuantBData1 = 1 * SubblkDataSizeInBytes;
    const size_t StrideQuantBScale1 = 1;
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);

    for (size_t n = 0; n < CountN; n += NCols4) {
        const std::byte* QuantAPtr = QuantA;
        const float* QuantAScalePtr = QuantAScale;

        const std::byte* QuantBDataPtr = QuantBDataColPtr;
        const float* QuantBScalePtr = QuantBScaleColPtr;
        const std::byte* QuantBZeroPointPtr = QuantBZeroPointColPtr;

        __m256 acc[NCols4] = {(__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0)};
        for (size_t k = 0; k < BlockCountK; ++k) {
            [[maybe_unused]] const bool is_lower_half_byte_zp = (k % 2) == 0;
            for (size_t kk = 0; kk < PerBlkSubblkCount; kk++) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + 32, 0);
                if constexpr (HasZeroPoint) {
                    accumulate_blklen64_r1c1blk1_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, QuantBZeroPointPtr, is_lower_half_byte_zp, acc[0]);
                    accumulate_blklen64_r1c1blk1_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + StrideQuantBData1, QuantAScalePtr, QuantBScalePtr + StrideQuantBScale1, QuantBZeroPointPtr + StrideQuantBZeroPoint, is_lower_half_byte_zp, acc[1]);
                    accumulate_blklen64_r1c1blk1_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * StrideQuantBData1, QuantAScalePtr, QuantBScalePtr + 2 * StrideQuantBScale1, QuantBZeroPointPtr + 2 * StrideQuantBZeroPoint, is_lower_half_byte_zp, acc[2]);
                    accumulate_blklen64_r1c1blk1_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * StrideQuantBData1, QuantAScalePtr, QuantBScalePtr + 3 * StrideQuantBScale1, QuantBZeroPointPtr + 3 * StrideQuantBZeroPoint, is_lower_half_byte_zp, acc[3]);
                } else {
                    const __m256i bzp8 = __lasx_xvrepli_b(8);
                    accumulate_blklen64_r1c1blk1_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc[0], bzp8);
                    accumulate_blklen64_r1c1blk1_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + StrideQuantBData1, QuantAScalePtr, QuantBScalePtr + StrideQuantBScale1, acc[1], bzp8);
                    accumulate_blklen64_r1c1blk1_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 2 * StrideQuantBData1, QuantAScalePtr, QuantBScalePtr + 2 * StrideQuantBScale1, acc[2], bzp8);
                    accumulate_blklen64_r1c1blk1_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr + 3 * StrideQuantBData1, QuantAScalePtr, QuantBScalePtr + 3 * StrideQuantBScale1, acc[3], bzp8);
                }

                // increment block pointers
                QuantAPtr += SubblkLen64;
                QuantBDataPtr += NCols4 * SubblkDataSizeInBytes;
            }
            QuantAScalePtr++;
            QuantBScalePtr += NCols4;
            if constexpr (HasZeroPoint) {
                QuantBZeroPointPtr += k % 2;
            }
        }

        __m128 acc_r0 = FoldAccumulators(acc[0], acc[1], acc[2], acc[3]);
        if (BiasPtr != nullptr) {
            acc_r0 = __lsx_vfadd_s(acc_r0, (__m128)__lsx_vld(BiasPtr, 0));
        }

        __lsx_vst(acc_r0, SumPtr, 0);

        // move to next NCols columns
        QuantBDataColPtr += NCols4 * StrideQuantBData;
        QuantBScaleColPtr += NCols4 * StrideQuantBScale;
        if constexpr (HasZeroPoint) {
            QuantBZeroPointColPtr += NCols4 * StrideQuantBZeroPoint;
        }
        BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
        SumPtr += NCols4;
    }
}

template <bool HasZeroPoint>
MLAS_FORCEINLINE void
Q4Int8GemmM1C1BlkLen64Lasx(
    const size_t BlkLen,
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
    constexpr size_t BlkBitWidth4 = 4;
    [[maybe_unused]] constexpr size_t NCols4 = 4;
    [[maybe_unused]] constexpr size_t NRows2 = 2;
    constexpr size_t SubblkLen = 64;

    const size_t BlkDataSizeInBytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen);
    const size_t PerBlkSubblkCount = BlkLen / SubblkLen;
    const size_t SubblkDataSizeInBytes = BlkDataSizeInBytes / PerBlkSubblkCount;

    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen);
    const size_t StrideQuantBScale = BlockCountK;
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);

    assert(CountN < NCols4);

    [[maybe_unused]] const __m256i bzp8 = __lasx_xvrepli_b(8);

    const std::byte* QuantBDataColPtr = QuantBData;
    const float* QuantBScaleColPtr = QuantBScale;
    const std::byte* QuantBZeroPointColPtr = QuantBZeroPoint;
    const float* BiasPtr = Bias;
    auto* SumPtr = C;

    for (size_t n = 0; n < CountN; n++) {
        const std::byte* QuantAPtr = QuantA;
        const float* QuantAScalePtr = QuantAScale;
        const std::byte* QuantBDataPtr = QuantBDataColPtr;
        const float* QuantBScalePtr = QuantBScaleColPtr;
        const std::byte* QuantBZeroPointPtr = QuantBZeroPointColPtr;

        __m256 acc0 = (__m256)__lasx_xvldi(0);
        for (size_t k = 0; k < BlockCountK; ++k) {
            [[maybe_unused]] const bool is_lower_half_byte_zp = (k % 2) == 0;
            for (size_t kk = 0; kk < PerBlkSubblkCount; kk++) {
                const __m256i av_00_epi8 = __lasx_xvld(QuantAPtr, 0);
                const __m256i av_01_epi8 = __lasx_xvld(QuantAPtr + 32, 0);

                if constexpr (HasZeroPoint) {
                    accumulate_blklen64_r1c1blk1_zp_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, QuantBZeroPointPtr, is_lower_half_byte_zp, acc0);
                } else {
                    accumulate_blklen64_r1c1blk1_zp_is_8_lasx(av_00_epi8, av_01_epi8, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc0, bzp8);
                }

                // increment block pointers
                QuantAPtr += SubblkLen;
                QuantBDataPtr += SubblkDataSizeInBytes;
            }
            QuantAScalePtr++;
            QuantBScalePtr++;
            if constexpr (HasZeroPoint) {
                QuantBZeroPointPtr += k % 2;
            }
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
MLAS_FORCEINLINE void
MlasQ4Int8GemmKernelBlkLen64Lasx(
    const size_t BlkLen,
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
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;

    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen);
    const size_t StrideQuantBScale = BlockCountK;
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);

    size_t remainingCols = CountN % NCols4;
    size_t multipleCols = CountN - remainingCols;

    if (multipleCols > 0) {
        Q4Int8GemmM1C4BlkLen64Lasx<HasZeroPoint>(
            BlkLen,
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
        Q4Int8GemmM1C1BlkLen64Lasx<HasZeroPoint>(
            BlkLen,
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
