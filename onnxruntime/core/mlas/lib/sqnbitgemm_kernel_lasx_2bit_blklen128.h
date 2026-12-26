/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    sqnbitgemm_kernel_lasx_2bit_blklen128.h

Abstract:

    AVX2 (-VNNI) W2 kernel for BlkLen=128, consuming the block-group packed
    layout (sqnbitgemm_kernel_avx512_2bit.h). A 128-element K-block is four YMM
    quarters on AVX2, so each block's dot is four chained VPDPBUSD. Preloading
    all activations would exceed the 16-YMM file, so the accumulator loads
    activations from a base pointer guarded by a valid-block count, which also
    folds in the K-tail handling.

--*/

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>

#include <lsxintrin.h>
#include <lasxintrin.h>

#include "mlasi.h"
#include "qnbitgemm.h"
#include "sqnbitgemm_kernel_lasx_common.h"
#include "sqnbitgemm_kernel_lasx_2bit.h"

namespace onnxruntime {
namespace mlas {
namespace sq2bit_lasx {

//using namespace sq2bit_avx512;

// One block's dot: four 32-lane quarters summed into one int32 vector. `Shift`
// selects the 2-bit field (0/2/4/6) for block {0,1,2,3}.
template <int Shift>
static MLAS_FORCEINLINE __m256i
dot_one_block_w2_blklen128(
    const __m256i& g0, const __m256i& g1, const __m256i& g2, const __m256i& g3,
    const std::byte* a_blk)
{
    const __m256i b0 = __lasx_xvandi_b(__lasx_xvsrli_h(g0, Shift), 0x03);
    const __m256i b1 = __lasx_xvandi_b(__lasx_xvsrli_h(g1, Shift), 0x03);
    const __m256i b2 = __lasx_xvandi_b(__lasx_xvsrli_h(g2, Shift), 0x03);
    const __m256i b3 = __lasx_xvandi_b(__lasx_xvsrli_h(g3, Shift), 0x03);
    const __m256i a0 = __lasx_xvld(a_blk + 0, 0);
    const __m256i a1 = __lasx_xvld(a_blk + 32, 0);
    const __m256i a2 = __lasx_xvld(a_blk + 64, 0);
    const __m256i a3 = __lasx_xvld(a_blk + 96, 0);

    __m256i t0_0 = __lasx_xvmulwev_h_bu_b(b0, a0);
    __m256i t0_1 = __lasx_xvmulwod_h_bu_b(b0, a0);
    __m256i d = __lasx_xvadd_w(__lasx_xvhaddw_w_h(t0_0, t0_0), __lasx_xvhaddw_w_h(t0_1, t0_1));

    __m256i t1_0 = __lasx_xvmulwev_h_bu_b(b1, a1);
    __m256i t1_1 = __lasx_xvmulwod_h_bu_b(b1, a1);
    d = __lasx_xvadd_w(d, __lasx_xvadd_w(__lasx_xvhaddw_w_h(t1_0, t1_0), __lasx_xvhaddw_w_h(t1_1, t1_1)));

    __m256i t2_0 = __lasx_xvmulwev_h_bu_b(b2, a2);
    __m256i t2_1 = __lasx_xvmulwod_h_bu_b(b2, a2);
    d = __lasx_xvadd_w(d, __lasx_xvadd_w(__lasx_xvhaddw_w_h(t2_0, t2_0), __lasx_xvhaddw_w_h(t2_1, t2_1)));

    __m256i t3_0 = __lasx_xvmulwev_h_bu_b(b3, a3);
    __m256i t3_1 = __lasx_xvmulwod_h_bu_b(b3, a3);
    d = __lasx_xvadd_w(d, __lasx_xvadd_w(__lasx_xvhaddw_w_h(t3_0, t3_0), __lasx_xvhaddw_w_h(t3_1, t3_1)));

    return d;
}

//
// acc += sum_{k<nblk} scale_a[k]*scale_b[k] * dot128(a_base + k*128, block k).
// nblk is 4 for a full group or 1..3 for the K-tail; a_base blocks at k >= nblk
// are never loaded and their scale_a is 0.
//
static MLAS_FORCEINLINE void
accumulate_w2_blklen128_r1c1blk4(
    const std::byte* a_base, size_t nblk,
    const std::byte* QuantBDataPtr,
    const float* scale_a, const float* scale_b, __m256& acc)
{
    const __m256i g0 = __lasx_xvld(QuantBDataPtr + 0, 0);
    const __m256i g1 = __lasx_xvld(QuantBDataPtr + 32, 0);
    const __m256i g2 = __lasx_xvld(QuantBDataPtr + 64, 0);
    const __m256i g3 = __lasx_xvld(QuantBDataPtr + 96, 0);
    const __m256i zeroi = __lasx_xvldi(0);

    const __m256i d0 = dot_one_block_w2_blklen128<0>(g0, g1, g2, g3, a_base + 0 * kBlkLen128);
    const __m256i d1 =
        (nblk > 1) ? dot_one_block_w2_blklen128<2>(g0, g1, g2, g3, a_base + 1 * kBlkLen128) : zeroi;
    const __m256i d2 =
        (nblk > 2) ? dot_one_block_w2_blklen128<4>(g0, g1, g2, g3, a_base + 2 * kBlkLen128) : zeroi;
    const __m256i d3 =
        (nblk > 3) ? dot_one_block_w2_blklen128<6>(g0, g1, g2, g3, a_base + 3 * kBlkLen128) : zeroi;

    const __m256 s0 = lasx_set1_s(scale_a[0] * scale_b[0]);
    const __m256 s1 = lasx_set1_s(scale_a[1] * scale_b[1]);
    const __m256 s2 = lasx_set1_s(scale_a[2] * scale_b[2]);
    const __m256 s3 = lasx_set1_s(scale_a[3] * scale_b[3]);

    __m256 acc_lo = __lasx_xvfmul_s(__lasx_xvffint_s_w(d0), s0);
    __m256 acc_hi = __lasx_xvfmul_s(__lasx_xvffint_s_w(d1), s1);
    acc_lo = __lasx_xvfmadd_s(__lasx_xvffint_s_w(d2), s2, acc_lo);
    acc_hi = __lasx_xvfmadd_s(__lasx_xvffint_s_w(d3), s3, acc_hi);
    acc = __lasx_xvfadd_s(acc, __lasx_xvfadd_s(acc_lo, acc_hi));
}

MLAS_FORCEINLINE void
Q2Int8GemmR1xC4BlkLen128Lasx(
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
    const size_t lda = BlockCountK * kBlkLen128;
    constexpr size_t PerColGroupBytes = kBlockGroupBytes128;
    constexpr size_t PerColGroupScale = kBlockGroupBlks;
    constexpr size_t PerKGroupAdvanceBytes = kNCols4 * PerColGroupBytes;
    constexpr size_t PerKGroupAdvanceScale = kNCols4 * PerColGroupScale;
    const size_t BlockGroupCountKPadded = MlasDivRoundup(BlockCountK, kBlockGroupBlks);
    const size_t BlockCountKPadded = BlockGroupCountKPadded * kBlockGroupBlks;
    const size_t GroupStrideBytes = BlockCountKPadded * kNCols4 * kBlkBytes128;
    const size_t GroupStrideScale = BlockCountKPadded * kNCols4;

    assert(CountN % kNCols4 == 0);
    const size_t FullGroups = BlockCountK / kBlockGroupBlks;
    const size_t TailBlocks = BlockCountK % kBlockGroupBlks;

    for (size_t m = 0; m < CountM; ++m) {
        const std::byte* QuantBDataColPtr = QuantBData;
        const float* QuantBScaleColPtr = QuantBScale;
        const float* BiasPtr = Bias;
        float* SumPtr = C + m * ldc;

        for (size_t n = 0; n < CountN; n += kNCols4) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;
            const std::byte* QuantBDataPtr = QuantBDataColPtr;
            const float* QuantBScalePtr = QuantBScaleColPtr;

            __m256 acc[kNCols4] = {
                (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0),
                (__m256)__lasx_xvldi(0), (__m256)__lasx_xvldi(0)
            };

            for (size_t sb = 0; sb < FullGroups; ++sb) {
                for (size_t c = 0; c < kNCols4; ++c) {
                    accumulate_w2_blklen128_r1c1blk4(
                        QuantAPtr, kBlockGroupBlks,
                        QuantBDataPtr + c * PerColGroupBytes,
                        QuantAScalePtr, QuantBScalePtr + c * PerColGroupScale, acc[c]);
                }
                QuantAPtr += kBlkLen128 * kBlockGroupBlks;
                QuantAScalePtr += kBlockGroupBlks;
                QuantBDataPtr += PerKGroupAdvanceBytes;
                QuantBScalePtr += PerKGroupAdvanceScale;
            }

            if (TailBlocks > 0) {
                float scale_a_safe[kBlockGroupBlks] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (size_t i = 0; i < TailBlocks; ++i) scale_a_safe[i] = QuantAScalePtr[i];
                for (size_t c = 0; c < kNCols4; ++c) {
                    accumulate_w2_blklen128_r1c1blk4(
                        QuantAPtr, TailBlocks,
                        QuantBDataPtr + c * PerColGroupBytes,
                        scale_a_safe, QuantBScalePtr + c * PerColGroupScale, acc[c]);
                }
            }

            SumPtr[0] = hsum_float_8(acc[0]);
            SumPtr[1] = hsum_float_8(acc[1]);
            SumPtr[2] = hsum_float_8(acc[2]);
            SumPtr[3] = hsum_float_8(acc[3]);
            if (BiasPtr != nullptr) {
                SumPtr[0] += BiasPtr[0];
                SumPtr[1] += BiasPtr[1];
                SumPtr[2] += BiasPtr[2];
                SumPtr[3] += BiasPtr[3];
            }

            QuantBDataColPtr += GroupStrideBytes;
            QuantBScaleColPtr += GroupStrideScale;
            if (BiasPtr != nullptr) {
                BiasPtr += kNCols4;
            }
            SumPtr += kNCols4;
        }
    }
}

MLAS_FORCEINLINE void
Q2Int8GemmRMxC_Tail_BlkLen128Lasx(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBDataTail,
    const float* QuantBScaleTail,
    float* C,
    size_t CountM,
    size_t TailN,
    size_t BlockCountK,
    const float* BiasTail,
    size_t ldc)
{
    assert(TailN >= 1 && TailN <= 3);
    const size_t lda = BlockCountK * kBlkLen128;
    const size_t BlockGroupCountKPadded = MlasDivRoundup(BlockCountK, kBlockGroupBlks);
    const size_t FullGroups = BlockCountK / kBlockGroupBlks;
    const size_t TailBlocks = BlockCountK % kBlockGroupBlks;
    const size_t ColStrideBytes = BlockGroupCountKPadded * kBlockGroupBytes128;
    const size_t ColStrideScale = BlockGroupCountKPadded * kBlockGroupBlks;

    for (size_t m = 0; m < CountM; ++m) {
        for (size_t c = 0; c < TailN; ++c) {
            const std::byte* QuantAPtr = QuantA + m * lda;
            const float* QuantAScalePtr = QuantAScale + m * BlockCountK;
            const std::byte* QuantBDataPtr = QuantBDataTail + c * ColStrideBytes;
            const float* QuantBScalePtr = QuantBScaleTail + c * ColStrideScale;

            __m256 acc = (__m256)__lasx_xvldi(0);

            for (size_t sb = 0; sb < FullGroups; ++sb) {
                accumulate_w2_blklen128_r1c1blk4(
                    QuantAPtr, kBlockGroupBlks, QuantBDataPtr, QuantAScalePtr, QuantBScalePtr, acc);
                QuantAPtr += kBlkLen128 * kBlockGroupBlks;
                QuantAScalePtr += kBlockGroupBlks;
                QuantBDataPtr += kBlockGroupBytes128;
                QuantBScalePtr += kBlockGroupBlks;
            }

            if (TailBlocks > 0) {
                float scale_a_safe[kBlockGroupBlks] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (size_t i = 0; i < TailBlocks; ++i) scale_a_safe[i] = QuantAScalePtr[i];
                accumulate_w2_blklen128_r1c1blk4(
                    QuantAPtr, TailBlocks, QuantBDataPtr, scale_a_safe, QuantBScalePtr, acc);
            }

            float v = hsum_float_8(acc);
            if (BiasTail != nullptr) v += BiasTail[c];
            C[m * ldc + c] = v;
        }
    }
}

static MLAS_FORCEINLINE size_t MLASCALL
SQ2BitGemmKernel_BlkSum_CompInt8_BlkLen128_Lasx(
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc,
    const float* ABlockSum,
    const float* QuantBBlkSum)
{
    if (BlockCountK == 0 || CountM == 0 || CountN == 0) {
        return 0;
    }

    const size_t NMain = (CountN / kNCols4) * kNCols4;
    const size_t NTail = CountN - NMain;

    if (NMain > 0) {
        Q2Int8GemmR1xC4BlkLen128Lasx(
            QuantA, QuantAScale, QuantBData, QuantBScale,
            C, CountM, NMain, BlockCountK, Bias, ldc);
    }

    if (NTail > 0) {
        const size_t BlockGroupCountKPadded = MlasDivRoundup(BlockCountK, kBlockGroupBlks);
        const std::byte* QuantBDataTail =
            QuantBData + NMain * BlockGroupCountKPadded * kBlockGroupBytes128;
        const float* QuantBScaleTail =
            QuantBScale + NMain * BlockGroupCountKPadded * kBlockGroupBlks;
        const float* BiasTail = (Bias != nullptr) ? Bias + NMain : nullptr;

        Q2Int8GemmRMxC_Tail_BlkLen128Lasx(
            QuantA, QuantAScale, QuantBDataTail, QuantBScaleTail,
            C + NMain, CountM, NTail, BlockCountK, BiasTail, ldc);
    }

    float* c_blk = C;
    const float* b_blk_sum = QuantBBlkSum;
    size_t RowsRemaining = CountM;
    const float* a_blksum_row = ABlockSum;
    while (RowsRemaining > 0) {
#if !defined(FORCE_GENERIC_ALGORITHMS)
        const auto RowsHandled = GetMlasPlatform().GemmFloatKernel(
            a_blksum_row, b_blk_sum, c_blk,
            BlockCountK, RowsRemaining, CountN, BlockCountK, ldc,
            1.0f, /*ZeroMode=*/false);
#else
        auto RowsHandled = MlasSgemmKernelAdd(
            a_blksum_row, b_blk_sum, c_blk,
            BlockCountK, RowsRemaining, CountN, BlockCountK, ldc,
            1.0f);
#endif

        c_blk += ldc * RowsHandled;
        a_blksum_row += BlockCountK * RowsHandled;
        RowsRemaining -= RowsHandled;
    }
    return CountM;
}

}  // namespace sq2bit_lasx
}  // namespace mlas
}  // namespace onnxruntime
