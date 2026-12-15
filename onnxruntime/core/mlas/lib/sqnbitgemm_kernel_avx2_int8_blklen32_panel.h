/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    sqnbitgemm_kernel_avx2_int8_blklen32_panel.h

Abstract:

    This module implements an AVX2 4-bit x int8 GEMM micro-kernel for BlkLen == 32 and
    M > 1 (prefill) that works on column-interleaved 8-column panels.

--*/

#pragma once
//
// AVX2 4-bit x int8 GEMM micro-kernel for BlkLen == 32 and M > 1 (prefill).
//
// The general CompInt8 BlkLen32 kernel walks a 2-row x 4-column tile and reduces every
// 64-value (row, column) dot product horizontally (vphaddw + vpmaddwd) before the per-block
// float rescale, so each unpacked B vector feeds only two rows and a large part of the
// instruction stream is reduction and rescaling overhead.
//
// This kernel works on 8-column panels instead. Each panel is unpacked once per call into a
// column-interleaved int8 buffer: for every block and every group of 4 consecutive k, one
// 32-byte vector holds those 4 values for all 8 columns. A 4-byte broadcast of the matching
// A values then multiplies all 8 columns with one vpmaddubsw, and the 8 partial products of
// a block are summed in int16 lanes that already line up with the output columns, so no
// horizontal reduction is needed: one vpmaddwd, one convert and one FMA per row and block.
// int16 accumulation is exact: 8 steps x 2 x 15 x 127 = 30480 < 32767.
//
// B uses the packed CompInt8 layout of PackQuantB (SubBlkLen 64): full groups of 4 columns,
// each 64-value sub-block stored as 32 bytes (low nibbles block 2s, high nibbles block 2s+1),
// sub-blocks of the 4 columns interleaved, and scales interleaved [s][column][2]. The kernel
// therefore requires an even BlockCountK and whole 8-column panels; callers route other
// shapes (and any remaining columns) to the general kernel. Like the general kernel it
// computes sum(a * q) for the unsigned 4-bit q; the zero point is applied by the caller's
// block-sum GEMM.
//

#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "qnbitgemm.h"

namespace sq4bit_panel_avx2 {

constexpr size_t BlkLen = 32;
constexpr size_t PanelCols = 8;
constexpr size_t QuadsPerBlk = BlkLen / 4;
constexpr size_t PanelBlkBytes = QuadsPerBlk * 32;  // 8 vectors of 32 bytes per block

// Smallest row count for which unpacking a panel is cheaper than the general kernel.
constexpr size_t MinRows = 8;

// A strip of CountM rows x KChunkBlks blocks is kept near 128 KB so it stays in L2 while every
// panel of the call reuses it.
constexpr size_t AStripBytes = 128 * 1024;

MLAS_FORCEINLINE void
Transpose8x8Epi32(__m256i v[8])
{
    const __m256i t0 = _mm256_unpacklo_epi32(v[0], v[1]);
    const __m256i t1 = _mm256_unpackhi_epi32(v[0], v[1]);
    const __m256i t2 = _mm256_unpacklo_epi32(v[2], v[3]);
    const __m256i t3 = _mm256_unpackhi_epi32(v[2], v[3]);
    const __m256i t4 = _mm256_unpacklo_epi32(v[4], v[5]);
    const __m256i t5 = _mm256_unpackhi_epi32(v[4], v[5]);
    const __m256i t6 = _mm256_unpacklo_epi32(v[6], v[7]);
    const __m256i t7 = _mm256_unpackhi_epi32(v[6], v[7]);

    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi64(t5, t7);

    v[0] = _mm256_permute2x128_si256(u0, u4, 0x20);
    v[1] = _mm256_permute2x128_si256(u1, u5, 0x20);
    v[2] = _mm256_permute2x128_si256(u2, u6, 0x20);
    v[3] = _mm256_permute2x128_si256(u3, u7, 0x20);
    v[4] = _mm256_permute2x128_si256(u0, u4, 0x31);
    v[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
    v[6] = _mm256_permute2x128_si256(u2, u6, 0x31);
    v[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}

//
// Unpacks columns [n, n + 8) (n % 8 == 0, inside full 4-column groups) into
// PanelB[blk][quad][column][4] (unsigned 0..15) and PanelScale[blk][column].
//
MLAS_FORCEINLINE void
UnpackPanel(
    const std::byte* QuantBData,  // packed data of column n
    const float* QuantBScale,     // packed scales of column n
    size_t BlockCountK,
    uint8_t* PanelB,
    float* PanelScale
)
{
    const size_t GroupDataStride = 4 * BlockCountK * MlasQNBitBlkDataSizeInBytes(4, BlkLen);
    const size_t GroupScaleStride = 4 * BlockCountK;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    for (size_t s = 0; s < BlockCountK / 2; ++s) {
        __m256i lo[8];
        __m256i hi[8];
        for (size_t c = 0; c < PanelCols; ++c) {
            const std::byte* p = QuantBData + (c / 4) * GroupDataStride + (s * 4 + c % 4) * 32;
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            lo[c] = _mm256_and_si256(packed, low_mask);
            hi[c] = _mm256_and_si256(_mm256_srli_epi16(packed, 4), low_mask);
        }
        Transpose8x8Epi32(lo);
        Transpose8x8Epi32(hi);
        uint8_t* dst0 = PanelB + (2 * s) * PanelBlkBytes;
        uint8_t* dst1 = dst0 + PanelBlkBytes;
        for (size_t q = 0; q < QuadsPerBlk; ++q) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + q * 32), lo[q]);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + q * 32), hi[q]);
        }
        for (size_t c = 0; c < PanelCols; ++c) {
            const float* sc = QuantBScale + (c / 4) * GroupScaleStride + s * 8 + (c % 4) * 2;
            PanelScale[(2 * s) * PanelCols + c] = sc[0];
            PanelScale[(2 * s + 1) * PanelCols + c] = sc[1];
        }
    }
}

//
// Broadcasts 4 int8 values. vbroadcastss from memory is a single load uop; building the
// vector from a general-purpose register would take two vector uops.
//
MLAS_FORCEINLINE __m256i
BroadcastQuad(const std::byte* a)
{
    return _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(a)));
}

//
// Accumulates blocks [BlkStart, BlkEnd) of an NRows x 8 tile into C (or stores them when
// Accumulate is false, adding Bias).
//
template <size_t NRows>
MLAS_FORCEINLINE void
PanelTile(
    const std::byte* QuantA,
    const float* QuantAScale,
    size_t lda,
    size_t BlockCountK,
    size_t BlkStart,
    size_t BlkEnd,
    bool Accumulate,
    const uint8_t* PanelB,
    const float* PanelScale,
    const float* Bias,
    float* C,
    size_t ldc
)
{
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NRows];
    for (size_t r = 0; r < NRows; ++r) {
        acc[r] = _mm256_setzero_ps();
    }

    for (size_t blk = BlkStart; blk < BlkEnd; ++blk) {
        const uint8_t* pb = PanelB + blk * PanelBlkBytes;
        __m256i b[QuadsPerBlk];
        for (size_t q = 0; q < QuadsPerBlk; ++q) {
            b[q] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + q * 32));
        }
        const __m256 scale_b = _mm256_loadu_ps(PanelScale + blk * PanelCols);

        for (size_t r = 0; r < NRows; ++r) {
            const std::byte* a = QuantA + r * lda + blk * BlkLen;
            __m256i sum16 = _mm256_maddubs_epi16(b[0], BroadcastQuad(a));
            for (size_t q = 1; q < QuadsPerBlk; ++q) {
                sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(b[q], BroadcastQuad(a + 4 * q)));
            }
            const __m256 sum = _mm256_cvtepi32_ps(_mm256_madd_epi16(sum16, ones));
            const __m256 scale = _mm256_mul_ps(_mm256_set1_ps(QuantAScale[r * BlockCountK + blk]), scale_b);
            acc[r] = _mm256_fmadd_ps(sum, scale, acc[r]);
        }
    }

    if (Accumulate) {
        for (size_t r = 0; r < NRows; ++r) {
            _mm256_storeu_ps(C + r * ldc, _mm256_add_ps(acc[r], _mm256_loadu_ps(C + r * ldc)));
        }
        return;
    }
    const __m256 bias = (Bias != nullptr) ? _mm256_loadu_ps(Bias) : _mm256_setzero_ps();
    for (size_t r = 0; r < NRows; ++r) {
        _mm256_storeu_ps(C + r * ldc, _mm256_add_ps(acc[r], bias));
    }
}

//
// Computes the panel part of C[CountM x CountN] = A * B (unsigned 4-bit B, no zero point) for
// the first (CountN / 8) * 8 columns and returns that column count. Requires BlkLen == 32 and
// an even BlockCountK.
//
inline size_t
Q4Int8GemmPanelsBlkLen32(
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
    thread_local std::vector<uint8_t> panel_b;
    thread_local std::vector<float> panel_scale;
    const size_t PanelCount = CountN / PanelCols;
    panel_b.resize(PanelCount * BlockCountK * PanelBlkBytes);
    panel_scale.resize(PanelCount * BlockCountK * PanelCols);

    const size_t lda = BlockCountK * BlkLen;
    const size_t ldb = BlockCountK * MlasQNBitBlkDataSizeInBytes(4, BlkLen);

    for (size_t p = 0; p < PanelCount; ++p) {
        const size_t n = p * PanelCols;
        UnpackPanel(QuantBData + n * ldb, QuantBScale + n * BlockCountK, BlockCountK,
                    panel_b.data() + p * BlockCountK * PanelBlkBytes, panel_scale.data() + p * BlockCountK * PanelCols);
    }

    const size_t KChunkBlks = std::max<size_t>(4, AStripBytes / (CountM * BlkLen));
    for (size_t k0 = 0; k0 < BlockCountK; k0 += KChunkBlks) {
        const size_t k1 = std::min(BlockCountK, k0 + KChunkBlks);
        const bool accumulate = k0 != 0;
        for (size_t p = 0; p < PanelCount; ++p) {
            const size_t n = p * PanelCols;
            const uint8_t* pb = panel_b.data() + p * BlockCountK * PanelBlkBytes;
            const float* ps = panel_scale.data() + p * BlockCountK * PanelCols;
            const float* bias = (Bias != nullptr) ? Bias + n : nullptr;

            size_t m = 0;
            for (; m + 4 <= CountM; m += 4) {
                PanelTile<4>(QuantA + m * lda, QuantAScale + m * BlockCountK, lda, BlockCountK, k0, k1, accumulate,
                             pb, ps, bias, C + m * ldc + n, ldc);
            }
            switch (CountM - m) {
                case 3:
                    PanelTile<3>(QuantA + m * lda, QuantAScale + m * BlockCountK, lda, BlockCountK, k0, k1, accumulate,
                                 pb, ps, bias, C + m * ldc + n, ldc);
                    break;
                case 2:
                    PanelTile<2>(QuantA + m * lda, QuantAScale + m * BlockCountK, lda, BlockCountK, k0, k1, accumulate,
                                 pb, ps, bias, C + m * ldc + n, ldc);
                    break;
                case 1:
                    PanelTile<1>(QuantA + m * lda, QuantAScale + m * BlockCountK, lda, BlockCountK, k0, k1, accumulate,
                                 pb, ps, bias, C + m * ldc + n, ldc);
                    break;
                default:
                    break;
            }
        }
    }
    return PanelCount * PanelCols;
}

}  // namespace sq4bit_panel_avx2
