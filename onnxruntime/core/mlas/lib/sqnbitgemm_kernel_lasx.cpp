/*++

Copyright (c) Microsoft Corporation. All rights reserved.
Copyright (c) Vladislav Shchapov. All rights reserved.

Licensed under the MIT License.

Module Name:

    sqnbitgemm_kernel_lasx.cpp

Abstract:

    This module implements the float/quantized n-bit integer matrix
    multiplication kernels for loongarch64. Accelerate inference
    optimization using lasx/lsx vector instruction sets.

--*/

#include <algorithm>
#include <cassert>
#include <cstring>
#include <utility>

#include <iostream>

#include <lsxintrin.h>
#include <lasxintrin.h>

#include "qnbitgemm.h"
#include "sqnbitgemm_kernel_lasx_common.h"
#include "sqnbitgemm_kernel_lasx_int8_blklen16.h"
#include "sqnbitgemm_kernel_lasx_int8_blklen32.h"
#include "sqnbitgemm_kernel_lasx_int8_blklen64.h"

#include "sqnbitgemm_kernel_lasx_2bit.h"
#include "sqnbitgemm_kernel_lasx_2bit_blklen32.h"
#include "sqnbitgemm_kernel_lasx_2bit_blklen64.h"
#include "sqnbitgemm_kernel_lasx_2bit_blklen128.h"

#include "sqnbitgemm_m1_sym_kernel_lasx_int8_blklen32.h"
#include "sqnbitgemm_m1_sym_kernel_lasx_int8_blklen64.h"

void
MlasCastF16ToF32KernelLasx(const unsigned short* src_fp16, float* dst_fp32, size_t size)
{
    size_t i = 0;

    // Process 16 elements at a time using AVX2
    for (; i + 15 < size; i += 16) {
        // Load 16 FP16 values into an AVX2 register
        __m256i fp16_values = __lasx_xvld(src_fp16 + i, 0);

        // Convert FP16 values to FP32
        __m256 fp32_values1 = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(fp16_values, 0xd8));
        __m256 fp32_values2 = __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(fp16_values, 0x72));

        // Store the converted FP32 values into the output vector
        __lasx_xvst(fp32_values1, dst_fp32 + i, 0);
        __lasx_xvst(fp32_values2, dst_fp32 + i + 8, 0);
    }

    // Process any remaining elements
    const MLAS_FP16* fp16 = reinterpret_cast<const MLAS_FP16*>(src_fp16);
    for (; i < size; ++i) {
        dst_fp32[i] = fp16[i].ToFloat();
    }
}

void
MlasCastF32ToF16KernelLasx(const float* src_fp32, unsigned short* dst_fp16, size_t size)
{
    size_t i = 0;

    // Process 8 elements at a time using AVX2
    for (; i + 8 <= size; i += 8) {
        __m256 fp32_chunk = (__m256)__lasx_xvld(&src_fp32[i], 0);
        __m256i fp16_chunk = __lasx_xvfcvt_h_s(fp32_chunk, fp32_chunk);
        fp16_chunk = __lasx_xvpermi_d(fp16_chunk, 0xd8);
        __lsx_vst(__lasx_extract_128_lo(fp16_chunk), &dst_fp16[i], 0);
    }

    // Process any remaining elements
    for (; i < size; ++i) {
        MLAS_FP16 fp16(src_fp32[i]);
        dst_fp16[i] = fp16.val;
    }
}

MLAS_FORCEINLINE
__m256
load_float_n_lasx(const float* data, int n)
{
    assert(n <= 8);
    if (n <= 0) {
        return (__m256)__lasx_xvldi(0);
    }
    if (n == 8) {
        return (__m256)__lasx_xvld(data, 0);
    }
    alignas(32) float buf[8] = {};
    for (int i = 0; i < n; ++i) {
        buf[i] = data[i];
    }
    return (__m256)__lasx_xvld(&buf, 0);
}

// Load n (<= 8) fp16 values and widen to float, zero-filling the unused lanes. The
// zero fill matches load_float_n_lasx so the max-abs and block-sum reductions see the
// same trailing zeros a float A row would.
MLAS_FORCEINLINE
__m256
load_fp16_n_lasx(const MLAS_FP16* data, int n)
{
    assert(n <= 8);
    if (n <= 0) {
        return (__m256)__lasx_xvldi(0);
    }
    __m128i d;
    if (n == 8) {
        d = __lsx_vld(data, 0);
    } else {
        uint16_t bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        std::memcpy(bits, data, static_cast<size_t>(n) * sizeof(uint16_t));
        d = __lsx_vld(bits, 0);
    }
    return __lasx_xvfcvtl_s_h(__lasx_xvpermi_d(__lasx_cast_128(d), 0xd8));
}

MLAS_FORCEINLINE void
Q4BitBlkDequantBForSgemmBlkLen16_CompFp32_lasx(
    float* FpData,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    const size_t CountN,
    const size_t CountK,
    const size_t BlockCountK
)
{
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth4 = 4;

    constexpr size_t blk_data_size_in_bytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);
    const size_t b_data_col_stride_in_bytes = BlockCountK * blk_data_size_in_bytes;
    // TODO: constexpr use temaplte parameter
    /*constexpr*/ const bool HasZeroPoint = QuantBZeroPoint != nullptr;
    const size_t zp_col_stride_in_bytes = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);

    constexpr size_t NCols8 = 8;                   // process NCols8 columns of QuantB at a time
    constexpr size_t GemmFloatKernelWidth16 = 16;  // mlas GemmFloatKernel requires B with width 16
    for (size_t col = 0; col < CountN; col += NCols8) {
        const int cols = std::min((int)NCols8, (int)CountN - (int)col);
        for (size_t k = 0; k < BlockCountK; k++) {
            // count # of tiles plus blks of the current tile from top
            const size_t tile_count = col / GemmFloatKernelWidth16;
            float* dst_ptr = FpData + (tile_count * CountK + k * BlkLen16) * GemmFloatKernelWidth16;
            if (col % GemmFloatKernelWidth16 >= NCols8) {
                // for the second half to 16 width tile
                dst_ptr += NCols8;
            }
            const std::byte* b_data_ptr = QuantBData + col * b_data_col_stride_in_bytes + k * blk_data_size_in_bytes;
            const float* scale_ptr = QuantBScale + col * BlockCountK + k;
            const std::byte* zp_ptr = QuantBZeroPoint + col * zp_col_stride_in_bytes + k / 2;
            bool is_lower = (k % 2) == 0;

            __m256i weight_16_epi16[NCols8];
            __m256 scale_8_ps[NCols8];
            UnrolledLoop<NCols8>([&](size_t col_) {
                if ((int)col_ < cols) {
                    // dst: | v0 v8 | v1 v9 | v2 vA | v3 vB | v4 vC | v5 vD | v6 vE | v7 vF |
                    const __m256i bvi = __lasx_xvinsve0_d(__lasx_xvldi(0), __lasx_xvldrepl_d((b_data_ptr + col_ * b_data_col_stride_in_bytes), 0), 3);
                    const __m256i lower = __lasx_xvandi_b(bvi, 0x0F);
                    const __m256i upper = __lasx_xvsrli_b(bvi, 4);
                    __m256i weight_16_epi8 = __lasx_xvpermi_d(__lasx_xvpackod_d(upper, lower), 0xD8);

                    if (HasZeroPoint) {
                        std::byte zp_packed = *(zp_ptr + col_ * zp_col_stride_in_bytes);
                        uint8_t zp = std::to_integer<int8_t>(is_lower ? (zp_packed & std::byte{0x0F}) : (zp_packed >> 4));
                        const __m256i zero_point = __lasx_xvreplgr2vr_b(zp);
                        weight_16_epi8 = __lasx_xvsub_b(weight_16_epi8, zero_point);
                    } else {
                        const __m256i zero_point = __lasx_xvrepli_b(0x08);
                        weight_16_epi8 = __lasx_xvsub_b(weight_16_epi8, zero_point);
                    }
                    weight_16_epi16[col_] = __lasx_xvexth_h_b(weight_16_epi8);
                    scale_8_ps[col_] = (__m256)__lasx_xvldrepl_w((void*)(scale_ptr + col_ * BlockCountK), 0);
                } else {
                    weight_16_epi16[col_] = __lasx_xvldi(0);
                    scale_8_ps[col_] = (__m256)__lasx_xvldi(0);
                }
            });
            for (int i_of_2 = 0; i_of_2 < 2; i_of_2++) {
                __m256 weight_8_ps[8];
                for (size_t col_ = 0; col_ < 8; col_++) {
                    if ((int)col_ < cols) {
                        if (i_of_2 == 0) {
                            __m256i weight_i_8_epi32 = __lasx_xvexth_w_h(__lasx_xvpermi_d(weight_16_epi16[col_], 0x72));
                            weight_8_ps[col_] = __lasx_xvfmul_s(__lasx_xvffint_s_w(weight_i_8_epi32), scale_8_ps[col_]);
                        } else {
                            __m256i weight_i_8_epi32 = __lasx_xvexth_w_h(__lasx_xvpermi_d(weight_16_epi16[col_], 0xD8));
                            weight_8_ps[col_] = __lasx_xvfmul_s(__lasx_xvffint_s_w(weight_i_8_epi32), scale_8_ps[col_]);
                        }
                    } else {
                        weight_8_ps[col_] = (__m256)__lasx_xvldi(0);
                    }
                }
                // transpose and store
                __m256 a0 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[1], (__m256i)weight_8_ps[0], 0x44);  // a1, a2, b1, b2, a5, a6, b5, b6
                __m256 a1 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[1], (__m256i)weight_8_ps[0], 0xEE);  // a3, a4, b3, b4, a7, a8, b7, b8
                __m256 a2 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[3], (__m256i)weight_8_ps[2], 0x44);  // c1, c2, d1, d2, c5, c6, d5, d6
                __m256 a3 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[3], (__m256i)weight_8_ps[2], 0xEE);  // c3, c4, d3, d4, c7, c8, d7, d8
                __m256 a4 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[5], (__m256i)weight_8_ps[4], 0x44);  // e1, e2, f1, f2, e5, e6, f5, f6
                __m256 a5 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[5], (__m256i)weight_8_ps[4], 0xEE);  // e3, e4, f3, f4, e7, e8, f7, f8
                __m256 a6 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[7], (__m256i)weight_8_ps[6], 0x44);  // g1, g2, h1, h2, g5, g6, h5, h6
                __m256 a7 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[7], (__m256i)weight_8_ps[6], 0xEE);  // g3, g4, h3, h4, g7, g8, h7, h8

                __m256 b0 = (__m256)__lasx_xvpermi_w((__m256i)a2, (__m256i)a0, 0x88);  // a1, b1, c1, d1, a5, b5, c5, d5
                __m256 b1 = (__m256)__lasx_xvpermi_w((__m256i)a2, (__m256i)a0, 0xDD);  // a2, b2, c2, d2, a6, b6, c6, d6
                __m256 b2 = (__m256)__lasx_xvpermi_w((__m256i)a3, (__m256i)a1, 0x88);  // a3, b3, c3, d3, a7, b7, c7, d7
                __m256 b3 = (__m256)__lasx_xvpermi_w((__m256i)a3, (__m256i)a1, 0xDD);  // a4, b4, c4, d4, a8, b8, c8, d8
                __m256 b4 = (__m256)__lasx_xvpermi_w((__m256i)a6, (__m256i)a4, 0x88);  // e1, f1, g1, h1, e5, f5, g5, h5
                __m256 b5 = (__m256)__lasx_xvpermi_w((__m256i)a6, (__m256i)a4, 0xDD);  // e2, f2, g2, h2, e6, f6, g6, h6
                __m256 b6 = (__m256)__lasx_xvpermi_w((__m256i)a7, (__m256i)a5, 0x88);  // e3, f3, g3, h3, e7, f7, g7, h7
                __m256 b7 = (__m256)__lasx_xvpermi_w((__m256i)a7, (__m256i)a5, 0xDD);  // e4, f4, g4, h4, e8, f8, g8, h8

                // next i_of_2th row
                const size_t ij_offset_in_k = i_of_2 * 8 * GemmFloatKernelWidth16;
                __m256 weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b0, (__m256i)b4, 0x02);  // a1, b1, c1, d1, e1, f1, g1, h1
                __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 0 * GemmFloatKernelWidth16, 0);
                weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b1, (__m256i)b5, 0x02);  // a2, b2, c2, d2, e2, f2, g2, h2
                __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 1 * GemmFloatKernelWidth16, 0);
                weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b2, (__m256i)b6, 0x02);  // a3, b3, c3, d3, e3, f3, g3, h3
                __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 2 * GemmFloatKernelWidth16, 0);
                weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b3, (__m256i)b7, 0x02);  // a4, b4, c4, d4, e4, f4, g4, h4
                __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 3 * GemmFloatKernelWidth16, 0);
                weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b0, (__m256i)b4, 0x13);  // a5, b5, c5, d5, e5, f5, g5, h5
                __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 4 * GemmFloatKernelWidth16, 0);
                weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b1, (__m256i)b5, 0x13);  // a6, b6, c6, d6, e6, f6, g6, h6
                __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 5 * GemmFloatKernelWidth16, 0);
                weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b2, (__m256i)b6, 0x13);  // a7, b7, c7, d7, e7, f7, g7, h7
                __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 6 * GemmFloatKernelWidth16, 0);
                weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b3, (__m256i)b7, 0x13);  // a8, b8, c8, d8, e8, f8, g8, h8
                __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 7 * GemmFloatKernelWidth16, 0);
            }
        }
    }
}

template <bool IsBlkLen64Layout>
MLAS_FORCEINLINE void
Q4BitBlkDequantBForSgemmBlkLen32AndMore_CompFp32_lasx(
    const size_t BlkLen,
    float* FpData,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    const size_t CountN,
    const size_t CountK,
    const size_t BlockCountK
)
{
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols8 = 8;                   // process NCols8 columns of QuantB at a time
    constexpr size_t GemmFloatKernelWidth16 = 16;  // mlas GemmFloatKernel requires B with width 16
    constexpr size_t SubblkLen32 = 32;             // process SubblkLen32 rows of QuantB at a time

    const size_t blk_data_size_in_bytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen);
    const size_t subblk_data_size_in_bytes = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, SubblkLen32);
    const size_t b_data_col_stride_in_bytes = BlockCountK * blk_data_size_in_bytes;
    // TODO: constexpr use temaplte parameter
    /*constexpr*/ const bool HasZeroPoint = QuantBZeroPoint != nullptr;
    const size_t zp_col_stride_in_bytes = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);

    [[maybe_unused]] int count_half_4 = 0;

    for (size_t col = 0; col < CountN; col += NCols8) {
        // TODO: handle last tile with cols < NCols8
        const size_t cols = std::min(NCols8, CountN - col);
        for (size_t k = 0; k < BlockCountK; k++) {
            // count # of tiles plus blks of the current tile from top
            const size_t tile_count = col / GemmFloatKernelWidth16;
            float* dst_ptr = FpData + (tile_count * CountK + k * BlkLen) * GemmFloatKernelWidth16;
            if (col % GemmFloatKernelWidth16 >= NCols8) {
                // for the second half to 16 width tile
                dst_ptr += NCols8;
            }
            const std::byte* b_data_ptr = QuantBData + col * b_data_col_stride_in_bytes + k * blk_data_size_in_bytes;
            const float* scale_ptr = QuantBScale + col * BlockCountK + k;
            const std::byte* zp_ptr = QuantBZeroPoint + col * zp_col_stride_in_bytes + k / 2;
            bool is_lower = (k % 2) == 0;

            for (size_t subblk = 0; subblk < BlkLen / SubblkLen32; subblk++) {
                __m256i weight_32_epi8[NCols8];
                __m256 scale_8_ps[NCols8];
                if constexpr (IsBlkLen64Layout) {
                    count_half_4 = 4 * (subblk % 2);
                }
                UnrolledLoop<NCols8>([&](size_t col_) {
                    if (col_ < cols) {
                        if constexpr (IsBlkLen64Layout) {
                            // dst: | v0  v32 | v1  v33 | ... | v30 v62 | v31 v63 |
                            // load 64 weights at once, parse to get v0 - v31 if subblk % 2 == 0, otherwise get v32 - v63
                            // at the end of subblk loop, increment b_data_ptr by 2 * subblk_data_size_in_bytes if subblk % 2 == 1
                            // so that all v0-64 of the pack are dequantized.
                            const __m256i bvi = __lasx_xvld(b_data_ptr + col_ * b_data_col_stride_in_bytes, 0);
                            if (!count_half_4)
                                weight_32_epi8[col_] = __lasx_xvandi_b(bvi, 0x0F);
                            else
                                weight_32_epi8[col_] = __lasx_xvsrli_b(bvi, 4);
                        } else {
                            // dst: | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
                            __m256i bvi = __lasx_insert_128_lo(__lasx_xvldi(0), __lsx_vld(b_data_ptr + col_ * b_data_col_stride_in_bytes, 0));
                            __m256i lower = __lasx_xvpermi_d(__lasx_xvandi_b(bvi, 0x0F), 0x36);
                            __m256i upper = __lasx_xvpermi_d(__lasx_xvsrli_b(bvi, 4), 0x36);
                            weight_32_epi8[col_] = __lasx_xvpermi_d(__lasx_xvpermi_w(upper, lower, 0xEE), 0x72);
                        }

                        if (HasZeroPoint) {
                            std::byte zp_packed = *(zp_ptr + col_ * zp_col_stride_in_bytes);
                            uint8_t zp = std::to_integer<int8_t>(is_lower ? (zp_packed & std::byte{0x0F}) : (zp_packed >> 4));
                            weight_32_epi8[col_] = __lasx_xvsub_b(weight_32_epi8[col_], __lasx_xvreplgr2vr_b(static_cast<int>(zp)));
                        } else {
                            const __m256i eight = __lasx_xvrepli_b(8);
                            weight_32_epi8[col_] = __lasx_xvsub_b(weight_32_epi8[col_], eight);
                        }

                        scale_8_ps[col_] = (__m256)__lasx_xvldrepl_w((void*)(scale_ptr + col_ * BlockCountK), 0);
                    } else {
                        weight_32_epi8[col_] = __lasx_xvldi(0);
                        scale_8_ps[col_] = (__m256)__lasx_xvldi(0);
                    }
                });
                for (int i_of_4 = 0; i_of_4 < 4; i_of_4++) {
                    __m256 weight_8_ps[8];
                    for (size_t col_ = 0; col_ < 8; col_++) {
                        if (col_ < cols) {
                            if (i_of_4 == 0) {
                                __m256i weight_i_16_epi16 = __lasx_xvexth_h_b(__lasx_xvpermi_d(weight_32_epi8[col_], 0xE1));
                                __m256i weight_i_j_8_epi32 = __lasx_xvexth_w_h(__lasx_xvpermi_d(weight_i_16_epi16, 0x72));
                                weight_8_ps[col_] = __lasx_xvfmul_s(__lasx_xvffint_s_w(weight_i_j_8_epi32), scale_8_ps[col_]);
                            } else if (i_of_4 == 1) {
                                __m256i weight_i_16_epi16 = __lasx_xvexth_h_b(weight_32_epi8[col_]);
                                __m256i weight_i_j_8_epi32 = __lasx_xvexth_w_h(__lasx_xvpermi_d(weight_i_16_epi16, 0x72));
                                weight_8_ps[col_] = __lasx_xvfmul_s(__lasx_xvffint_s_w(weight_i_j_8_epi32), scale_8_ps[col_]);
                            } else if (i_of_4 == 2) {
                                __m256i weight_i_16_epi16 = __lasx_xvexth_h_b(__lasx_xvpermi_d(weight_32_epi8[col_], 0xD8));
                                __m256i weight_i_j_8_epi32 = __lasx_xvexth_w_h(__lasx_xvpermi_d(weight_i_16_epi16, 0x72));
                                weight_8_ps[col_] = __lasx_xvfmul_s(__lasx_xvffint_s_w(weight_i_j_8_epi32), scale_8_ps[col_]);
                            } else if (i_of_4 == 3) {
                                __m256i weight_i_16_epi16 = __lasx_xvexth_h_b(weight_32_epi8[col_]);
                                __m256i weight_i_j_8_epi32 = __lasx_xvexth_w_h(__lasx_xvpermi_d(weight_i_16_epi16, 0xD8));
                                weight_8_ps[col_] = __lasx_xvfmul_s(__lasx_xvffint_s_w(weight_i_j_8_epi32), scale_8_ps[col_]);
                            }
                        } else {
                            weight_8_ps[col_] = (__m256)__lasx_xvldi(0);
                        }
                    }
                    // transpose and store
                    __m256 a0 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[1], (__m256i)weight_8_ps[0], 0x44);  // a1, a2, b1, b2, a5, a6, b5, b6
                    __m256 a1 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[1], (__m256i)weight_8_ps[0], 0xEE);  // a3, a4, b3, b4, a7, a8, b7, b8
                    __m256 a2 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[3], (__m256i)weight_8_ps[2], 0x44);  // c1, c2, d1, d2, c5, c6, d5, d6
                    __m256 a3 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[3], (__m256i)weight_8_ps[2], 0xEE);  // c3, c4, d3, d4, c7, c8, d7, d8
                    __m256 a4 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[5], (__m256i)weight_8_ps[4], 0x44);  // e1, e2, f1, f2, e5, e6, f5, f6
                    __m256 a5 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[5], (__m256i)weight_8_ps[4], 0xEE);  // e3, e4, f3, f4, e7, e8, f7, f8
                    __m256 a6 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[7], (__m256i)weight_8_ps[6], 0x44);  // g1, g2, h1, h2, g5, g6, h5, h6
                    __m256 a7 = (__m256)__lasx_xvpermi_w((__m256i)weight_8_ps[7], (__m256i)weight_8_ps[6], 0xEE);  // g3, g4, h3, h4, g7, g8, h7, h8

                    __m256 b0 = (__m256)__lasx_xvpermi_w((__m256i)a2, (__m256i)a0, 0x88);  // a1, b1, c1, d1, a5, b5, c5, d5
                    __m256 b1 = (__m256)__lasx_xvpermi_w((__m256i)a2, (__m256i)a0, 0xDD);  // a2, b2, c2, d2, a6, b6, c6, d6
                    __m256 b2 = (__m256)__lasx_xvpermi_w((__m256i)a3, (__m256i)a1, 0x88);  // a3, b3, c3, d3, a7, b7, c7, d7
                    __m256 b3 = (__m256)__lasx_xvpermi_w((__m256i)a3, (__m256i)a1, 0xDD);  // a4, b4, c4, d4, a8, b8, c8, d8
                    __m256 b4 = (__m256)__lasx_xvpermi_w((__m256i)a6, (__m256i)a4, 0x88);  // e1, f1, g1, h1, e5, f5, g5, h5
                    __m256 b5 = (__m256)__lasx_xvpermi_w((__m256i)a6, (__m256i)a4, 0xDD);  // e2, f2, g2, h2, e6, f6, g6, h6
                    __m256 b6 = (__m256)__lasx_xvpermi_w((__m256i)a7, (__m256i)a5, 0x88);  // e3, f3, g3, h3, e7, f7, g7, h7
                    __m256 b7 = (__m256)__lasx_xvpermi_w((__m256i)a7, (__m256i)a5, 0xDD);  // e4, f4, g4, h4, e8, f8, g8, h8

                    // next i_of_2th row
                    const size_t ij_offset_in_k = i_of_4 * 8 * GemmFloatKernelWidth16;
                    __m256 weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b0, (__m256i)b4, 0x02);  // a1, b1, c1, d1, e1, f1, g1, h1
                    __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 0 * GemmFloatKernelWidth16, 0);
                    weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b1, (__m256i)b5, 0x02);  // a2, b2, c2, d2, e2, f2, g2, h2
                    __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 1 * GemmFloatKernelWidth16, 0);
                    weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b2, (__m256i)b6, 0x02);  // a3, b3, c3, d3, e3, f3, g3, h3
                    __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 2 * GemmFloatKernelWidth16, 0);
                    weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b3, (__m256i)b7, 0x02);  // a4, b4, c4, d4, e4, f4, g4, h4
                    __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 3 * GemmFloatKernelWidth16, 0);
                    weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b0, (__m256i)b4, 0x13);  // a5, b5, c5, d5, e5, f5, g5, h5
                    __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 4 * GemmFloatKernelWidth16, 0);
                    weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b1, (__m256i)b5, 0x13);  // a6, b6, c6, d6, e6, f6, g6, h6
                    __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 5 * GemmFloatKernelWidth16, 0);
                    weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b2, (__m256i)b6, 0x13);  // a7, b7, c7, d7, e7, f7, g7, h7
                    __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 6 * GemmFloatKernelWidth16, 0);
                    weight_transposed_8_ps = (__m256)__lasx_xvpermi_q((__m256i)b3, (__m256i)b7, 0x13);  // a8, b8, c8, d8, e8, f8, g8, h8
                    __lasx_xvst(weight_transposed_8_ps, dst_ptr + ij_offset_in_k + 7 * GemmFloatKernelWidth16, 0);
                }
                dst_ptr += SubblkLen32 * GemmFloatKernelWidth16;
                if constexpr (IsBlkLen64Layout) {
                    b_data_ptr += (subblk % 2) * 2 * subblk_data_size_in_bytes;
                } else {
                    b_data_ptr += subblk_data_size_in_bytes;
                }
            }  // subblk
        }
    }
}

void
Q4BitBlkDequantBForSgemm_CompFp32_lasx(
    const size_t BlkLen,
    float* FpData,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    const size_t CountN,
    const size_t CountK,
    const size_t BlockStrideQuantB
)
{
    if (BlkLen == 16) {
        Q4BitBlkDequantBForSgemmBlkLen16_CompFp32_lasx(
            FpData, QuantBData, QuantBScale, QuantBZeroPoint, CountN, CountK, BlockStrideQuantB
        );
    } else if (BlkLen == 32) {
        Q4BitBlkDequantBForSgemmBlkLen32AndMore_CompFp32_lasx<false>(
            BlkLen, FpData, QuantBData, QuantBScale, QuantBZeroPoint, CountN, CountK, BlockStrideQuantB
        );
    } else {
        Q4BitBlkDequantBForSgemmBlkLen32AndMore_CompFp32_lasx<true>(
            BlkLen, FpData, QuantBData, QuantBScale, QuantBZeroPoint, CountN, CountK, BlockStrideQuantB
        );
    }
}

MLAS_FORCEINLINE
void
SQ4BitGemmKernel_CompInt8_lasx(
    const size_t BlkLen,
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc
)
{
    if (BlkLen == 16) {
        MlasQ4Int8GemmKernelBlkLen16Lasx(
            QuantA,
            QuantAScale,
            QuantBData,
            QuantBScale,
            C,
            CountM,
            CountN,
            CountK,
            BlockCountK,
            Bias,
            ldc
        );
    } else if (BlkLen == 32) {
        MlasQ4Int8GemmKernelBlkLen32Lasx(
              QuantA,
              QuantAScale,
              QuantBData,
              QuantBScale,
              C,
              CountM,
              CountN,
              CountK,
              BlockCountK,
              Bias,
              ldc
        );
    } else {
        MlasQ4Int8GemmKernelBlkLen64Lasx(
            BlkLen,
            QuantA,
            QuantAScale,
            QuantBData,
            QuantBScale,
            C,
            CountM,
            CountN,
            BlockCountK,
            Bias,
            ldc
        );
    }
}

MLAS_FORCEINLINE
void
SQ4BitGemmM1Kernel_CompInt8_lasx(
    size_t BlkLen,
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountN,
    size_t /*CountK*/,
    size_t BlockStrideQuantB,
    const float* Bias
)
{
    // BlkLen < 32 is not implemented here. Callers must route it to the general
    // (block sum based) kernel instead, otherwise C would be left uninitialized.
    assert(BlkLen >= 32);

    if (QuantBZeroPoint) {
        if (BlkLen == 32) {
            MlasQ4Int8GemmM1KernelBlkLen32Lasx<true>(
                QuantA,
                QuantAScale,
                QuantBData,
                QuantBScale,
                QuantBZeroPoint,
                C,
                CountN,
                BlockStrideQuantB,
                Bias
            );
        } else {
            MlasQ4Int8GemmKernelBlkLen64Lasx<true>(
                BlkLen,
                QuantA,
                QuantAScale,
                QuantBData,
                QuantBScale,
                QuantBZeroPoint,
                C,
                CountN,
                BlockStrideQuantB,
                Bias
            );
        }
    } else {
        if (BlkLen == 32) {
            MlasQ4Int8GemmM1KernelBlkLen32Lasx<false>(
                QuantA,
                QuantAScale,
                QuantBData,
                QuantBScale,
                QuantBZeroPoint,
                C,
                CountN,
                BlockStrideQuantB,
                Bias
            );
        } else {
            MlasQ4Int8GemmKernelBlkLen64Lasx<false>(
                BlkLen,
                QuantA,
                QuantAScale,
                QuantBData,
                QuantBScale,
                QuantBZeroPoint,
                C,
                CountN,
                BlockStrideQuantB,
                Bias
            );
        }
    }
}

MLAS_FORCEINLINE
size_t
SQ4BitGemmKernel_BlkSum_CompInt8_lasx(
    const size_t BlkLen,
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc,
    const float* ABlockSum,
    const float* QuantBBlkSum
)
{
    if (BlkLen >= 32 && CountM == 1) {
        SQ4BitGemmM1Kernel_CompInt8_lasx(BlkLen, QuantA, QuantAScale, QuantBData, QuantBScale, QuantBZeroPoint, C, CountN, CountK, BlockCountK, Bias);
        return CountM;
    }

    SQ4BitGemmKernel_CompInt8_lasx(
        BlkLen,
        QuantA,
        QuantAScale,
        QuantBData,
        QuantBScale,
        C,
        CountM,
        CountN,
        CountK,
        BlockCountK,
        Bias,
        ldc
    );
    float* c_blk = C;
    const float* b_blk_sum = QuantBBlkSum;

    size_t RowsRemaining = CountM;
    const float* a_blksum_row = ABlockSum;
    while (RowsRemaining > 0) {
#if !defined(FORCE_GENERIC_ALGORITHMS)
        auto RowsHandled = GetMlasPlatform().GemmFloatKernel(
            a_blksum_row, b_blk_sum, c_blk, BlockCountK, RowsRemaining, CountN, BlockCountK, ldc, 1.f, false
        );
#else
        auto RowsHandled = MlasSgemmKernelAdd(a_blksum_row, b_blk_sum, c_blk, BlockCountK, RowsRemaining, CountN, BlockCountK, ldc, 1.f);
#endif

        c_blk += ldc * RowsHandled;
        a_blksum_row += BlockCountK * RowsHandled;
        RowsRemaining -= RowsHandled;
    }
    return CountM;
}

MLAS_FORCEINLINE
size_t
SQ8BitGemmKernel_BlkSum_CompInt8_lasx(
    const size_t BlkLen,
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* /*QuantBZeroPoint*/,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc,
    const float* ABlockSum,
    const float* QuantBBlkSum,
    const float* /*QuantBBlkSum2*/
)
{
    if (BlkLen == 16) {
        MlasQ8Int8GemmKernelBlkLen16Lasx(
            QuantA,
            QuantAScale,
            QuantBData,
            QuantBScale,
            C,
            CountM,
            CountN,
            CountK,
            BlockCountK,
            Bias,
            ldc
        );
    } else if (BlkLen == 32) {
        MlasQ8Int8GemmKernelBlkLen32Lasx(
              QuantA,
              QuantAScale,
              QuantBData,
              QuantBScale,
              C,
              CountM,
              CountN,
              CountK,
              BlockCountK,
              Bias,
              ldc
        );
    } else {
        MlasQ8Int8GemmKernelBlkLen64Lasx(
            BlkLen,
            QuantA,
            QuantAScale,
            QuantBData,
            QuantBScale,
            C,
            CountM,
            CountN,
            BlockCountK,
            Bias,
            ldc
        );
    }

    float* c_blk = C;
    const float* b_blk_sum = QuantBBlkSum;

    size_t RowsRemaining = CountM;
    const float* a_blksum_row = ABlockSum;
    while (RowsRemaining > 0) {
#if !defined(FORCE_GENERIC_ALGORITHMS)
        auto RowsHandled = GetMlasPlatform().GemmFloatKernel(
            a_blksum_row, b_blk_sum, c_blk, BlockCountK, RowsRemaining, CountN, BlockCountK, ldc, 1.f, false
        );
#else
        auto RowsHandled = MlasSgemmKernelAdd(a_blksum_row, b_blk_sum, c_blk, BlockCountK, RowsRemaining, CountN, BlockCountK, ldc, 1.f);
#endif

        c_blk += ldc * RowsHandled;
        a_blksum_row += BlockCountK * RowsHandled;
        RowsRemaining -= RowsHandled;
    }
    return CountM;
}


template <size_t NCols, bool HasZeroPoint>
MLAS_FORCEINLINE void
ComputeDotProducts_BlkLen16_CompFp32_lasx(
    size_t BlkLen,
    const float* ARowPtr,
    const std::byte* QuantBDataColPtr,
    const float* QuantBScaleColPtr,
    const std::byte* QuantBZeroPointColPtr,
    float* sum_ptr,
    size_t CountK,
    size_t StrideQuantBData,
    size_t StrideQuantBScale,
    size_t StrideQuantBZeroPoint,
    const float* bias_ptr
)
{
    if constexpr (!HasZeroPoint) {
        // Suppress unused variable warnings
        (void)QuantBZeroPointColPtr;
        (void)StrideQuantBZeroPoint;
    }

    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t SubBlkLen16 = 16;
    constexpr size_t SubBlkStep8 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, SubBlkLen16);
    static_assert(SubBlkStep8 == 8);  // 16 * 4 / 8

    __m256 acc[NCols];
    UnrolledLoop<NCols>([&](size_t i) {
        acc[i] = (__m256)__lasx_xvldi(0);
    });

    const std::byte* b_blk_data_ptr = QuantBDataColPtr;
    const float* s = QuantBScaleColPtr;

    [[maybe_unused]] size_t QuantBZeroPointIdx = 0;  // track half byte increments with this index instead of a pointer
    // only used if HasZeroPoint == true

    for (size_t k = 0; k < CountK; k += BlkLen) {
        size_t ck = std::min(CountK - k, BlkLen);

        float scale_v[NCols];
        UnrolledLoop<NCols>([&](size_t i) {
            scale_v[i] = *(s + StrideQuantBScale * i);
        });

        std::byte* b_blk_data_col_ptr[NCols];
        UnrolledLoop<NCols>([&](size_t i) {
            b_blk_data_col_ptr[i] = (std::byte*)(b_blk_data_ptr + StrideQuantBData * i);
        });

        [[maybe_unused]] uint8_t offset[NCols];
        // not ready for "Manual conversion to float" in neon yet. following neon to unpack to uint8_t.
        if constexpr (HasZeroPoint) {
            UnrolledLoop<NCols>([&](size_t i) {
                const std::byte zp_packed =
                    QuantBZeroPointColPtr[i * StrideQuantBZeroPoint + QuantBZeroPointIdx / 2];
                const std::byte zp = ((QuantBZeroPointIdx & 1) == 1)
                                         ? (zp_packed >> 4)
                                         : (zp_packed & std::byte{0x0F});
                offset[i] = std::to_integer<uint8_t>(zp);
            });
        }

        for (size_t kk = 0; kk < ck; kk += SubBlkLen16) {
            int kklen = std::min((int)SubBlkLen16, (int)(ck - kk));

            // Load A row vectors
            int n_to_read = std::min(kklen, 8);
            __m256 av_lo = load_float_n_lasx(ARowPtr + k + kk, n_to_read);
            n_to_read = std::min(kklen - 8, 8);
            __m256 av_hi = load_float_n_lasx(ARowPtr + k + kk + 8, n_to_read);

            UnrolledLoop<NCols>([&](size_t i) {

                // SubBlkLen = 16: | v0 v8 | v1 v9 | v2 vA | v3 vB | v4 vC | v5 vD | v6 vE | v7 vF |
                // SubBlkLen = 32: | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
                // Load B col vectors. get SubBlkLen(16) 4 bits quantized features from each column
                /*
                low->high
                | 0   0 | 0   0 | 0   0 | 0   0 | 0   0 | 0   0 | 0   0 | 0   0 | x 3
                | v0 v8 | v1 v9 | v2 vA | v3 vB | v4 vC | v5 vD | v6 vE | v7 vF | 24-31
                */
                const __m256i bvi4 = __lasx_xvinsve0_d(__lasx_xvldi(0), __lasx_xvldrepl_d(b_blk_data_col_ptr[i], 0), 3);
                b_blk_data_col_ptr[i] += SubBlkStep8;

                __m256i lower = __lasx_xvandi_b(bvi4, 0x0F);
                __m256i upper = __lasx_xvsrli_b(bvi4, 4);
                __m256i packb = __lasx_xvpermi_d(__lasx_xvpackod_d(upper, lower), 0xD8);

                // Subtract zero-point from the integers
                if constexpr (HasZeroPoint) {
                    // Subtract zero-point from the integers
                    const __m256i zp = __lasx_xvldrepl_b((void*)&offset[i], 0);
                    packb = __lasx_xvsub_b(packb, zp);
                } else {
                    // Subtract 8 from the integers
                    const __m256i zp = __lasx_xvrepli_b(0x08);
                    packb = __lasx_xvsub_b(packb, zp);
                }

                // Convert to 16 epi16 to 16 float32
                const __m256i bv_epi16 = __lasx_xvexth_h_b(packb);
                __m256 bvf_lo = __lasx_xvffint_s_w(__lasx_xvexth_w_h(__lasx_xvpermi_d(bv_epi16, 0x72)));
                __m256 bvf_hi = __lasx_xvffint_s_w(__lasx_xvexth_w_h(__lasx_xvpermi_d(bv_epi16, 0xD8)));

                // multiply by scale
                __m256 scale_ps = (__m256)__lasx_xvldrepl_w((void*)&scale_v[i], 0);
                bvf_lo = __lasx_xvfmul_s(bvf_lo, scale_ps);
                bvf_hi = __lasx_xvfmul_s(bvf_hi, scale_ps);

                // c[m,n] += a[m,k] * b[k,n]
                acc[i] = __lasx_xvfmadd_s(bvf_lo, av_lo, acc[i]);
                acc[i] = __lasx_xvfmadd_s(bvf_hi, av_hi, acc[i]);
            });
        }  // kk

        b_blk_data_ptr += MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen);
        s++;

        if constexpr (HasZeroPoint) {
            QuantBZeroPointIdx += 1;
        }
    }  // k

    if constexpr (NCols == 4) {
        __m128 acc_x = FoldAccumulators(acc[0], acc[1], acc[2], acc[3]);
        if (bias_ptr != nullptr) {
            acc_x = __lsx_vfadd_s(acc_x, (__m128)__lsx_vld(bias_ptr, 0));
        }
        __lsx_vst(acc_x, sum_ptr, 0);
    } else {
        UnrolledLoop<NCols>([&](size_t i) {
            float sum = hsum_float_8(acc[i]);
            float bias_tmp = bias_ptr == nullptr ? 0.0f : bias_ptr[i];
            sum_ptr[i] = sum + bias_tmp;
        });
    }
}

// TODO: flow MlasQ4GemmKernelBlkLen16Avx512f to improve perf
template <bool HasZeroPoint>
void
SQ4BitGemmM1Kernel_BlkLen16_CompFp32_lasx(
    const float* A,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountN,
    size_t CountK,
    size_t BlockStrideQuantB,
    const float* Bias
)
{
    constexpr size_t BlkLen16 = 16;
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;

    const float* ARowPtr = A;
    float* CRowPtr = C;

    const size_t BlockCountK = BlockStrideQuantB;

    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen16);
    const size_t StrideQuantBScale = BlockCountK;
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);

    const float* BiasPtr = Bias;

    const std::byte* QuantBDataColPtr = QuantBData;
    const float* QuantBScaleColPtr = QuantBScale;
    const std::byte* QuantBZeroPointColPtr = QuantBZeroPoint;

    float* SumPtr = CRowPtr;

    int64_t nblk = static_cast<int64_t>(CountN) - NCols4;

    while (nblk >= 0) {
        ComputeDotProducts_BlkLen16_CompFp32_lasx<NCols4, HasZeroPoint>(
            BlkLen16,
            ARowPtr, QuantBDataColPtr, QuantBScaleColPtr, QuantBZeroPointColPtr, SumPtr, CountK,
            StrideQuantBData, StrideQuantBScale, StrideQuantBZeroPoint,
            BiasPtr
        );

        // move to next `NCols` columns

        QuantBDataColPtr += NCols4 * StrideQuantBData;
        QuantBScaleColPtr += NCols4 * StrideQuantBScale;
        if constexpr (HasZeroPoint) {
            QuantBZeroPointColPtr += NCols4 * StrideQuantBZeroPoint;
        }

        BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
        SumPtr += NCols4;

        nblk -= NCols4;
    }

    // left over columns less than `NCols`?
    nblk += NCols4;
    for (int64_t n = 0; n < nblk; ++n) {
        ComputeDotProducts_BlkLen16_CompFp32_lasx<1, HasZeroPoint>(
            BlkLen16,
            ARowPtr, QuantBDataColPtr, QuantBScaleColPtr, QuantBZeroPointColPtr, SumPtr, CountK,
            StrideQuantBData, StrideQuantBScale, StrideQuantBZeroPoint,
            BiasPtr
        );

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

// TODO: flow MlasQ4GemmKernelBlkLen32PlusAvx512f to improve perf
template <size_t NCols, bool HasZeroPoint, bool IsBlkLen64Layout>
MLAS_FORCEINLINE void
ComputeDotProducts_BlkLen32Plus_CompFp32_lasx(
    size_t BlkLen,
    const float* ARowPtr,
    const std::byte* QuantBDataColPtr,
    const float* QuantBScaleColPtr,
    const std::byte* QuantBZeroPointColPtr,
    float* sum_ptr,
    size_t CountK,
    size_t StrideQuantBData,
    size_t StrideQuantBScale,
    size_t StrideQuantBZeroPoint,
    const float* bias_ptr
)
{
    if constexpr (!HasZeroPoint) {
        // Suppress unused variable warnings
        (void)QuantBZeroPointColPtr;
        (void)StrideQuantBZeroPoint;
    }

    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t SubBlkLen32 = 32;
    constexpr size_t SubBlkStep16 = MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, SubBlkLen32);
    static_assert(SubBlkStep16 == 16);  // 32 * 4 / 8

    __m256 acc[NCols];
    UnrolledLoop<NCols>([&](size_t i) {
        acc[i] = (__m256)__lasx_xvldi(0);
    });

    const std::byte* b_blk_data_ptr = QuantBDataColPtr;
    const float* s = QuantBScaleColPtr;

    [[maybe_unused]] size_t QuantBZeroPointIdx = 0;  // track half byte increments with this index instead of a pointer
    [[maybe_unused]] int count_half_4 = 0;
    // only used if HasZeroPoint == true

    for (size_t k = 0; k < CountK; k += BlkLen) {
        size_t ck = std::min(CountK - k, BlkLen);

        float scale_v[NCols];
        UnrolledLoop<NCols>([&](size_t i) {
            scale_v[i] = *(s + StrideQuantBScale * i);
        });

        std::byte* b_blk_data_col_ptr[NCols];
        UnrolledLoop<NCols>([&](size_t i) {
            b_blk_data_col_ptr[i] = (std::byte*)(b_blk_data_ptr + StrideQuantBData * i);
        });

        [[maybe_unused]] uint8_t offset[NCols];
        // not ready for "Manual conversion to float" in neon yet.
        if constexpr (HasZeroPoint) {
            UnrolledLoop<NCols>([&](size_t i) {
                const std::byte zp_packed =
                    QuantBZeroPointColPtr[i * StrideQuantBZeroPoint + QuantBZeroPointIdx / 2];
                const std::byte zp = ((QuantBZeroPointIdx & 1) == 1)
                                         ? (zp_packed >> 4)
                                         : (zp_packed & std::byte{0x0F});
                offset[i] = std::to_integer<uint8_t>(zp);
            });
        }

        for (size_t kk = 0; kk < ck; kk += SubBlkLen32) {
            int kklen = std::min((int)SubBlkLen32, (int)(ck - kk));

            // Load 4 float8 from A
            int n_to_read = std::min(kklen, 8);
            __m256 av0_8_ps = load_float_n_lasx(ARowPtr + k + kk, n_to_read);

            n_to_read = std::min(kklen - 8, 8);
            __m256 av1_8_ps = load_float_n_lasx(ARowPtr + k + kk + 8, n_to_read);

            n_to_read = std::min(kklen - 16, 8);
            __m256 av2_8_ps = load_float_n_lasx(ARowPtr + k + kk + 16, n_to_read);

            n_to_read = std::min(kklen - 24, 8);
            __m256 av3_8_ps = load_float_n_lasx(ARowPtr + k + kk + 24, n_to_read);

            if constexpr (IsBlkLen64Layout) {
                count_half_4 = 4 * (int)((kk % (2 * SubBlkLen32)) / SubBlkLen32);
            }
            UnrolledLoop<NCols>([&](size_t i) {
                // Load B col vectors. get SubBlkLen32 4b quantized weights from each column
                __m256i bv_32_epi8;
                if constexpr (IsBlkLen64Layout) {
                    // dst: | v0  v32 | v1  v33 | ... | v30 v62 | v31 v63 |
                    // load 64 weights at once, parse to get v0 - v31 if subblk % 2 == 0, otherwise get v32 - v63
                    // increment b_data_ptr by 2 * SubBlkStep16 if kk % (2 * SubBlkLen32) == 1
                    // so that all v0-63 of the pack are processed.
                    const __m256i bvi4 = __lasx_xvld(b_blk_data_col_ptr[i], 0);
                    if (!count_half_4)
                        bv_32_epi8 = __lasx_xvandi_b(bvi4, 0x0F);
                    else
                        bv_32_epi8 = __lasx_xvsrli_b(bvi4, 4);
                    b_blk_data_col_ptr[i] += count_half_4 / 2 * SubBlkStep16;
                } else {
                    // SubBlkLen = 32: | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
                    __m256i bvi4 = __lasx_insert_128_lo(__lasx_xvldi(0), __lsx_vld(b_blk_data_col_ptr[i], 0));
                    __m256i bv_0_15_tmp = __lasx_xvpermi_d(__lasx_xvandi_b(bvi4, 0x0F), 0x36);
                    __m256i bv_16_31_tmp = __lasx_xvpermi_d(__lasx_xvsrli_b(bvi4, 4), 0x36);
                    bv_32_epi8 = __lasx_xvpermi_d(__lasx_xvpermi_w(bv_16_31_tmp, bv_0_15_tmp, 0xEE), 0x72);
                    b_blk_data_col_ptr[i] += SubBlkStep16;
                }

                // Subtract zero-point from the integers
                if constexpr (HasZeroPoint) {
                    // Subtract zero-point from the integers
                    __m256i zp = __lasx_xvldrepl_b((void*)&offset[i], 0);
                    bv_32_epi8 = __lasx_xvsub_b(bv_32_epi8, zp);
                } else {
                    // Subtract 8 from the integers
                    const __m256i eight = __lasx_xvrepli_b(0x08);
                    bv_32_epi8 = __lasx_xvsub_b(bv_32_epi8, eight);
                }

                // (1)8bit -> 16bit
                __m256i bv_0_15 = __lasx_xvexth_h_b(__lasx_xvpermi_d(bv_32_epi8, 0x72));
                __m256i bv_16_31 = __lasx_xvexth_h_b(__lasx_xvpermi_d(bv_32_epi8, 0xD8));

                // (2)16bit -> int32
                __m256i bv_0_7 = __lasx_xvexth_w_h(__lasx_xvpermi_d(bv_0_15, 0x72));
                __m256i bv_8_15 = __lasx_xvexth_w_h(__lasx_xvpermi_d(bv_0_15, 0xD8));
                __m256i bv_16_23 = __lasx_xvexth_w_h(__lasx_xvpermi_d(bv_16_31, 0x72));
                __m256i bv_24_31 = __lasx_xvexth_w_h(__lasx_xvpermi_d(bv_16_31, 0xD8));

                // (3)int32 -> fp32
                __m256 fbv_0_7 = __lasx_xvffint_s_w(bv_0_7);
                __m256 fbv_8_15 = __lasx_xvffint_s_w(bv_8_15);
                __m256 fbv_16_23 = __lasx_xvffint_s_w(bv_16_23);
                __m256 fbv_24_31 = __lasx_xvffint_s_w(bv_24_31);

                __m256 scale_ps = (__m256)__lasx_xvldrepl_w(&scale_v[i], 0);

                fbv_0_7 = __lasx_xvfmul_s(fbv_0_7, scale_ps);
                fbv_8_15 = __lasx_xvfmul_s(fbv_8_15, scale_ps);
                fbv_16_23 = __lasx_xvfmul_s(fbv_16_23, scale_ps);
                fbv_24_31 = __lasx_xvfmul_s(fbv_24_31, scale_ps);

                acc[i] = __lasx_xvfmadd_s(fbv_0_7, av0_8_ps, acc[i]);
                acc[i] = __lasx_xvfmadd_s(fbv_8_15, av1_8_ps, acc[i]);
                acc[i] = __lasx_xvfmadd_s(fbv_16_23, av2_8_ps, acc[i]);
                acc[i] = __lasx_xvfmadd_s(fbv_24_31, av3_8_ps, acc[i]);
            });
        }  // kk

        b_blk_data_ptr += MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen);
        s++;

        if constexpr (HasZeroPoint) {
            QuantBZeroPointIdx += 1;
        }
    }  // k

    if constexpr (NCols == 4) {
        __m128 acc_x = FoldAccumulators(acc[0], acc[1], acc[2], acc[3]);
        if (bias_ptr != nullptr) {
            acc_x = __lsx_vfadd_s(acc_x, (__m128)__lsx_vld(bias_ptr, 0));
        }
        __lsx_vst(acc_x, sum_ptr, 0);
    } else {
        UnrolledLoop<NCols>([&](size_t i) {
            float sum = hsum_float_8(acc[i]);
            float bias_tmp = bias_ptr == nullptr ? 0.0f : bias_ptr[i];
            sum_ptr[i] = sum + bias_tmp;
        });
    }
}

template <bool HasZeroPoint>
void
SQ4BitGemmM1Kernel_BlkLen32Plus_CompFp32_lasx(
    size_t BlkLen,
    const float* A,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountN,
    size_t CountK,
    size_t BlockStrideQuantB,
    const float* Bias
)
{
    constexpr size_t BlkBitWidth4 = 4;
    constexpr size_t NCols4 = 4;

    const float* ARowPtr = A;
    float* CRowPtr = C;

    const size_t BlockCountK = BlockStrideQuantB;

    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth4, BlkLen);
    const size_t StrideQuantBScale = BlockCountK;
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth4>(BlockCountK);

    const float* BiasPtr = Bias;

    const std::byte* QuantBDataColPtr = QuantBData;
    const float* QuantBScaleColPtr = QuantBScale;
    const std::byte* QuantBZeroPointColPtr = QuantBZeroPoint;

    float* SumPtr = CRowPtr;

    int64_t nblk = static_cast<int64_t>(CountN) - NCols4;
    while (nblk >= 0) {
        if (BlkLen >= 64) {
            ComputeDotProducts_BlkLen32Plus_CompFp32_lasx<NCols4, HasZeroPoint, true>(
                BlkLen,
                ARowPtr, QuantBDataColPtr, QuantBScaleColPtr, QuantBZeroPointColPtr, SumPtr, CountK,
                StrideQuantBData, StrideQuantBScale, StrideQuantBZeroPoint,
                BiasPtr
            );
        } else {
            ComputeDotProducts_BlkLen32Plus_CompFp32_lasx<NCols4, HasZeroPoint, false>(
                BlkLen,
                ARowPtr, QuantBDataColPtr, QuantBScaleColPtr, QuantBZeroPointColPtr, SumPtr, CountK,
                StrideQuantBData, StrideQuantBScale, StrideQuantBZeroPoint,
                BiasPtr
            );
        }

        // move to next `NCols` columns

        QuantBDataColPtr += NCols4 * StrideQuantBData;
        QuantBScaleColPtr += NCols4 * StrideQuantBScale;
        if constexpr (HasZeroPoint) {
            QuantBZeroPointColPtr += NCols4 * StrideQuantBZeroPoint;
        }

        BiasPtr += BiasPtr != nullptr ? NCols4 : 0;
        SumPtr += NCols4;

        nblk -= NCols4;
    }

    // left over columns less than `NCols`?
    nblk += NCols4;
    for (int64_t n = 0; n < nblk; ++n) {
        if (BlkLen >= 64) {
            ComputeDotProducts_BlkLen32Plus_CompFp32_lasx<1, HasZeroPoint, true>(
                BlkLen,
                ARowPtr, QuantBDataColPtr, QuantBScaleColPtr, QuantBZeroPointColPtr, SumPtr, CountK,
                StrideQuantBData, StrideQuantBScale, StrideQuantBZeroPoint,
                BiasPtr
            );
        } else {
            ComputeDotProducts_BlkLen32Plus_CompFp32_lasx<1, HasZeroPoint, false>(
                BlkLen,
                ARowPtr, QuantBDataColPtr, QuantBScaleColPtr, QuantBZeroPointColPtr, SumPtr, CountK,
                StrideQuantBData, StrideQuantBScale, StrideQuantBZeroPoint,
                BiasPtr
            );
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

void
SQ4BitGemmM1Kernel_CompFp32_lasx(
    size_t BlkLen,
    const float* A,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountN,
    size_t CountK,
    size_t BlockStrideQuantB,
    const float* Bias
)
{
    if (BlkLen == 16) {
        if (QuantBZeroPoint != nullptr) {
            SQ4BitGemmM1Kernel_BlkLen16_CompFp32_lasx<true>(
                A,
                QuantBData,
                QuantBScale,
                QuantBZeroPoint,
                C,
                CountN,
                CountK,
                BlockStrideQuantB,
                Bias
            );
        } else {
            SQ4BitGemmM1Kernel_BlkLen16_CompFp32_lasx<false>(
                A,
                QuantBData,
                QuantBScale,
                QuantBZeroPoint,
                C,
                CountN,
                CountK,
                BlockStrideQuantB,
                Bias
            );
        }
    } else {
        if (QuantBZeroPoint != nullptr) {
            SQ4BitGemmM1Kernel_BlkLen32Plus_CompFp32_lasx<true>(
                BlkLen,
                A,
                QuantBData,
                QuantBScale,
                QuantBZeroPoint,
                C,
                CountN,
                CountK,
                BlockStrideQuantB,
                Bias
            );
        } else {
            SQ4BitGemmM1Kernel_BlkLen32Plus_CompFp32_lasx<false>(
                BlkLen,
                A,
                QuantBData,
                QuantBScale,
                QuantBZeroPoint,
                C,
                CountN,
                CountK,
                BlockStrideQuantB,
                Bias
            );
        }
    }
}

void MLASCALL
QuantizeARow_CompInt8_lasx(
    size_t BlkLen,
    const float* A,
    size_t CountK,
    std::byte* QuantA,
    float* QuantAScale,
    float* AScaledBlkSum // scale_k * Sum_blklen(a_i)
)
{
    // port from MlasQ80BlkQuantRow
    assert(BlkLen % 16 == 0);
    const __m256 signBit = (__m256)__lasx_xvldi(-3200);
    int8_t* blob = reinterpret_cast<int8_t*>(QuantA);
    float* scale_ptr = QuantAScale;
    for (size_t k = 0; k < CountK; k += BlkLen) {
        const size_t step = std::min(BlkLen, CountK - k);

        __m256 maxAbs = (__m256)__lasx_xvldi(0);
        for (size_t kk = 0; kk < step; kk += 8) {
            const int klen = std::min(8, (int)(step - kk));

            __m256 v0 = load_float_n_lasx(A + k + kk, klen);

            // Compute max(abs(e)) for the block
            maxAbs = __lasx_xvfmax_s(maxAbs, (__m256)__lasx_xvandn_v((__m256i)signBit, (__m256i)v0));
        }

        const float maxScalar = hmax_float_8(maxAbs);

        // Quantize these floats
        const float scale = maxScalar / 127.f;
        *scale_ptr = scale;
        scale_ptr++;

        const float inverse_scale = (maxScalar != 0.0f) ? 127.f / maxScalar : 0.0f;
        const __m256 mul = lasx_set1_s(inverse_scale);
        __m128i* dst = reinterpret_cast<__m128i*>(blob);

        __m256i sum_16_epi16 = __lasx_xvldi(0);
        for (size_t kk = 0; kk < step; kk += 16) {
            const int klen = std::min(16, (int)(step - kk));

            int n_to_read = std::min(klen, 8);
            __m256 v0 = load_float_n_lasx(A + k + kk, n_to_read);
            v0 = __lasx_xvfmul_s(v0, mul);
            v0 = __lasx_xvfrintrne_s(v0);

            __m256 v1;
            n_to_read = std::min(klen - 8, 8);
            if (n_to_read <= 0) {
                v1 = (__m256)__lasx_xvldi(0);
            } else {
                v1 = load_float_n_lasx(A + k + kk + 8, n_to_read);
                v1 = __lasx_xvfmul_s(v1, mul);
                v1 = __lasx_xvfrintrne_s(v1);
            }

            __m128i i_16_epi8 = convert_2_ps_to_epi8(v0, v1);
            __lsx_vst(i_16_epi8, dst++, 0);

            // accumulate Sum(a_i)
            __m256i i_16_epi16 = __lasx_xvsllwil_h_b(__lasx_xvpermi_d(__lasx_cast_128(i_16_epi8), 0xd8), 0);
            sum_16_epi16 = __lasx_xvsadd_h(__lasx_xvpickev_h(i_16_epi16, sum_16_epi16), __lasx_xvpickod_h(i_16_epi16, sum_16_epi16));
        }
        if (step < BlkLen) {
            memset(blob + step, 0, BlkLen - step);
        }

        const __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(sum_16_epi16, sum_16_epi16);
        *AScaledBlkSum = scale * hsum_8_epi32(sum_8_epi32);
        AScaledBlkSum++;
        blob += BlkLen;
    }
}

// fp16-input twin of QuantizeARow_CompInt8_lasx. Widens each fp16 A element to float
// with F16C and runs the identical quantize + block-sum arithmetic, so the output
// (int8 data, per-block scale, scale * sum(a_i)) is bit-for-bit what the float
// quantizer produces from the same values converted fp16 -> fp32 first. Lets the fp16
// MatMulNBits path quantize A in one pass with no fp32 activation copy.
void MLASCALL
QuantizeARow_CompInt8_Fp16_lasx(
    size_t BlkLen,
    const MLAS_FP16* A,
    size_t CountK,
    std::byte* QuantA,
    float* QuantAScale,
    float* AScaledBlkSum // scale_k * Sum_blklen(a_i)
)
{
    assert(BlkLen % 16 == 0);
    const __m256 signBit = (__m256)__lasx_xvldi(-3200);
    int8_t* blob = reinterpret_cast<int8_t*>(QuantA);
    float* scale_ptr = QuantAScale;
    for (size_t k = 0; k < CountK; k += BlkLen) {
        const size_t step = std::min(BlkLen, CountK - k);

        __m256 maxAbs = (__m256)__lasx_xvldi(0);
        for (size_t kk = 0; kk < step; kk += 8) {
            const int klen = std::min(8, (int)(step - kk));

            __m256 v0 = load_fp16_n_lasx(A + k + kk, klen);

            // Compute max(abs(e)) for the block
            maxAbs = __lasx_xvfmax_s(maxAbs, (__m256)__lasx_xvandn_v((__m256i)signBit, (__m256i)v0));
        }

        const float maxScalar = hmax_float_8(maxAbs);

        // Quantize these floats
        const float scale = maxScalar / 127.f;
        *scale_ptr = scale;
        scale_ptr++;

        const float inverse_scale = (maxScalar != 0.0f) ? 127.f / maxScalar : 0.0f;
        const __m256 mul = lasx_set1_s(inverse_scale);
        __m128i* dst = reinterpret_cast<__m128i*>(blob);

        __m256i sum_16_epi16 = __lasx_xvldi(0);
        for (size_t kk = 0; kk < step; kk += 16) {
            const int klen = std::min(16, (int)(step - kk));

            int n_to_read = std::min(klen, 8);
            __m256 v0 = load_fp16_n_lasx(A + k + kk, n_to_read);
            v0 = __lasx_xvfmul_s(v0, mul);
            v0 = __lasx_xvfrintrne_s(v0);

            __m256 v1;
            n_to_read = std::min(klen - 8, 8);
            if (n_to_read <= 0) {
                v1 = (__m256)__lasx_xvldi(0);
            } else {
                v1 = load_fp16_n_lasx(A + k + kk + 8, n_to_read);
                v1 = __lasx_xvfmul_s(v1, mul);
                v1 = __lasx_xvfrintrne_s(v1);
            }

            __m128i i_16_epi8 = convert_2_ps_to_epi8(v0, v1);
            __lsx_vst(i_16_epi8, dst++, 0);

            // accumulate Sum(a_i)
            __m256i i_16_epi16 = __lasx_xvsllwil_h_b(__lasx_xvpermi_d(__lasx_cast_128(i_16_epi8), 0xd8), 0);
            sum_16_epi16 = __lasx_xvsadd_h(__lasx_xvpickev_h(i_16_epi16, sum_16_epi16), __lasx_xvpickod_h(i_16_epi16, sum_16_epi16));
        }
        if (step < BlkLen) {
            memset(blob + step, 0, BlkLen - step);
        }

        const __m256i sum_8_epi32 = __lasx_xvhaddw_w_h(sum_16_epi16, sum_16_epi16);
        *AScaledBlkSum = scale * hsum_8_epi32(sum_8_epi32);
        AScaledBlkSum++;
        blob += BlkLen;
    }
}

void
SQ4BitGemmPackQuantBDataAndBlkSum(
    size_t N,
    size_t K,
    size_t BlkLen,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE ComputeType,
    const std::byte* QuantBDataBegin,
    const float* QuantBScaleBegin,
    bool HasZeroPoint,
    const std::byte* QuantBZPBegin,
    PackedQuantBDataStruct<float, 4>& PackedQuantB,
    MLAS_THREADPOOL* ThreadPool,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /*BackendKernelSelectorConfig*/
)
{
    assert(BlkLen >= 16 && BlkLen % 16 == 0);

    const size_t BlockCountK = MlasDivRoundup(K, BlkLen);

    // TODO: always use SubBlkLen = 64 in SQNBIT_CompInt8
    size_t SubBlkLen = (BlkLen == 16) ? 16 : (BlkLen == 32 ? 32 : 64);
    if (BlkLen == 32 && ComputeType == SQNBIT_CompInt8) {
        SubBlkLen = 64;
    }
    PackQuantBDataAndBlkSum(N, BlockCountK, BlkLen, SubBlkLen, QuantBDataBegin, QuantBScaleBegin,
        HasZeroPoint, QuantBZPBegin, PackedQuantB, ThreadPool);
}

void
SQ8BitGemmPackQuantBDataAndBlkSum(
    size_t N,
    size_t K,
    size_t BlkLen,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE ComputeType,
    const std::byte* QuantBDataBegin,
    const float* QuantBScaleBegin,
    bool HasZeroPoint,
    const std::byte* QuantBZPBegin,
    PackedQuantBDataStruct<float, 8>& PackedQuantB,
    MLAS_THREADPOOL* ThreadPool,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /*BackendKernelSelectorConfig*/
)
{
    assert(BlkLen >= 16 && BlkLen % 16 == 0);

    const size_t BlockCountK = MlasDivRoundup(K, BlkLen);

    size_t SubBlkLen = (BlkLen == 16) ? 16 : (BlkLen == 32 ? 32 : 64);
    if (ComputeType == SQNBIT_CompInt8) {
        SubBlkLen = 64;
    }
    Q8PackQuantBDataAndBlkSum(N, BlockCountK, BlkLen, SubBlkLen, QuantBDataBegin, QuantBScaleBegin,
        HasZeroPoint, QuantBZPBegin, PackedQuantB, ThreadPool);
}

//
// BlkLen-routing wrapper for the W2 CompInt8 AVX2 dispatch entry.
// Production code reaches this via the MLAS dispatch table; tests
// call it directly via the namespace. Siblings of the AVX-512 variants in
// sqnbitgemm_kernel_avx512.cpp / sqnbitgemm_kernel_avx512vnni.cpp.
// The AVX2-VNNI sibling lives in sqnbitgemm_kernel_lasxvnni.cpp.
//
namespace onnxruntime::mlas::sq2bit_lasx {
size_t MLASCALL
SQ2BitGemmKernel_BlkSum_CompInt8_Lasx_Dispatch(
    size_t BlkLen,
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc,
    const float* ABlockSum,
    const float* QuantBBlkSum)
{
    if (BlkLen == 128) {
        return SQ2BitGemmKernel_BlkSum_CompInt8_BlkLen128_Lasx(
            QuantA, QuantAScale, QuantBData, QuantBScale,
            C, CountM, CountN, BlockCountK, Bias, ldc, ABlockSum, QuantBBlkSum);
    }
    if (BlkLen == 32) {
        return SQ2BitGemmKernel_BlkSum_CompInt8_BlkLen32_Lasx(
            QuantA, QuantAScale, QuantBData, QuantBScale,
            C, CountM, CountN, BlockCountK, Bias, ldc, ABlockSum, QuantBBlkSum);
    }
    return SQ2BitGemmKernel_BlkSum_CompInt8_Lasx(
        BlkLen, QuantA, QuantAScale, QuantBData, QuantBScale, QuantBZeroPoint,
        C, CountM, CountN, CountK, BlockCountK, Bias, ldc, ABlockSum, QuantBBlkSum);
}


// *********************************************************************


//
// Workspace / pack-buffer size for the block-group W2 path. Returns 0 if any
// of the configuration constraints is violated; the caller
// (MlasQNBitGemmPackQuantBDataSize) treats that as "unsupported" and falls
// back to LUT (if opted in and the shape is LUT-eligible) or to the fp32
// dequant + SGEMM path in MatMulNBits::ComputeBUnpacked.
//
// Constraints:
//   * BlkLen ∈ {32, 64, 128}
//   * ComputeType == SQNBIT_CompInt8
//
// K-tail handling: BlockCountK is rounded UP to a multiple of kBlockGroupBlks
// for the storage that the inner K-loop walks (PackedQuantBData,
// PackedQuantBScale). Padding slots hold zeroed weights and scales, so they
// contribute exactly 0 to the dot product. The BlkSum buffer is *physically*
// sized with the padded BlockCountK so its offset within the combined
// workspace is consistent with the caller's PackedQuantBDataStruct layout
// (which uses one BlockCountK value for the whole struct); the SGEMM
// correction step still reads only the logical BlockCountK entries from it.
//
// Storage matches the original W2 layout total bytes when BlockCountK is a
// multiple of 4. When not a multiple of 4, storage grows by at most 3 K-blocks
// per N-col (= up to 48 bytes per col -- negligible at production N values).
//
//   [PackedQuantBData]  N * BlockCountKPadded * kBlkBytes
//   [PackedQuantBScale] N * BlockCountKPadded * sizeof(float)
//   [QuantBBlkSum]      roundup_16(N) * BlockCountKPadded * 16 floats (only
//                       the first BlockCountK entries per N are populated)
//
size_t MLASCALL
Q2BitGemmPackQuantBDataSize_Lasx(
    size_t N,
    size_t K,
    size_t BlkLen,
    bool /* HasZeroPoint */,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE ComputeType,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /* BackendKernelSelectorConfig */
)
{
    if (ComputeType != SQNBIT_CompInt8) {
        return 0;
    }
    if (BlkLen != kBlkLen && BlkLen != kBlkLen128 && BlkLen != kBlkLen32) {
        return 0;
    }
    const size_t BlockCountK = MlasDivRoundup(K, BlkLen);
    if (BlockCountK == 0) {
        return 0;
    }
    const size_t BlockCountKPadded =
        MlasDivRoundup(BlockCountK, kBlockGroupBlks) * kBlockGroupBlks;

    // Per-block packed-data byte count: BlkLen / 4 (= kBlkBytes for BlkLen=64,
    // = kBlkBytes128 for BlkLen=128). Use the runtime BlkLen so the same
    // pack-size helper covers both kernel variants -- the BlkLen=64 storage
    // total when BlkLen=64 is bit-identical to the original computation.
    const size_t BlkBytes = BlkLen / kWeightsPerByte;

    // Use BlockCountKPadded for BlkSum sizing too. The actual SGEMM-correction
    // step only reads LOGICAL BlockCountK entries, but PackedQuantBDataStruct
    // is constructed by the caller with a single BlockCountK value that
    // controls BOTH the packed-B size and the BlkSum offset. If we sized
    // BlkSum at the logical BlockCountK while sizing packed-B at padded,
    // the struct's BlkSum pointer would land inside the packed-B region
    // (because the caller's struct uses one BlockCountK consistently). The
    // extra storage from padding the BlkSum is ~16 floats per N -- trivial.
    size_t PackedQuantBDataSize = N * BlockCountKPadded * BlkBytes;
    const size_t ScaleSize = N * BlockCountKPadded * sizeof(float);
    size_t BlkSumSize = MlasDivRoundup(N, 16) * BlockCountKPadded * 16 * sizeof(float);

    constexpr size_t kPackedQuantBDataAlignment = 64;
    PackedQuantBDataSize += kPackedQuantBDataAlignment - 1;

    constexpr size_t kBlkSumAlignment = MlasQNBitQuantBBlkSumAlignment();
    BlkSumSize += kBlkSumAlignment - 1;

    return PackedQuantBDataSize + ScaleSize + BlkSumSize;
}

//
// Pack quantized B data + scales + per-block sums for the block-group W2 path.
//
// PackedQuantBData layout (block-groups of 4 K-blocks, 64 bytes each):
//   The block-group at logical (n, blk_group=blk/4) lives at byte offset
//   PackedQuantBOffsetBytes_W2(n, blk_group, BlockGroupCountK, NMain).
//   Byte b within the block-group holds 2-bit weight b from each of the 4
//   constituent K-blocks at bit positions {0..1, 2..3, 4..5, 6..7}.
//
// PackedQuantBScale layout: one float per K-block, four floats per block-group,
// addressed by PackedQuantBScaleOffset_W2.
//
// QuantBBlkSum layout: the same width-16 row-major chunked layout used by the
// existing W2 path, so the SGEMM correction step (MlasGemmFloatKernel) can be
// shared verbatim with the existing kernel.
//
// Mirrors the SQ2BitGemmPackQuantBDataAndBlkSum_Scalar prepack 3-call pattern:
// ORT's matmul_nbits.cc invokes this function up to three times (B, scales, ZP).
// We write scales when scales arrive, then re-derive BlkSum whenever either
// scales or zero-points arrive, reading scales from the already-packed buffer.
//

// Forward declaration: BlkLen=128 variant lives further down in this TU.
static void
SQ2BitGemmPackQuantBDataAndBlkSum_BlkLen128_Scalar(
    size_t N, size_t K,
    const std::byte* QuantBDataBegin,
    const float* QuantBScaleBegin,
    const std::byte* QuantBZPBegin,
    PackedQuantBDataStruct<float, 2>& PackedQuantB,
    MLAS_THREADPOOL* ThreadPool);

// Forward declaration: BlkLen=32 variant lives further down in this TU.
static void
SQ2BitGemmPackQuantBDataAndBlkSum_BlkLen32_Scalar(
    size_t N, size_t K,
    const std::byte* QuantBDataBegin,
    const float* QuantBScaleBegin,
    const std::byte* QuantBZPBegin,
    PackedQuantBDataStruct<float, 2>& PackedQuantB,
    MLAS_THREADPOOL* ThreadPool);

void MLASCALL
SQ2BitGemmPackQuantBDataAndBlkSum_Scalar(
    size_t N,
    size_t K,
    size_t BlkLen,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE /* ComputeType */,
    const std::byte* QuantBDataBegin,
    const float* QuantBScaleBegin,
    bool /* HasZeroPoint */,
    const std::byte* QuantBZPBegin,
    PackedQuantBDataStruct<float, 2>& PackedQuantB,
    MLAS_THREADPOOL* ThreadPool,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /* BackendKernelSelectorConfig */
)
{
    // BlkLen=128 dispatches to its own parallel implementation below; the
    // BlkLen=64 path remains exactly as before for full bit-for-bit parity.
    if (BlkLen == kBlkLen128) {
        SQ2BitGemmPackQuantBDataAndBlkSum_BlkLen128_Scalar(
            N, K, QuantBDataBegin, QuantBScaleBegin, QuantBZPBegin,
            PackedQuantB, ThreadPool);
        return;
    }
    if (BlkLen == kBlkLen32) {
        SQ2BitGemmPackQuantBDataAndBlkSum_BlkLen32_Scalar(
            N, K, QuantBDataBegin, QuantBScaleBegin, QuantBZPBegin,
            PackedQuantB, ThreadPool);
        return;
    }
    assert(BlkLen == kBlkLen);
    if (BlkLen != kBlkLen) {
        return;
    }

    const size_t BlockCountK = MlasDivRoundup(K, BlkLen);
    if (BlockCountK == 0) {
        return;
    }

    // Pad BlockCountK up to a multiple of kBlockGroupBlks so the inner K-loop
    // can iterate whole block-groups uniformly. Padding slots store zeroed
    // weights / scales and contribute exactly 0 to the dot product.
    const size_t BlockGroupCountKPadded =
        MlasDivRoundup(BlockCountK, kBlockGroupBlks);
    const size_t BlockCountKPadded = BlockGroupCountKPadded * kBlockGroupBlks;
    const size_t NMain = (N / kNCols4) * kNCols4;

    // Zero source block used when packing a group whose K-range crosses the
    // logical BlockCountK boundary. We point to this static zero buffer in
    // the missing slots so the existing 4-block pack helper does the right
    // thing without any branching inside it.
    static const std::byte kZeroBlock[kBlkBytes] = {};

    // ----- B-data pack -----
    if (QuantBDataBegin != nullptr) {
        std::byte* PackedQuantBData = PackedQuantB.PackedQuantBData;
        const size_t Iterations = N * BlockGroupCountKPadded;
        MlasTrySimpleParallel(
            ThreadPool, static_cast<ptrdiff_t>(Iterations),
            [&](ptrdiff_t tid) {
                const size_t n = static_cast<size_t>(tid) / BlockGroupCountKPadded;
                const size_t blk_group = static_cast<size_t>(tid) % BlockGroupCountKPadded;
                const size_t blk0 = blk_group * kBlockGroupBlks;

                // Pick real source block pointers for slots that exist; the
                // static zero buffer for slots past the logical BlockCountK.
                auto src_for = [&](size_t blk) -> const std::byte* {
                    if (blk < BlockCountK) {
                        return QuantBDataBegin + (n * BlockCountK + blk) * kBlkBytes;
                    }
                    return kZeroBlock;
                };
                const std::byte* src_blk_0 = src_for(blk0 + 0);
                const std::byte* src_blk_1 = src_for(blk0 + 1);
                const std::byte* src_blk_2 = src_for(blk0 + 2);
                const std::byte* src_blk_3 = src_for(blk0 + 3);

                const size_t dst_offset =
                    PackedQuantBOffsetBytes_W2(n, blk_group, BlockGroupCountKPadded, NMain);
                PackBlockGroup_BlkLen64(src_blk_0, src_blk_1, src_blk_2, src_blk_3,
                                              PackedQuantBData + dst_offset);
            }
        );
    }

    // ----- Scales -----
    // Iterate over the PADDED block count so trailing padding slots get
    // explicit zero scales (otherwise they could hold uninitialised noise
    // and the kernel's K-loop would read those into the FMA).
    if (QuantBScaleBegin != nullptr) {
        float* PackedScales = PackedQuantB.PackedQuantBScale;
        const size_t Iterations = N * BlockCountKPadded;
        MlasTrySimpleParallel(
            ThreadPool, static_cast<ptrdiff_t>(Iterations),
            [&](ptrdiff_t tid) {
                const size_t n = static_cast<size_t>(tid) / BlockCountKPadded;
                const size_t blk = static_cast<size_t>(tid) % BlockCountKPadded;
                const float scale = (blk < BlockCountK)
                    ? QuantBScaleBegin[n * BlockCountK + blk]
                    : 0.0f;
                PackedScales[PackedQuantBScaleOffset_W2(n, blk, BlockCountKPadded, NMain)] = scale;
            }
        );
    }

    // ----- BlkSum (recomputed whenever scales or ZPs arrive) -----
    // BlkSum is consumed by the SGEMM correction step (MlasGemmFloatKernel),
    // which is called outside the inner K-loop with the LOGICAL BlockCountK
    // and the per-row ABlockSum the dispatcher produced for that logical K.
    // We therefore only need to fill the first BlockCountK entries; the buffer
    // is sized at MlasDivRoundup(N, 16) * BlockCountK * 16 floats (logical).
    if (QuantBScaleBegin != nullptr || QuantBZPBegin != nullptr) {
        const float* PackedScales = PackedQuantB.PackedQuantBScale;
        float* BlkSum = PackedQuantB.QuantBBlkSum;
        const size_t ZPCountK = MlasDivRoundup(BlockCountK, 4);
        const size_t Iterations = N * BlockCountK;
        MlasTrySimpleParallel(
            ThreadPool, static_cast<ptrdiff_t>(Iterations),
            [&](ptrdiff_t tid) {
                const size_t n = static_cast<size_t>(tid) / BlockCountK;
                const size_t blk = static_cast<size_t>(tid) % BlockCountK;
                const float scale =
                    PackedScales[PackedQuantBScaleOffset_W2(n, blk, BlockCountKPadded, NMain)];

                uint8_t zp = kDefaultSymmetricZeroPoint2Bit;
                if (QuantBZPBegin != nullptr) {
                    const size_t zp_byte_idx = n * ZPCountK + (blk / 4);
                    const size_t zp_bit_off = (blk % 4) * 2;
                    zp = static_cast<uint8_t>(
                        (static_cast<uint8_t>(QuantBZPBegin[zp_byte_idx]) >> zp_bit_off) & 0x03u);
                }

                const size_t blksum_offset = ((n / 16) * BlockCountK + blk) * 16 + (n % 16);
                BlkSum[blksum_offset] = -scale * static_cast<float>(zp);
            }
        );
    }
}

//
// Scalar reference kernel that consumes the block-group packed layout.
// Same math as the existing reference kernel; differs only in how it walks
// PackedQuantBData (block-group-major) and PackedQuantBScale (block-group-major).
//
// This is the correctness oracle for the SIMD block-group kernel coming in
// SIMD path. It also lets us validate the pack layout end-to-end via the
// existing MlasQNBitGemmBatch dispatch path once we wire it up.
//

// Forward declaration: BlkLen=128 variant lives further down in this TU.
static size_t
SQ2BitGemmKernel_BlkSum_CompInt8_BlkLen128_Scalar(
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
    const float* QuantBBlkSum);

// Forward declaration: BlkLen=32 variant lives further down in this TU.
static size_t
SQ2BitGemmKernel_BlkSum_CompInt8_BlkLen32_Scalar(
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
    const float* QuantBBlkSum);

size_t MLASCALL
SQ2BitGemmKernel_BlkSum_CompInt8_Scalar(
    const size_t BlkLen,
    const std::byte* QuantA,
    const float* QuantAScale,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* /* QuantBZeroPoint */,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t /* CountK */,
    size_t BlockCountK,
    const float* Bias,
    size_t ldc,
    const float* ABlockSum,
    const float* QuantBBlkSum
)
{
    if (BlkLen == kBlkLen128) {
        return SQ2BitGemmKernel_BlkSum_CompInt8_BlkLen128_Scalar(
            QuantA, QuantAScale, QuantBData, QuantBScale,
            C, CountM, CountN, BlockCountK, Bias, ldc, ABlockSum, QuantBBlkSum);
    }
    if (BlkLen == kBlkLen32) {
        return SQ2BitGemmKernel_BlkSum_CompInt8_BlkLen32_Scalar(
            QuantA, QuantAScale, QuantBData, QuantBScale,
            C, CountM, CountN, BlockCountK, Bias, ldc, ABlockSum, QuantBBlkSum);
    }
    if (BlkLen != kBlkLen) {
        return 0;
    }
    if (BlockCountK == 0) {
        return 0;
    }

    // PackedQuantBData and PackedQuantBScale are addressed via padded counts
    // (K-tail handling -- see Q2BitGemmPackQuantBDataSize_Lasx). The K
    // dot-product loop itself iterates only LOGICAL BlockCountK steps because
    // A is unpadded; the kernel never reads past the real A rows.
    const size_t BlockGroupCountKPadded =
        MlasDivRoundup(BlockCountK, kBlockGroupBlks);
    const size_t BlockCountKPadded = BlockGroupCountKPadded * kBlockGroupBlks;

    // The kernel is called by SQ2BitGemm_CompInt8 with the full CountN range; that
    // function selects an N-tile boundary (kNCols4) up the stack. For a scalar
    // reference path we don't depend on the 4-N-col grouping, but we DO need to
    // index PackedQuantBData/PackedQuantBScale via the block-group offset helpers
    // so we read the right bytes regardless of caller tile choice.
    //
    // CountN may not be a multiple of kNCols4 in the tail case. Detect that and
    // fall back to plain column-major for the tail cols (the layout helpers
    // already encode this rule).
    const size_t NMainLocal = (CountN / kNCols4) * kNCols4;

    const size_t lda = BlockCountK * kBlkLen;  // bytes per A row (int8)
    const size_t lda_scale = BlockCountK;            // floats per A scale row

    for (size_t m = 0; m < CountM; ++m) {
        const int8_t* a_row = reinterpret_cast<const int8_t*>(QuantA + m * lda);
        const float* a_scale_row = QuantAScale + m * lda_scale;
        const float* a_blksum_row = ABlockSum + m * lda_scale;
        float* c_row = C + m * ldc;

        for (size_t n = 0; n < CountN; ++n) {
            float acc = (Bias != nullptr) ? Bias[n] : 0.0f;

            for (size_t blk = 0; blk < BlockCountK; ++blk) {
                // Pull the block-group this K-block belongs to and unpack only the
                // slot we need (block_in_group = blk % 4 selects the 2-bit field).
                const size_t blk_group = blk / kBlockGroupBlks;
                const size_t blk_in_group = blk % kBlockGroupBlks;
                const size_t block_group_offset =
                    PackedQuantBOffsetBytes_W2(n, blk_group, BlockGroupCountKPadded, NMainLocal);
                const std::byte* block_group = QuantBData + block_group_offset;

                uint8_t b_unpacked[kBlkLen];
                for (size_t i = 0; i < kBlkLen; ++i) {
                    const uint8_t byte = static_cast<uint8_t>(block_group[i]);
                    b_unpacked[i] = static_cast<uint8_t>((byte >> (2 * blk_in_group)) & 0x03u);
                }

                const int8_t* a_blk = a_row + blk * kBlkLen;
                int32_t dot = 0;
                for (size_t i = 0; i < kBlkLen; ++i) {
                    dot += static_cast<int32_t>(a_blk[i]) * static_cast<int32_t>(b_unpacked[i]);
                }

                const float b_scale =
                    QuantBScale[PackedQuantBScaleOffset_W2(n, blk, BlockCountKPadded, NMainLocal)];
                acc += a_scale_row[blk] * b_scale * static_cast<float>(dot);

                // The width-16 row-major BlkSum layout is column-major in n
                // (one float per (n, blk)); same as the existing W2 path.
                const size_t blksum_offset = ((n / 16) * BlockCountK + blk) * 16 + (n % 16);
                acc += a_blksum_row[blk] * QuantBBlkSum[blksum_offset];
            }

            c_row[n] = acc;
        }
    }

    return CountM;
}

// -----------------------------------------------------------------------------
// BlkLen=128 variants of pack-and-blksum and the scalar oracle.
//
// These are direct ports of the BlkLen=64 variants with three substitutions:
//   * kBlkBytes              -> kBlkBytes128             (32 bytes per block)
//   * kBlkLen                -> kBlkLen128               (128 weights per block)
//   * PackBlockGroup_BlkLen64        -> PackBlockGroup_BlkLen128
//   * PackedQuantBOffsetBytes_W2     -> PackedQuantBOffsetBytes_W2_BlkLen128
//
// PackedQuantBScaleOffset_W2 is reused as-is (scale layout is BlkLen-invariant).
// The N-major / 4-col-grouped layout, the K-tail rounding rule, and the
// SGEMM correction step (width-16 BlkSum) are identical to BlkLen=64.
// -----------------------------------------------------------------------------

static void
SQ2BitGemmPackQuantBDataAndBlkSum_BlkLen128_Scalar(
    size_t N,
    size_t K,
    const std::byte* QuantBDataBegin,
    const float* QuantBScaleBegin,
    const std::byte* QuantBZPBegin,
    PackedQuantBDataStruct<float, 2>& PackedQuantB,
    MLAS_THREADPOOL* ThreadPool)
{
    const size_t BlockCountK = MlasDivRoundup(K, kBlkLen128);
    if (BlockCountK == 0) {
        return;
    }

    const size_t BlockGroupCountKPadded =
        MlasDivRoundup(BlockCountK, kBlockGroupBlks);
    const size_t BlockCountKPadded = BlockGroupCountKPadded * kBlockGroupBlks;
    const size_t NMain = (N / kNCols4) * kNCols4;

    static const std::byte kZeroBlock128[kBlkBytes128] = {};

    // ----- B-data pack -----
    if (QuantBDataBegin != nullptr) {
        std::byte* PackedQuantBData = PackedQuantB.PackedQuantBData;
        const size_t Iterations = N * BlockGroupCountKPadded;
        MlasTrySimpleParallel(
            ThreadPool, static_cast<ptrdiff_t>(Iterations),
            [&](ptrdiff_t tid) {
                const size_t n = static_cast<size_t>(tid) / BlockGroupCountKPadded;
                const size_t blk_group = static_cast<size_t>(tid) % BlockGroupCountKPadded;
                const size_t blk0 = blk_group * kBlockGroupBlks;

                auto src_for = [&](size_t blk) -> const std::byte* {
                    if (blk < BlockCountK) {
                        return QuantBDataBegin + (n * BlockCountK + blk) * kBlkBytes128;
                    }
                    return kZeroBlock128;
                };
                const std::byte* src_blk_0 = src_for(blk0 + 0);
                const std::byte* src_blk_1 = src_for(blk0 + 1);
                const std::byte* src_blk_2 = src_for(blk0 + 2);
                const std::byte* src_blk_3 = src_for(blk0 + 3);

                const size_t dst_offset =
                    PackedQuantBOffsetBytes_W2_BlkLen128(n, blk_group, BlockGroupCountKPadded, NMain);
                PackBlockGroup_BlkLen128(src_blk_0, src_blk_1, src_blk_2, src_blk_3,
                                         PackedQuantBData + dst_offset);
            }
        );
    }

    // ----- Scales (same layout as BlkLen=64; reuse PackedQuantBScaleOffset_W2) -----
    if (QuantBScaleBegin != nullptr) {
        float* PackedScales = PackedQuantB.PackedQuantBScale;
        const size_t Iterations = N * BlockCountKPadded;
        MlasTrySimpleParallel(
            ThreadPool, static_cast<ptrdiff_t>(Iterations),
            [&](ptrdiff_t tid) {
                const size_t n = static_cast<size_t>(tid) / BlockCountKPadded;
                const size_t blk = static_cast<size_t>(tid) % BlockCountKPadded;
                const float scale = (blk < BlockCountK)
                    ? QuantBScaleBegin[n * BlockCountK + blk]
                    : 0.0f;
                PackedScales[PackedQuantBScaleOffset_W2(n, blk, BlockCountKPadded, NMain)] = scale;
            }
        );
    }

    // ----- BlkSum (recomputed whenever scales or ZPs arrive) -----
    if (QuantBScaleBegin != nullptr || QuantBZPBegin != nullptr) {
        const float* PackedScales = PackedQuantB.PackedQuantBScale;
        float* BlkSum = PackedQuantB.QuantBBlkSum;
        const size_t ZPCountK = MlasDivRoundup(BlockCountK, 4);
        const size_t Iterations = N * BlockCountK;
        MlasTrySimpleParallel(
            ThreadPool, static_cast<ptrdiff_t>(Iterations),
            [&](ptrdiff_t tid) {
                const size_t n = static_cast<size_t>(tid) / BlockCountK;
                const size_t blk = static_cast<size_t>(tid) % BlockCountK;
                const float scale =
                    PackedScales[PackedQuantBScaleOffset_W2(n, blk, BlockCountKPadded, NMain)];

                uint8_t zp = kDefaultSymmetricZeroPoint2Bit;
                if (QuantBZPBegin != nullptr) {
                    const size_t zp_byte_idx = n * ZPCountK + (blk / 4);
                    const size_t zp_bit_off = (blk % 4) * 2;
                    zp = static_cast<uint8_t>(
                        (static_cast<uint8_t>(QuantBZPBegin[zp_byte_idx]) >> zp_bit_off) & 0x03u);
                }

                const size_t blksum_offset = ((n / 16) * BlockCountK + blk) * 16 + (n % 16);
                BlkSum[blksum_offset] = -scale * static_cast<float>(zp);
            }
        );
    }
}

static size_t
SQ2BitGemmKernel_BlkSum_CompInt8_BlkLen128_Scalar(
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
    if (BlockCountK == 0) {
        return 0;
    }

    const size_t BlockGroupCountKPadded =
        MlasDivRoundup(BlockCountK, kBlockGroupBlks);
    const size_t BlockCountKPadded = BlockGroupCountKPadded * kBlockGroupBlks;

    const size_t NMainLocal = (CountN / kNCols4) * kNCols4;

    const size_t lda = BlockCountK * kBlkLen128;       // bytes per A row (int8)
    const size_t lda_scale = BlockCountK;              // floats per A scale row

    for (size_t m = 0; m < CountM; ++m) {
        const int8_t* a_row = reinterpret_cast<const int8_t*>(QuantA + m * lda);
        const float* a_scale_row = QuantAScale + m * lda_scale;
        const float* a_blksum_row = ABlockSum + m * lda_scale;
        float* c_row = C + m * ldc;

        for (size_t n = 0; n < CountN; ++n) {
            float acc = (Bias != nullptr) ? Bias[n] : 0.0f;

            for (size_t blk = 0; blk < BlockCountK; ++blk) {
                const size_t blk_group = blk / kBlockGroupBlks;
                const size_t blk_in_group = blk % kBlockGroupBlks;
                const size_t block_group_offset =
                    PackedQuantBOffsetBytes_W2_BlkLen128(n, blk_group, BlockGroupCountKPadded, NMainLocal);
                const std::byte* block_group = QuantBData + block_group_offset;

                uint8_t b_unpacked[kBlkLen128];
                for (size_t i = 0; i < kBlkLen128; ++i) {
                    const uint8_t byte = static_cast<uint8_t>(block_group[i]);
                    b_unpacked[i] = static_cast<uint8_t>((byte >> (2 * blk_in_group)) & 0x03u);
                }

                const int8_t* a_blk = a_row + blk * kBlkLen128;
                int32_t dot = 0;
                for (size_t i = 0; i < kBlkLen128; ++i) {
                    dot += static_cast<int32_t>(a_blk[i]) * static_cast<int32_t>(b_unpacked[i]);
                }

                const float b_scale =
                    QuantBScale[PackedQuantBScaleOffset_W2(n, blk, BlockCountKPadded, NMainLocal)];
                acc += a_scale_row[blk] * b_scale * static_cast<float>(dot);

                const size_t blksum_offset = ((n / 16) * BlockCountK + blk) * 16 + (n % 16);
                acc += a_blksum_row[blk] * QuantBBlkSum[blksum_offset];
            }

            c_row[n] = acc;
        }
    }

    return CountM;
}

// -----------------------------------------------------------------------------
// BlkLen=32 variants of pack-and-blksum and the scalar oracle. Same pattern
// as the BlkLen=128 variants above (which are themselves direct ports of the
// BlkLen=64 implementations). Only the BlkLen-specific constants and the
// BlkLen=32 pack/offset helpers differ.
// -----------------------------------------------------------------------------

static void
SQ2BitGemmPackQuantBDataAndBlkSum_BlkLen32_Scalar(
    size_t N,
    size_t K,
    const std::byte* QuantBDataBegin,
    const float* QuantBScaleBegin,
    const std::byte* QuantBZPBegin,
    PackedQuantBDataStruct<float, 2>& PackedQuantB,
    MLAS_THREADPOOL* ThreadPool)
{
    const size_t BlockCountK = MlasDivRoundup(K, kBlkLen32);
    if (BlockCountK == 0) {
        return;
    }

    const size_t BlockGroupCountKPadded =
        MlasDivRoundup(BlockCountK, kBlockGroupBlks);
    const size_t BlockCountKPadded = BlockGroupCountKPadded * kBlockGroupBlks;
    const size_t NMain = (N / kNCols4) * kNCols4;

    static const std::byte kZeroBlock32[kBlkBytes32] = {};

    // ----- B-data pack -----
    if (QuantBDataBegin != nullptr) {
        std::byte* PackedQuantBData = PackedQuantB.PackedQuantBData;
        const size_t Iterations = N * BlockGroupCountKPadded;
        MlasTrySimpleParallel(
            ThreadPool, static_cast<ptrdiff_t>(Iterations),
            [&](ptrdiff_t tid) {
                const size_t n = static_cast<size_t>(tid) / BlockGroupCountKPadded;
                const size_t blk_group = static_cast<size_t>(tid) % BlockGroupCountKPadded;
                const size_t blk0 = blk_group * kBlockGroupBlks;

                auto src_for = [&](size_t blk) -> const std::byte* {
                    if (blk < BlockCountK) {
                        return QuantBDataBegin + (n * BlockCountK + blk) * kBlkBytes32;
                    }
                    return kZeroBlock32;
                };
                const std::byte* src_blk_0 = src_for(blk0 + 0);
                const std::byte* src_blk_1 = src_for(blk0 + 1);
                const std::byte* src_blk_2 = src_for(blk0 + 2);
                const std::byte* src_blk_3 = src_for(blk0 + 3);

                const size_t dst_offset =
                    PackedQuantBOffsetBytes_W2_BlkLen32(n, blk_group, BlockGroupCountKPadded, NMain);
                PackBlockGroup_BlkLen32(src_blk_0, src_blk_1, src_blk_2, src_blk_3,
                                        PackedQuantBData + dst_offset);
            }
        );
    }

    // ----- Scales (same layout as BlkLen=64; reuse PackedQuantBScaleOffset_W2) -----
    if (QuantBScaleBegin != nullptr) {
        float* PackedScales = PackedQuantB.PackedQuantBScale;
        const size_t Iterations = N * BlockCountKPadded;
        MlasTrySimpleParallel(
            ThreadPool, static_cast<ptrdiff_t>(Iterations),
            [&](ptrdiff_t tid) {
                const size_t n = static_cast<size_t>(tid) / BlockCountKPadded;
                const size_t blk = static_cast<size_t>(tid) % BlockCountKPadded;
                const float scale = (blk < BlockCountK)
                    ? QuantBScaleBegin[n * BlockCountK + blk]
                    : 0.0f;
                PackedScales[PackedQuantBScaleOffset_W2(n, blk, BlockCountKPadded, NMain)] = scale;
            }
        );
    }

    // ----- BlkSum (recomputed whenever scales or ZPs arrive) -----
    if (QuantBScaleBegin != nullptr || QuantBZPBegin != nullptr) {
        const float* PackedScales = PackedQuantB.PackedQuantBScale;
        float* BlkSum = PackedQuantB.QuantBBlkSum;
        const size_t ZPCountK = MlasDivRoundup(BlockCountK, 4);
        const size_t Iterations = N * BlockCountK;
        MlasTrySimpleParallel(
            ThreadPool, static_cast<ptrdiff_t>(Iterations),
            [&](ptrdiff_t tid) {
                const size_t n = static_cast<size_t>(tid) / BlockCountK;
                const size_t blk = static_cast<size_t>(tid) % BlockCountK;
                const float scale =
                    PackedScales[PackedQuantBScaleOffset_W2(n, blk, BlockCountKPadded, NMain)];

                uint8_t zp = kDefaultSymmetricZeroPoint2Bit;
                if (QuantBZPBegin != nullptr) {
                    const size_t zp_byte_idx = n * ZPCountK + (blk / 4);
                    const size_t zp_bit_off = (blk % 4) * 2;
                    zp = static_cast<uint8_t>(
                        (static_cast<uint8_t>(QuantBZPBegin[zp_byte_idx]) >> zp_bit_off) & 0x03u);
                }

                const size_t blksum_offset = ((n / 16) * BlockCountK + blk) * 16 + (n % 16);
                BlkSum[blksum_offset] = -scale * static_cast<float>(zp);
            }
        );
    }
}

static size_t
SQ2BitGemmKernel_BlkSum_CompInt8_BlkLen32_Scalar(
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
    if (BlockCountK == 0) {
        return 0;
    }

    const size_t BlockGroupCountKPadded =
        MlasDivRoundup(BlockCountK, kBlockGroupBlks);
    const size_t BlockCountKPadded = BlockGroupCountKPadded * kBlockGroupBlks;

    const size_t NMainLocal = (CountN / kNCols4) * kNCols4;

    const size_t lda = BlockCountK * kBlkLen32;        // bytes per A row (int8)
    const size_t lda_scale = BlockCountK;              // floats per A scale row

    for (size_t m = 0; m < CountM; ++m) {
        const int8_t* a_row = reinterpret_cast<const int8_t*>(QuantA + m * lda);
        const float* a_scale_row = QuantAScale + m * lda_scale;
        const float* a_blksum_row = ABlockSum + m * lda_scale;
        float* c_row = C + m * ldc;

        for (size_t n = 0; n < CountN; ++n) {
            float acc = (Bias != nullptr) ? Bias[n] : 0.0f;

            for (size_t blk = 0; blk < BlockCountK; ++blk) {
                const size_t blk_group = blk / kBlockGroupBlks;
                const size_t blk_in_group = blk % kBlockGroupBlks;
                const size_t block_group_offset =
                    PackedQuantBOffsetBytes_W2_BlkLen32(n, blk_group, BlockGroupCountKPadded, NMainLocal);
                const std::byte* block_group = QuantBData + block_group_offset;

                uint8_t b_unpacked[kBlkLen32];
                for (size_t i = 0; i < kBlkLen32; ++i) {
                    const uint8_t byte = static_cast<uint8_t>(block_group[i]);
                    b_unpacked[i] = static_cast<uint8_t>((byte >> (2 * blk_in_group)) & 0x03u);
                }

                const int8_t* a_blk = a_row + blk * kBlkLen32;
                int32_t dot = 0;
                for (size_t i = 0; i < kBlkLen32; ++i) {
                    dot += static_cast<int32_t>(a_blk[i]) * static_cast<int32_t>(b_unpacked[i]);
                }

                const float b_scale =
                    QuantBScale[PackedQuantBScaleOffset_W2(n, blk, BlockCountKPadded, NMainLocal)];
                acc += a_scale_row[blk] * b_scale * static_cast<float>(dot);

                const size_t blksum_offset = ((n / 16) * BlockCountK + blk) * 16 + (n % 16);
                acc += a_blksum_row[blk] * QuantBBlkSum[blksum_offset];
            }

            c_row[n] = acc;
        }
    }

    return CountM;
}


// *********************************************************************
}  // namespace onnxruntime::mlas::sq2bit_lasx

//
// Kernel dispatch structure definition.
//
const MLAS_QNBIT_GEMM_DISPATCH MlasSQNBitGemmDispatchLasx = []() {
    MLAS_QNBIT_GEMM_DISPATCH d;

    d.Q4BitGemmPackQuantBDataSize = QNBitGemmPackQuantBDataSize<4>;
    d.Q8BitGemmPackQuantBDataSize = QNBitGemmPackQuantBDataSize<8>;
    d.SQ4BitGemmPackQuantBData = SQ4BitGemmPackQuantBData;
    d.SQ4BitGemmPackQuantBDataAndBlkSum = SQ4BitGemmPackQuantBDataAndBlkSum;
    d.SQ8BitGemmPackQuantBDataAndBlkSum = SQ8BitGemmPackQuantBDataAndBlkSum;

    d.QNBitGemmPerGemmWorkspaceSize = QNBitGemmPerGemmWorkspaceSize;
    d.QNBitGemmPerGemmWorkspaceAlignment = QNBitGemmPerGemmWorkspaceAlignment;

    d.SQ4BitGemmM1Kernel_CompFp32 = SQ4BitGemmM1Kernel_CompFp32_lasx;
    d.SQ4BitBlkDequantBForSgemm_CompFp32 = Q4BitBlkDequantBForSgemm_CompFp32_lasx;

    d.SQ4BitGemmKernel_BlkSum_CompInt8 = SQ4BitGemmKernel_BlkSum_CompInt8_lasx;
    d.SQ8BitGemmKernel_BlkSum_CompInt8 = SQ8BitGemmKernel_BlkSum_CompInt8_lasx;
    d.QuantizeARowComputeBlkSum_CompInt8 = QuantizeARow_CompInt8_lasx;
    d.QuantizeARowComputeBlkSum_CompInt8_Fp16 = QuantizeARow_CompInt8_Fp16_lasx;

    // 2-bit native CompInt8 path. Reuses the portable block-group packer and
    // effective-K helper (shared with AVX-512); the AVX2 kernel supplies the
    // 256-bit compute. QuantizeARow above already provides the signed-int8 A
    // layout the W2 path consumes.
    static_assert(
        onnxruntime::mlas::sq2bit_lasx::kBlockGroupBlks == kSq2BitAvx512WeightKBlockGroup,
        "kBlockGroupBlks (kernel-internal) must match kSq2BitAvx512WeightKBlockGroup (qnbitgemm.h).");
    d.Q2BitGemmPackQuantBDataSize       = onnxruntime::mlas::sq2bit_lasx::Q2BitGemmPackQuantBDataSize_Lasx;
    d.SQ2BitGemmPackQuantBDataAndBlkSum = onnxruntime::mlas::sq2bit_lasx::SQ2BitGemmPackQuantBDataAndBlkSum_Scalar;
    d.SQ2BitGemmKernel_BlkSum_CompInt8  = onnxruntime::mlas::sq2bit_lasx::SQ2BitGemmKernel_BlkSum_CompInt8_Lasx_Dispatch;
    d.Q2BitGemmEffectiveBlockCountK     = onnxruntime::mlas::sq2bit_lasx::Q2BitGemmEffectiveBlockCountK;

    return d;
}();
