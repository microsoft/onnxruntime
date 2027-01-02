/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    qgemm_kernel_wasmsimd_arm.cpp

Abstract:

    This module implements the QGEMM kernel for WebAssembly SIMD128 on hosts
    that aren't x86. i32x4.dot_i16x8_s is a single instruction on x86 but three
    on ARM, where an 8-bit widening multiply and a pairwise add are faster.

--*/

#include "mlasi.h"
#include "qgemm.h"

#include <algorithm>
#include <cstring>

// wasm implementation of "_mm_unpacklo_epi8"
static v128_t __attribute__((__always_inline__, __nodebug__)) wasm_i8x16_unpacklo(v128_t a, v128_t b) {
    return wasm_i8x16_shuffle(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
}

// wasm implementation of "_mm_unpackhi_epi8"
static v128_t __attribute__((__always_inline__, __nodebug__)) wasm_i8x16_unpackhi(v128_t a, v128_t b) {
    return wasm_i8x16_shuffle(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
}

struct MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM
{
    typedef uint16_t PackedAType;
    typedef uint8_t PackedBType;
    typedef uint8_t OffsetAType;
    typedef uint8_t OffsetBType;

    static constexpr size_t PackedK = 2;
    static constexpr MLAS_GEMM_QUANT_STRIDES Strides{ 128, 128, 256 };
    static constexpr MLAS_GEMM_QUANT_STRIDES PackedStrides{ 128, 256, 256 };
};

constexpr size_t MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedK;
constexpr MLAS_GEMM_QUANT_STRIDES MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::Strides;
constexpr MLAS_GEMM_QUANT_STRIDES MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedStrides;

template<>
MLAS_FORCEINLINE
int32_t
MlasGemmQuantFixupZeroPointB<MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM>(
    int32_t ZeroPointB,
    bool BIsSigned
    )
{
    if (BIsSigned) {
        ZeroPointB = MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::OffsetBType(ZeroPointB ^ 0x80);
    }

    return ZeroPointB;
}

template<>
void
MlasGemmQuantCopyPackA<MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM>(
    MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedAType* D,
    const uint8_t* A,
    size_t lda,
    size_t CountM,
    size_t CountK,
    int32_t* RowSumBuffer,
    bool AIsSigned
    )
{
    MLAS_UNREFERENCED_PARAMETER(AIsSigned);

    //
    // Each pair of bytes becomes the 32-bit value that the kernel broadcasts: the
    // same two bytes twice.
    // An odd CountK is padded with a zero byte.
    //

    const auto PackPairs = [](v128_t Bytes) {
        return wasm_i8x16_shuffle(Bytes, Bytes, 0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7);
    };

    for (size_t m = 0; m < CountM; m++) {

        // CountK is at most 256, so the sums fit in 16 bits.
        v128_t RowSums = wasm_i32x4_const_splat(0);
        size_t k = 0;

        for (; k + 8 <= CountK; k += 8) {
            const v128_t Bytes = wasm_v128_load64_zero(A + k);
            RowSums = wasm_i16x8_add(RowSums, wasm_u16x8_extend_low_u8x16(Bytes));
            wasm_v128_store(D, PackPairs(Bytes));
            D += 8;
        }

        if (k < CountK) {
            uint8_t PaddedMatrixAData[8] = { 0 };
            std::copy_n(A + k, CountK - k, PaddedMatrixAData);
            const v128_t Bytes = wasm_v128_load64_zero(PaddedMatrixAData);
            const v128_t Pairs = PackPairs(Bytes);
            const size_t AlignedCount = (CountK - k + 1) & ~size_t{1};
            RowSums = wasm_i16x8_add(RowSums, wasm_u16x8_extend_low_u8x16(Bytes));
            std::memcpy(D, &Pairs, AlignedCount * sizeof(*D));
            D += AlignedCount;
        }

        RowSums = wasm_u32x4_extadd_pairwise_u16x8(RowSums);
        RowSumBuffer[m] = wasm_i32x4_extract_lane(RowSums, 0) + wasm_i32x4_extract_lane(RowSums, 1) +
            wasm_i32x4_extract_lane(RowSums, 2) + wasm_i32x4_extract_lane(RowSums, 3);

        A += lda;
    }
}

template<>
void
MlasGemmQuantCopyPackB<MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM>(
    MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedBType* D,
    const uint8_t* B,
    size_t ldb,
    size_t CountN,
    size_t CountK,
    int32_t* ColumnSumBuffer,
    bool BIsSigned
    )
{
    const v128_t BitFlipVector = wasm_u8x16_splat(BIsSigned ? 0x80 : 0);
    const size_t AlignedK = (CountK + 1) & ~size_t{1};

    //
    // Pack blocks of 8 columns, two blocks at a time, and interleave pairs of
    // rows. CountN is padded to 16 columns, an odd CountK with a row of zeros.
    //

    const auto PackColumns = [=](const uint8_t* b, uint8_t* d, int32_t* Sums, size_t Columns, auto LoadRow) {

        // CountK is at most 256, so the sums fit in 16 bits.
        v128_t ColumnSums[2] = {};

        for (size_t k = 0; k < CountK; k += 2) {
            const v128_t BytesRow0 = wasm_v128_xor(LoadRow(b), BitFlipVector);
            const v128_t BytesRow1 = (k + 1 < CountK) ?
                wasm_v128_xor(LoadRow(b + ldb), BitFlipVector) : wasm_i32x4_const_splat(0);
            const v128_t Block0 = wasm_i8x16_unpacklo(BytesRow0, BytesRow1);
            ColumnSums[0] = wasm_i16x8_add(ColumnSums[0], wasm_u16x8_extadd_pairwise_u8x16(Block0));
            wasm_v128_store(d, Block0);

            if (Columns > 8) {
                const v128_t Block1 = wasm_i8x16_unpackhi(BytesRow0, BytesRow1);
                ColumnSums[1] = wasm_i16x8_add(ColumnSums[1], wasm_u16x8_extadd_pairwise_u8x16(Block1));
                wasm_v128_store(d + AlignedK * 8, Block1);
            }

            b += ldb * 2;
            d += 16;
        }

        wasm_v128_store(Sums, wasm_u32x4_extend_low_u16x8(ColumnSums[0]));
        wasm_v128_store(Sums + 4, wasm_u32x4_extend_high_u16x8(ColumnSums[0]));
        wasm_v128_store(Sums + 8, wasm_u32x4_extend_low_u16x8(ColumnSums[1]));
        wasm_v128_store(Sums + 12, wasm_u32x4_extend_high_u16x8(ColumnSums[1]));
    };

    for (size_t n = 0; n < CountN; n += 16) {

        const size_t Columns = std::min(CountN - n, size_t{16});

        if (Columns == 16) {
            PackColumns(B + n, D, ColumnSumBuffer + n, Columns,
                [](const uint8_t* Row) { return wasm_v128_load(Row); });
        } else if (Columns == 8) {
            PackColumns(B + n, D, ColumnSumBuffer + n, Columns,
                [](const uint8_t* Row) { return wasm_v128_load64_zero(Row); });
        } else {
            // Loads of 8, 4, 2 and 1 bytes are much faster than a copy of a variable size.
            PackColumns(B + n, D, ColumnSumBuffer + n, Columns, [Columns](const uint8_t* Row) {
                v128_t Bytes = wasm_i32x4_const_splat(0);
                if (Columns & 1) {
                    Bytes = wasm_v128_load8_lane(Row + (Columns & 14), Bytes, 0);
                }
                if (Columns & 2) {
                    Bytes = wasm_v128_load16_lane(Row + (Columns & 12), wasm_i64x2_shl(Bytes, 16), 0);
                }
                if (Columns & 4) {
                    Bytes = wasm_v128_load32_lane(Row + (Columns & 8), wasm_i64x2_shl(Bytes, 32), 0);
                }
                if (Columns & 8) {
                    Bytes = wasm_v128_load64_lane(Row, wasm_i64x2_shuffle(Bytes, Bytes, 0, 0), 0);
                }
                return Bytes;
            });
        }

        D += AlignedK * 16;
    }
}

//
// Computes CountM rows, RowCount at a time, for BlockCount blocks of 8 columns.
//
// The loops over the rows and blocks have to be unrolled at every optimization
// level (-Os too). Otherwise the accumulators stay in memory.
//

template<size_t RowCount, size_t BlockCount>
void
MlasGemmU8X8KernelWasmSimdArm(
    const MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedAType* A,
    const MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedBType* B,
    int32_t* C,
    size_t PackedCountK,
    size_t CountM,
    size_t CountN,
    size_t ldc,
    const int32_t* RowSumBuffer,
    const int32_t* ColumnSumBuffer,
    const int32_t* ZeroPointB,
    bool ZeroMode
    )
{
    for (size_t m = 0; m < CountM; m += RowCount) {

        v128_t Accumulators[RowCount][BlockCount * 2];
        const MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedAType* a[RowCount];
        const MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedBType* b[BlockCount];

        #pragma clang loop unroll(full)
        for (size_t r = 0; r < RowCount; r++) {
            const v128_t RowSum = wasm_v128_load32_splat(&RowSumBuffer[m + r]);

            #pragma clang loop unroll(full)
            for (size_t i = 0; i < BlockCount * 2; i++) {
                const v128_t ScaledRowSum = (ZeroPointB == nullptr) ? RowSum :
                    wasm_i32x4_mul(RowSum, wasm_v128_load(&ZeroPointB[i * 4]));
                Accumulators[r][i] = wasm_i32x4_add(ScaledRowSum, wasm_v128_load(&ColumnSumBuffer[i * 4]));
            }

            a[r] = A + (m + r) * PackedCountK * 2;
        }

        #pragma clang loop unroll(full)
        for (size_t n = 0; n < BlockCount; n++) {
            b[n] = B + n * PackedCountK * 16;
        }

        for (size_t k = PackedCountK; k > 0; k--) {

            v128_t ABroadcast[RowCount];

            #pragma clang loop unroll(full)
            for (size_t r = 0; r < RowCount; r++) {
                ABroadcast[r] = wasm_v128_load32_splat(a[r]);
                a[r] += 2;
            }

            #pragma clang loop unroll(full)
            for (size_t n = 0; n < BlockCount; n++) {

                const v128_t BBytes = wasm_v128_load(b[n]);
                v128_t Products[RowCount][2];

                #pragma clang loop unroll(full)
                for (size_t r = 0; r < RowCount; r++) {
                    Products[r][0] = wasm_u32x4_extadd_pairwise_u16x8(
                        wasm_u16x8_extmul_low_u8x16(BBytes, ABroadcast[r]));
                    Products[r][1] = wasm_u32x4_extadd_pairwise_u16x8(
                        wasm_u16x8_extmul_high_u8x16(BBytes, ABroadcast[r]));
                }

                #pragma clang loop unroll(full)
                for (size_t r = 0; r < RowCount; r++) {
                    Accumulators[r][n * 2] = wasm_i32x4_add(Products[r][0], Accumulators[r][n * 2]);
                    Accumulators[r][n * 2 + 1] = wasm_i32x4_add(Products[r][1], Accumulators[r][n * 2 + 1]);
                }

                b[n] += 16;
            }
        }

        #pragma clang loop unroll(full)
        for (size_t r = 0; r < RowCount; r++) {

            int32_t* c = C + (m + r) * ldc;

            if (CountN >= BlockCount * 8) {
                #pragma clang loop unroll(full)
                for (size_t i = 0; i < BlockCount * 2; i++) {
                    if (!ZeroMode) {
                        Accumulators[r][i] = wasm_i32x4_add(Accumulators[r][i], wasm_v128_load(&c[i * 4]));
                    }
                    wasm_v128_store(&c[i * 4], Accumulators[r][i]);
                }
            } else {
                int32_t Values[BlockCount * 8];
                std::memcpy(Values, Accumulators[r], sizeof(Values));

                for (size_t n = 0; n < CountN; n++) {
                    c[n] = ZeroMode ? Values[n] : c[n] + Values[n];
                }
            }
        }
    }
}

template<size_t RowCount>
void
MlasGemmU8X8KernelWasmSimdArmColumns(
    const MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedAType* A,
    const MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedBType* B,
    int32_t* C,
    size_t PackedCountK,
    size_t CountM,
    size_t CountN,
    size_t ldc,
    const int32_t* RowSumBuffer,
    const int32_t* ColumnSumBuffer,
    const int32_t* ZeroPointB,
    bool ZeroMode
    )
{
    // Keep the accumulators in the 32 registers of ARM.
    constexpr size_t WideBlockCount = (RowCount == 1) ? 4 : 2;

    while (CountN > 0) {

        const size_t BlockCount = CountN > (WideBlockCount - 1) * 8 ? WideBlockCount : 1;
        const size_t ColumnsHandled = std::min(CountN, BlockCount * 8);

        if (BlockCount == WideBlockCount) {
            MlasGemmU8X8KernelWasmSimdArm<RowCount, WideBlockCount>(
                A, B, C, PackedCountK, CountM, CountN, ldc, RowSumBuffer, ColumnSumBuffer, ZeroPointB, ZeroMode);
        } else {
            MlasGemmU8X8KernelWasmSimdArm<RowCount, 1>(
                A, B, C, PackedCountK, CountM, CountN, ldc, RowSumBuffer, ColumnSumBuffer, ZeroPointB, ZeroMode);
        }

        B += BlockCount * PackedCountK * 16;
        C += ColumnsHandled;
        ColumnSumBuffer += ColumnsHandled;
        ZeroPointB = (ZeroPointB == nullptr) ? nullptr : ZeroPointB + ColumnsHandled;
        CountN -= ColumnsHandled;
    }
}

template<>
size_t
MlasGemmQuantKernel<MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM>(
    const MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedAType* A,
    const MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedBType* B,
    int32_t* C,
    size_t PackedCountK,
    size_t CountM,
    size_t CountN,
    size_t ldc,
    const int32_t* RowSumBuffer,
    const int32_t* ColumnSumBuffer,
    const int32_t* ZeroPointB,
    bool ZeroMode
    )
{
    const size_t RowsHandled = CountM >= 4 ? (CountM & ~size_t{3}) : 1;
    const auto Kernel = RowsHandled == 1 ?
        MlasGemmU8X8KernelWasmSimdArmColumns<1> : MlasGemmU8X8KernelWasmSimdArmColumns<4>;

    Kernel(A, B, C, PackedCountK, RowsHandled, CountN, ldc, RowSumBuffer, ColumnSumBuffer, ZeroPointB, ZeroMode);

    return RowsHandled;
}

const MLAS_GEMM_QUANT_DISPATCH MlasGemmU8X8DispatchWasmSimdArm = {
    MlasGemmQuantOperation<MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM>,
    MlasGemmQuantPackedOperation<MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM>,
    MlasGemmQuantCopyPackB<MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM>,
    MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedK,
    MLAS_GEMM_U8X8_KERNEL_WASMSIMD_ARM::PackedStrides.K,
    4 // multiple of kernel stride M
};
