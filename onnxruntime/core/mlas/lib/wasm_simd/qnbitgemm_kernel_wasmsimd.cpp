/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    qnbitgemm_kernel_wasmsimd.cpp

Abstract:

    This module implements the float/quantized n-bit integer matrix
    multiplication kernels for WebAssembly SIMD128.

    Implemented:
      - SQNBIT_CompInt8 (4-bit weights): QuantizeARow + int8xint4 kernel.
      - SQNBIT_CompFp32 (4-bit weights): floatxint4 kernel for one row, dequantization of B for more rows.

--*/

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "qnbitgemm.h"
#include "sqnbitgemm_q8_block.h"

#if defined(BUILD_MLAS_NO_ONNXRUNTIME)
#include "SafeInt.hpp"
#else
#include "core/common/safeint.h"
#endif

namespace
{

constexpr size_t BlkBitWidth = 4;

// Columns of B that are interleaved in the packed data and computed together.
constexpr size_t PackedCountN = 16;

// MlasQNBitGemmBatch() splits the columns between threads, and every part has to start at a group.
static_assert(MLAS_QGEMM_STRIDEN_THREAD_ALIGN % PackedCountN == 0);

// Values of A that are accumulated in 16 bits. A product of an int8 and a uint4 value is in [-1920, 1905], so the sum
// of 16 products is in [-30720, 30480] and fits.
constexpr size_t SubBlkLen = 16;

// Largest K for the float compute type. 32 float columns of B then take 128 MB.
constexpr size_t MaxCountKCompFp32 = size_t{1} << 20;

//
// Quantized B data packing.
//
// The bytes of 16 columns are interleaved. The nibble order within a byte does not change:
//
//   src: | col 0: v0 v1 | col 0: v2 v3 | ... | col 1: v0 v1 | col 1: v2 v3 | ...
//     =>
//   dst: | col 0: v0 v1 | col 1: v0 v1 | ... | col 15: v0 v1 | col 0: v2 v3 | ...
//
// The last group is padded with zeros to 16 columns.
//

size_t
Q4BitGemmPackQuantBDataSize(
    size_t N,
    size_t K,
    size_t BlkLen,
    bool /*HasZeroPoint*/,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE ComputeType,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /*BackendKernelSelectorConfig*/
)
{
    // SQ4BitGemm_CompFp32() converts 32 columns of B at a time, for all of K. Leave a huge K to the caller, which then
    // converts B itself.
    if (ComputeType == SQNBIT_CompFp32 && K > MaxCountKCompFp32) {
        return 0;
    }

    const SafeInt<size_t> PaddedN = MlasDivRoundup(N, PackedCountN) * PackedCountN;
    return PaddedN * MlasDivRoundup(K, BlkLen) * MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen);
}

void
SQ4BitGemmPackQuantBData(
    size_t N,
    size_t K,
    size_t BlkLen,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE /*ComputeType*/,
    const std::byte* QuantBDataBegin,
    std::byte* PackedQuantBDataBegin,
    MLAS_THREADPOOL* ThreadPool,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /*BackendKernelSelectorConfig*/
)
{
    const size_t ColumnBytes = MlasDivRoundup(K, BlkLen) * MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen);

    MlasTrySimpleParallel(
        ThreadPool, static_cast<ptrdiff_t>(MlasDivRoundup(N, PackedCountN)),
        [&](ptrdiff_t Group) {
            const size_t StartN = static_cast<size_t>(Group) * PackedCountN;
            const size_t CountN = std::min(N - StartN, PackedCountN);
            const std::byte* Src = QuantBDataBegin + StartN * ColumnBytes;
            std::byte* Dst = PackedQuantBDataBegin + StartN * ColumnBytes;

            for (size_t i = 0; i < ColumnBytes; ++i) {
                for (size_t n = 0; n < PackedCountN; ++n) {
                    *Dst++ = n < CountN ? Src[n * ColumnBytes + i] : std::byte{0};
                }
            }
        }
    );
}

size_t
QNBitGemmPerGemmWorkspaceSize(
    size_t M,
    size_t /*N*/,
    size_t K,
    size_t BlkLen,
    bool /*HasZeroPoint*/,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE ComputeType,
    size_t /*BlkBitWidth*/,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /*BackendKernelSelectorConfig*/
)
{
    if (ComputeType != SQNBIT_CompInt8) {
        return 0;
    }

    // The workspace holds the block quantized int8 copy of A. Every row is padded to whole blocks, so with a 32-bit
    // size_t the size can overflow although A itself fits in memory.
    return SafeInt<size_t>(M) * MlasDivRoundup(K, BlkLen) * Q8BlkSize(BlkLen);
}

size_t
QNBitGemmPerGemmWorkspaceAlignment(
    size_t /*BlkLen*/,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE ComputeType
)
{
    return ComputeType == SQNBIT_CompInt8 ? Q8BlkAlignment() : 1;
}

// Quantizes the values of a block. They are divided by Factor or multiplied by it.
template <bool Divide>
MLAS_FORCEINLINE void
QuantizeBlockValues(
    size_t BlkLen,
    const float* A,
    v128_t Factor,
    int8_t* QuantAData
)
{
    for (size_t k = 0; k < BlkLen; k += 16) {
        v128_t V[4];
        for (size_t i = 0; i < 4; ++i) {
            const v128_t Values = wasm_v128_load(A + k + i * 4);
            const v128_t Scaled = Divide ? wasm_f32x4_div(Values, Factor) : wasm_f32x4_mul(Values, Factor);
            V[i] = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(Scaled));
        }
        wasm_v128_store(
            QuantAData + k,
            wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(V[0], V[1]), wasm_i16x8_narrow_i32x4(V[2], V[3]))
        );
    }
}

void
QuantizeBlock(
    size_t BlkLen,
    const float* A,
    std::byte* QuantA
)
{
    // Floats without a sign compare like integers, and the integer maximum is much faster on x64.
    v128_t Max = wasm_i32x4_const_splat(0);
    for (size_t k = 0; k < BlkLen; k += 4) {
        Max = wasm_i32x4_max(Max, wasm_f32x4_abs(wasm_v128_load(A + k)));
    }
    Max = wasm_i32x4_max(Max, wasm_i32x4_shuffle(Max, Max, 2, 3, 0, 1));
    Max = wasm_i32x4_max(Max, wasm_i32x4_shuffle(Max, Max, 1, 0, 3, 2));

    const float Scale = wasm_f32x4_extract_lane(Max, 0) / 127.0f;
    const float InverseScale = Scale != 0.0f ? 1.0f / Scale : 0.0f;

    Q8BlkScale(QuantA) = Scale;

    // The reciprocal of a tiny scale overflows. Divide by the scale then.
    if (InverseScale > std::numeric_limits<float>::max()) {
        QuantizeBlockValues<true>(BlkLen, A, wasm_f32x4_splat(Scale), Q8BlkData(QuantA));
    } else {
        QuantizeBlockValues<false>(BlkLen, A, wasm_f32x4_splat(InverseScale), Q8BlkData(QuantA));
    }
}

void
QuantizeARow_CompInt8(
    size_t BlkLen,
    const float* A,
    size_t CountK,
    std::byte* QuantA
)
{
    for (; CountK >= BlkLen; CountK -= BlkLen) {
        QuantizeBlock(BlkLen, A, QuantA);
        A += BlkLen;
        QuantA += Q8BlkSize(BlkLen);
    }

    if (CountK > 0) {
        constexpr size_t MaxBlkLen = 256;
        assert(BlkLen <= MaxBlkLen);

        // The kernel doesn't read the rest of the block.
        const size_t PaddedCountK = MlasDivRoundup(CountK, SubBlkLen) * SubBlkLen;
        float PaddedA[MaxBlkLen];
        std::fill_n(std::copy_n(A, CountK, PaddedA), PaddedCountK - CountK, 0.0f);
        QuantizeBlock(PaddedCountK, PaddedA, QuantA);
    }
}

//
// Quantized A data, prepared for the kernel: for every block of K, the scales and the sums of the values of each row,
// and then the values as int16. The rows are interleaved in units of SubBlkLen values.
//

template <size_t CountM>
constexpr size_t
UnpackedABlkSize(size_t BlkLen)
{
    return CountM * (sizeof(float) + sizeof(int32_t) + BlkLen * sizeof(int16_t));
}

template <size_t CountM>
void
UnpackQuantA(
    size_t BlkLen,
    const std::byte* QuantA,
    size_t CountK,
    size_t BlockCountK,
    std::byte* UnpackedA
)
{
    const size_t StrideQuantA = BlockCountK * Q8BlkSize(BlkLen);

    for (size_t k_blk = 0; k_blk < BlockCountK; ++k_blk) {
        float* Scale = reinterpret_cast<float*>(UnpackedA);
        int32_t* Sum = reinterpret_cast<int32_t*>(Scale + CountM);
        int16_t* Data = reinterpret_cast<int16_t*>(Sum + CountM);
        const size_t BlkCountK = std::min(BlkLen, CountK - k_blk * BlkLen);

        for (size_t m = 0; m < CountM; ++m) {
            const std::byte* QuantABlk = QuantA + m * StrideQuantA;
            const int8_t* QuantAData = Q8BlkData(QuantABlk);

            v128_t BlkSum = wasm_i32x4_const_splat(0);
            for (size_t k = 0; k < BlkCountK; k += SubBlkLen) {
                const v128_t V0 = wasm_i16x8_load8x8(QuantAData + k);
                const v128_t V1 = wasm_i16x8_load8x8(QuantAData + k + 8);
                int16_t* Dst = Data + k * CountM + m * SubBlkLen;
                wasm_v128_store(Dst, V0);
                wasm_v128_store(Dst + 8, V1);
                BlkSum = wasm_i32x4_add(BlkSum, wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(V0, V1)));
            }
            BlkSum = wasm_i32x4_add(BlkSum, wasm_i32x4_shuffle(BlkSum, BlkSum, 2, 3, 0, 1));

            Scale[m] = Q8BlkScale(QuantABlk);
            Sum[m] = wasm_i32x4_extract_lane(BlkSum, 0) + wasm_i32x4_extract_lane(BlkSum, 1);
        }

        QuantA += Q8BlkSize(BlkLen);
        UnpackedA += UnpackedABlkSize<CountM>(BlkLen);
    }
}

// Multiplies one value of each row of A with the values of 16 columns of B.
template <size_t CountM>
MLAS_FORCEINLINE void
AccumulateProducts(
    const int16_t* AData,
    v128_t BData,
    v128_t (&Acc)[CountM][2]
)
{
    const v128_t B0 = wasm_u16x8_extend_low_u8x16(BData);
    const v128_t B1 = wasm_u16x8_extend_high_u8x16(BData);
    for (size_t m = 0; m < CountM; ++m) {
        const v128_t A = wasm_v128_load16_splat(AData + m * SubBlkLen);
        Acc[m][0] = wasm_i16x8_add(Acc[m][0], wasm_i16x8_mul(A, B0));
        Acc[m][1] = wasm_i16x8_add(Acc[m][1], wasm_i16x8_mul(A, B1));
    }
}

//
// Computes up to 16 columns of the output for CountM rows.
//
template <size_t CountM>
void
ComputeColumns(
    size_t BlkLen,
    const std::byte* UnpackedA,
    const std::byte* PackedQuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK,
    size_t ldc,
    const float* Bias
)
{
    constexpr size_t VectorsN = PackedCountN / 4;

    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth>(BlockCountK);
    const v128_t LowMask = wasm_i8x16_const_splat(0x0F);

    v128_t Acc[CountM][VectorsN];
    for (size_t m = 0; m < CountM; ++m) {
        for (size_t i = 0; i < VectorsN; ++i) {
            Acc[m][i] = wasm_f32x4_const_splat(0.0f);
        }
    }

    std::byte ZeroPointPairs[PackedCountN]{};

    for (size_t k_blk = 0; k_blk < BlockCountK; ++k_blk) {
        const float* AScale = reinterpret_cast<const float*>(UnpackedA);
        const int32_t* ASum = reinterpret_cast<const int32_t*>(AScale + CountM);
        const int16_t* AData = reinterpret_cast<const int16_t*>(ASum + CountM);

        v128_t Sum[CountM][VectorsN];
        for (size_t m = 0; m < CountM; ++m) {
            for (size_t i = 0; i < VectorsN; ++i) {
                Sum[m][i] = wasm_i32x4_const_splat(0);
            }
        }

        const size_t BlkCountK = std::min(BlkLen, CountK - k_blk * BlkLen);
        for (size_t k = 0; k < BlkCountK; k += SubBlkLen) {
            v128_t SubBlkSum[CountM][2];
            for (size_t m = 0; m < CountM; ++m) {
                SubBlkSum[m][0] = wasm_i16x8_const_splat(0);
                SubBlkSum[m][1] = wasm_i16x8_const_splat(0);
            }

            for (size_t kk = 0; kk < SubBlkLen; kk += 2) {
                const v128_t BData = wasm_v128_load(PackedQuantBData);
                AccumulateProducts<CountM>(AData + kk, wasm_v128_and(BData, LowMask), SubBlkSum);
                AccumulateProducts<CountM>(AData + kk + 1, wasm_u8x16_shr(BData, 4), SubBlkSum);
                PackedQuantBData += PackedCountN;
            }

            for (size_t m = 0; m < CountM; ++m) {
                Sum[m][0] = wasm_i32x4_add(Sum[m][0], wasm_i32x4_extend_low_i16x8(SubBlkSum[m][0]));
                Sum[m][1] = wasm_i32x4_add(Sum[m][1], wasm_i32x4_extend_high_i16x8(SubBlkSum[m][0]));
                Sum[m][2] = wasm_i32x4_add(Sum[m][2], wasm_i32x4_extend_low_i16x8(SubBlkSum[m][1]));
                Sum[m][3] = wasm_i32x4_add(Sum[m][3], wasm_i32x4_extend_high_i16x8(SubBlkSum[m][1]));
            }
            AData += CountM * SubBlkLen;
        }

        float BScale[PackedCountN]{};
        for (size_t n = 0; n < CountN; ++n) {
            BScale[n] = QuantBScale[n * BlockCountK + k_blk];
        }

        // Two blocks share a byte of zero points.
        v128_t BZeroPoint = wasm_i8x16_const_splat(8);
        if (QuantBZeroPoint != nullptr) {
            if (k_blk % 2 == 0) {
                for (size_t n = 0; n < CountN; ++n) {
                    ZeroPointPairs[n] = QuantBZeroPoint[n * StrideQuantBZeroPoint + k_blk / 2];
                }
                BZeroPoint = wasm_v128_and(wasm_v128_load(ZeroPointPairs), LowMask);
            } else {
                BZeroPoint = wasm_u8x16_shr(wasm_v128_load(ZeroPointPairs), 4);
            }
        }
        const v128_t BZeroPoint0 = wasm_u16x8_extend_low_u8x16(BZeroPoint);
        const v128_t BZeroPoint1 = wasm_u16x8_extend_high_u8x16(BZeroPoint);
        const v128_t BZeroPoint32[VectorsN] = {
            wasm_u32x4_extend_low_u16x8(BZeroPoint0), wasm_u32x4_extend_high_u16x8(BZeroPoint0),
            wasm_u32x4_extend_low_u16x8(BZeroPoint1), wasm_u32x4_extend_high_u16x8(BZeroPoint1)
        };

        // sum(a * (b - zp)) = sum(a * b) - zp * sum(a)
        for (size_t i = 0; i < VectorsN; ++i) {
            const v128_t Scale = wasm_v128_load(BScale + i * 4);
            for (size_t m = 0; m < CountM; ++m) {
                const v128_t Correction = wasm_i32x4_mul(BZeroPoint32[i], wasm_i32x4_splat(ASum[m]));
                const v128_t Value = wasm_f32x4_convert_i32x4(wasm_i32x4_sub(Sum[m][i], Correction));
                const v128_t ValueScale = wasm_f32x4_mul(Scale, wasm_f32x4_splat(AScale[m]));
                Acc[m][i] = wasm_f32x4_add(Acc[m][i], wasm_f32x4_mul(Value, ValueScale));
            }
        }

        UnpackedA += UnpackedABlkSize<CountM>(BlkLen);
    }

    for (size_t m = 0; m < CountM; ++m) {
        float Result[PackedCountN];
        for (size_t i = 0; i < VectorsN; ++i) {
            wasm_v128_store(Result + i * 4, Acc[m][i]);
        }
        for (size_t n = 0; n < CountN; ++n) {
            C[m * ldc + n] = Result[n] + (Bias == nullptr ? 0.0f : Bias[n]);
        }
    }
}

template <size_t CountM>
void
ComputeRows(
    size_t BlkLen,
    const std::byte* QuantA,
    const std::byte* PackedQuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK,
    size_t ldc,
    const float* Bias
)
{
    MlasThreadedBufAlloc(BlockCountK * UnpackedABlkSize<CountM>(BlkLen));
    std::byte* UnpackedA = reinterpret_cast<std::byte*>(ThreadedBufHolder.get());
    UnpackQuantA<CountM>(BlkLen, QuantA, CountK, BlockCountK, UnpackedA);

    const size_t StrideQuantBData = BlockCountK * MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen);
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth>(BlockCountK);

    for (size_t n = 0; n < CountN; n += PackedCountN) {
        ComputeColumns<CountM>(
            BlkLen, UnpackedA,
            PackedQuantBData + n * StrideQuantBData,
            QuantBScale + n * BlockCountK,
            QuantBZeroPoint == nullptr ? nullptr : QuantBZeroPoint + n * StrideQuantBZeroPoint,
            C + n, std::min(CountN - n, PackedCountN), CountK, BlockCountK, ldc,
            Bias == nullptr ? nullptr : Bias + n
        );
    }
}

size_t
SQ4BitGemmKernel_CompInt8(
    size_t BlkLen,
    const std::byte* QuantA,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK,
    size_t ldc,
    const float* Bias
)
{
    const size_t RowsHandled = CountM >= 4 ? 4 : 1;
    const auto ComputeRowsFn = RowsHandled == 4 ? ComputeRows<4> : ComputeRows<1>;
    ComputeRowsFn(BlkLen, QuantA, QuantBData, QuantBScale, QuantBZeroPoint, C, CountN, CountK, BlockCountK, ldc, Bias);
    return RowsHandled;
}

//
// Float compute type. The packed data of B is the same as for the int8 compute type.
//

// Scales and zero points of one block for 16 columns. Missing columns get a scale of zero.
struct BlockParams {
    v128_t Scale[PackedCountN / 4];
    v128_t ZeroPoint;
};

MLAS_FORCEINLINE BlockParams
LoadBlockParams(
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    size_t CountN,
    size_t BlockCountK,
    size_t k_blk
)
{
    BlockParams Params;

    float Scale[PackedCountN]{};
    for (size_t n = 0; n < CountN; ++n) {
        Scale[n] = QuantBScale[n * BlockCountK + k_blk];
    }
    for (size_t i = 0; i < PackedCountN / 4; ++i) {
        Params.Scale[i] = wasm_v128_load(Scale + i * 4);
    }

    Params.ZeroPoint = wasm_i8x16_const_splat(8);
    if (QuantBZeroPoint != nullptr) {
        const size_t Stride = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth>(BlockCountK);
        uint8_t ZeroPoint[PackedCountN]{};
        for (size_t n = 0; n < CountN; ++n) {
            const uint8_t Pair = std::to_integer<uint8_t>(QuantBZeroPoint[n * Stride + k_blk / 2]);
            ZeroPoint[n] = k_blk % 2 == 0 ? Pair & 0x0F : Pair >> 4;
        }
        Params.ZeroPoint = wasm_v128_load(ZeroPoint);
    }

    return Params;
}

// Converts the 4-bit values of one row of B, 16 columns, to float without the scale.
MLAS_FORCEINLINE void
ConvertBRow(v128_t BData, v128_t ZeroPoint, v128_t (&Values)[PackedCountN / 4])
{
    const v128_t B = wasm_i8x16_sub(BData, ZeroPoint);
    const v128_t B0 = wasm_i16x8_extend_low_i8x16(B);
    const v128_t B1 = wasm_i16x8_extend_high_i8x16(B);
    Values[0] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(B0));
    Values[1] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(B0));
    Values[2] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(B1));
    Values[3] = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(B1));
}

// Calls Fn(k, Values) for the first CountK rows of a block.
template <typename Function>
MLAS_FORCEINLINE void
ForEachBRow(const std::byte* PackedQuantBData, v128_t ZeroPoint, size_t CountK, Function&& Fn)
{
    const v128_t LowMask = wasm_i8x16_const_splat(0x0F);
    v128_t Values[PackedCountN / 4];

    size_t k = 0;
    for (; k + 2 <= CountK; k += 2) {
        const v128_t BData = wasm_v128_load(PackedQuantBData);
        ConvertBRow(wasm_v128_and(BData, LowMask), ZeroPoint, Values);
        Fn(k, Values);
        ConvertBRow(wasm_u8x16_shr(BData, 4), ZeroPoint, Values);
        Fn(k + 1, Values);
        PackedQuantBData += PackedCountN;
    }
    if (k < CountK) {
        ConvertBRow(wasm_v128_and(wasm_v128_load(PackedQuantBData), LowMask), ZeroPoint, Values);
        Fn(k, Values);
    }
}

void
SQ4BitGemmM1Kernel_CompFp32(
    size_t BlkLen,
    const float* A,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK,
    const float* Bias
)
{
    const size_t BlkDataSize = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen);
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth>(BlockCountK);

    for (size_t n = 0; n < CountN; n += PackedCountN) {
        const size_t Columns = std::min(CountN - n, PackedCountN);
        const std::byte* BData = QuantBData + n * BlockCountK * BlkDataSize;
        const float* BScale = QuantBScale + n * BlockCountK;
        const std::byte* BZeroPoint =
            QuantBZeroPoint == nullptr ? nullptr : QuantBZeroPoint + n * StrideQuantBZeroPoint;

        v128_t Acc0 = wasm_f32x4_const_splat(0.0f);
        v128_t Acc1 = Acc0, Acc2 = Acc0, Acc3 = Acc0;

        for (size_t k_blk = 0; k_blk < BlockCountK; ++k_blk) {
            const size_t k = k_blk * BlkLen;
            const BlockParams Params = LoadBlockParams(BScale, BZeroPoint, Columns, BlockCountK, k_blk);

            v128_t Sum0 = wasm_f32x4_const_splat(0.0f);
            v128_t Sum1 = Sum0, Sum2 = Sum0, Sum3 = Sum0;
            ForEachBRow(BData, Params.ZeroPoint, std::min(CountK - k, BlkLen), [&](size_t kk, const v128_t(&V)[4]) {
                const v128_t AValue = wasm_v128_load32_splat(A + k + kk);
                Sum0 = wasm_f32x4_add(Sum0, wasm_f32x4_mul(AValue, V[0]));
                Sum1 = wasm_f32x4_add(Sum1, wasm_f32x4_mul(AValue, V[1]));
                Sum2 = wasm_f32x4_add(Sum2, wasm_f32x4_mul(AValue, V[2]));
                Sum3 = wasm_f32x4_add(Sum3, wasm_f32x4_mul(AValue, V[3]));
            });

            Acc0 = wasm_f32x4_add(Acc0, wasm_f32x4_mul(Sum0, Params.Scale[0]));
            Acc1 = wasm_f32x4_add(Acc1, wasm_f32x4_mul(Sum1, Params.Scale[1]));
            Acc2 = wasm_f32x4_add(Acc2, wasm_f32x4_mul(Sum2, Params.Scale[2]));
            Acc3 = wasm_f32x4_add(Acc3, wasm_f32x4_mul(Sum3, Params.Scale[3]));
            BData += PackedCountN * BlkDataSize;
        }

        float Result[PackedCountN];
        wasm_v128_store(Result, Acc0);
        wasm_v128_store(Result + 4, Acc1);
        wasm_v128_store(Result + 8, Acc2);
        wasm_v128_store(Result + 12, Acc3);

        // Scaling the sum of each block is faster, but the sum can overflow when the result still fits in a float.
        // Compute such columns again with B scaled first. Infinity and NaN in the inputs end up here too.
        if (!std::all_of(Result, Result + Columns, [](float Value) { return std::isfinite(Value); })) {
            std::fill_n(Result, PackedCountN, 0.0f);
            for (size_t k_blk = 0; k_blk < BlockCountK; ++k_blk) {
                const size_t k = k_blk * BlkLen;
                const BlockParams Params = LoadBlockParams(BScale, BZeroPoint, Columns, BlockCountK, k_blk);
                const std::byte* Block = QuantBData + (n * BlockCountK + k_blk * PackedCountN) * BlkDataSize;
                ForEachBRow(Block, Params.ZeroPoint, std::min(CountK - k, BlkLen), [&](size_t kk, const v128_t(&V)[4]) {
                    const v128_t AValue = wasm_v128_load32_splat(A + k + kk);
                    for (size_t i = 0; i < 4; ++i) {
                        const v128_t Product = wasm_f32x4_mul(AValue, wasm_f32x4_mul(V[i], Params.Scale[i]));
                        wasm_v128_store(Result + i * 4, wasm_f32x4_add(wasm_v128_load(Result + i * 4), Product));
                    }
                });
            }
        }

        for (size_t i = 0; i < Columns; ++i) {
            C[n + i] = Result[i] + (Bias == nullptr ? 0.0f : Bias[n + i]);
        }
    }
}

void
SQ4BitBlkDequantBForSgemm_CompFp32(
    size_t BlkLen,
    float* FpData,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK
)
{
    const size_t BlkDataSize = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen);
    const size_t StrideQuantBZeroPoint = MlasQNBitZeroPointsForBlksSizeInBytes<BlkBitWidth>(BlockCountK);

    for (size_t n = 0; n < CountN; n += PackedCountN) {
        const size_t Columns = std::min(CountN - n, PackedCountN);
        const std::byte* BData = QuantBData + n * BlockCountK * BlkDataSize;
        const float* BScale = QuantBScale + n * BlockCountK;
        const std::byte* BZeroPoint =
            QuantBZeroPoint == nullptr ? nullptr : QuantBZeroPoint + n * StrideQuantBZeroPoint;

        for (size_t k_blk = 0; k_blk < BlockCountK; ++k_blk) {
            const size_t Rows = std::min(CountK - k_blk * BlkLen, BlkLen);
            const BlockParams Params = LoadBlockParams(BScale, BZeroPoint, Columns, BlockCountK, k_blk);
            ForEachBRow(BData, Params.ZeroPoint, Rows, [&](size_t kk, const v128_t(&V)[4]) {
                for (size_t i = 0; i < 4; ++i) {
                    wasm_v128_store(FpData + kk * PackedCountN + i * 4, wasm_f32x4_mul(V[i], Params.Scale[i]));
                }
            });
            FpData += Rows * PackedCountN;
            BData += PackedCountN * BlkDataSize;
        }
    }
}

}  // namespace

const MLAS_QNBIT_GEMM_DISPATCH MlasSQNBitGemmDispatchWasmSimd = []() {
    MLAS_QNBIT_GEMM_DISPATCH d;
    d.Q4BitGemmPackQuantBDataSize = Q4BitGemmPackQuantBDataSize;
    d.SQ4BitGemmPackQuantBData = SQ4BitGemmPackQuantBData;
    d.QNBitGemmPerGemmWorkspaceSize = QNBitGemmPerGemmWorkspaceSize;
    d.QNBitGemmPerGemmWorkspaceAlignment = QNBitGemmPerGemmWorkspaceAlignment;
    d.SQ4BitGemmM1Kernel_CompFp32 = SQ4BitGemmM1Kernel_CompFp32;
    d.SQ4BitBlkDequantBForSgemm_CompFp32 = SQ4BitBlkDequantBForSgemm_CompFp32;
    d.SQ4BitGemmKernel_CompInt8 = SQ4BitGemmKernel_CompInt8;
    d.QuantizeARow_CompInt8 = QuantizeARow_CompInt8;
    return d;
}();
