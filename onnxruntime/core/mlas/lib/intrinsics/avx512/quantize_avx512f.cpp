/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    quantize_avx512f.cpp

Abstract:

    This module implements routines to quantize buffers with AVX512F instructions.

    For quantization formula as specified in the ONNX operator documentation is:

        Output = Saturate(RoundToEven(Input / Scale) + ZeroPoint)

--*/

#include "mlasi.h"

#ifndef _MM_K0_REG16
#define _MM_K0_REG16 0xffff
#endif

//
// QuantizeLinear implementation using AVX512 intrinsics.
//

template <typename OutputType>
void
MLASCALL
MlasQuantizeLinearAvx512F(
    const float* Input,
    OutputType* Output,
    size_t N,
    float Scale,
    OutputType ZeroPoint
    )
/*++

Routine Description:

    This routine quantizes the input buffer using the supplied quantization
    parameters with AVX512 instructions.

Arguments:

    Input - Supplies the input buffer.

    Output - Supplies the output buffer.

    N - Supplies the number of elements to process.

    Scale - Supplies the quantization scale.

    ZeroPoint - Supplies the quantization zero point value.

Return Value:

    None.

--*/
{
    constexpr int32_t MinimumValue = std::numeric_limits<OutputType>::min();
    constexpr int32_t MaximumValue = std::numeric_limits<OutputType>::max();

    auto ScaleVector = _mm512_set1_ps(Scale);
    auto MinimumValueVector = _mm512_set1_ps(float(MinimumValue - static_cast<int32_t>(ZeroPoint)));
    auto MaximumValueVector = _mm512_set1_ps(float(MaximumValue - static_cast<int32_t>(ZeroPoint)));
    auto ZeroPointVector = _mm512_set1_epi32(static_cast<int32_t>(ZeroPoint));

    auto store_16 = [](OutputType* dst, __mmask16 mask, __m512i vec) {
        if constexpr (sizeof(OutputType) == 1) {
            _mm512_mask_cvtepi32_storeu_epi8(dst, mask, vec);
        } else {
            static_assert(sizeof(OutputType) == 2);
            _mm512_mask_cvtepi32_storeu_epi16(dst, mask, vec);
        }
    };

    while (N >= 64) {

        auto FloatVector0 = _mm512_loadu_ps(Input);
        auto FloatVector1 = _mm512_loadu_ps(Input + 16);
        auto FloatVector2 = _mm512_loadu_ps(Input + 32);
        auto FloatVector3 = _mm512_loadu_ps(Input + 48);

        FloatVector0 = _mm512_div_ps(FloatVector0, ScaleVector);
        FloatVector1 = _mm512_div_ps(FloatVector1, ScaleVector);
        FloatVector2 = _mm512_div_ps(FloatVector2, ScaleVector);
        FloatVector3 = _mm512_div_ps(FloatVector3, ScaleVector);

        FloatVector0 = _mm512_max_ps(FloatVector0, MinimumValueVector);
        FloatVector1 = _mm512_max_ps(FloatVector1, MinimumValueVector);
        FloatVector2 = _mm512_max_ps(FloatVector2, MinimumValueVector);
        FloatVector3 = _mm512_max_ps(FloatVector3, MinimumValueVector);

        FloatVector0 = _mm512_min_ps(FloatVector0, MaximumValueVector);
        FloatVector1 = _mm512_min_ps(FloatVector1, MaximumValueVector);
        FloatVector2 = _mm512_min_ps(FloatVector2, MaximumValueVector);
        FloatVector3 = _mm512_min_ps(FloatVector3, MaximumValueVector);

        auto IntegerVector0 = _mm512_cvtps_epi32(FloatVector0);
        auto IntegerVector1 = _mm512_cvtps_epi32(FloatVector1);
        auto IntegerVector2 = _mm512_cvtps_epi32(FloatVector2);
        auto IntegerVector3 = _mm512_cvtps_epi32(FloatVector3);

        IntegerVector0 = _mm512_add_epi32(IntegerVector0, ZeroPointVector);
        IntegerVector1 = _mm512_add_epi32(IntegerVector1, ZeroPointVector);
        IntegerVector2 = _mm512_add_epi32(IntegerVector2, ZeroPointVector);
        IntegerVector3 = _mm512_add_epi32(IntegerVector3, ZeroPointVector);

        store_16(Output, _MM_K0_REG16, IntegerVector0);
        store_16(Output + 16, _MM_K0_REG16, IntegerVector1);
        store_16(Output + 32, _MM_K0_REG16, IntegerVector2);
        store_16(Output + 48, _MM_K0_REG16, IntegerVector3);

        Input += 64;
        Output += 64;
        N -= 64;
    }

    while (N >= 16) {
        auto FloatVector = _mm512_loadu_ps(Input);
        FloatVector = _mm512_div_ps(FloatVector, ScaleVector);
        FloatVector = _mm512_max_ps(FloatVector, MinimumValueVector);
        FloatVector = _mm512_min_ps(FloatVector, MaximumValueVector);

        auto IntegerVector = _mm512_cvtps_epi32(FloatVector);
        IntegerVector = _mm512_add_epi32(IntegerVector, ZeroPointVector);

        store_16(Output, _MM_K0_REG16, IntegerVector);

        Input += 16;
        Output += 16;
        N -= 16;
    }

    if (N > 0) {
        __mmask16 mask = uint16_t((uint32_t(1) << N) - uint32_t(1));
        auto FloatVector = _mm512_maskz_loadu_ps(mask, Input);
        FloatVector = _mm512_div_ps(FloatVector, ScaleVector);
        FloatVector = _mm512_max_ps(FloatVector, MinimumValueVector);
        FloatVector = _mm512_min_ps(FloatVector, MaximumValueVector);

        auto IntegerVector = _mm512_cvtps_epi32(FloatVector);
        IntegerVector = _mm512_add_epi32(IntegerVector, ZeroPointVector);

        store_16(Output, mask, IntegerVector);
    }
}

void
MLASCALL
MlasQuantizeLinearU8KernelAvx512F(
    const float* Input,
    uint8_t* Output,
    size_t N,
    float Scale,
    uint8_t ZeroPoint
    )
{
    MlasQuantizeLinearAvx512F<uint8_t>(Input, Output, N, Scale, ZeroPoint);
}

void
MLASCALL
MlasQuantizeLinearS8KernelAvx512F(
    const float* Input,
    int8_t* Output,
    size_t N,
    float Scale,
    int8_t ZeroPoint
    )
{
    MlasQuantizeLinearAvx512F<int8_t>(Input, Output, N, Scale, ZeroPoint);
}

void
MLASCALL
MlasQuantizeLinearU16KernelAvx512F(
    const float* Input,
    uint16_t* Output,
    size_t N,
    float Scale,
    uint16_t ZeroPoint
    )
{
    MlasQuantizeLinearAvx512F<uint16_t>(Input, Output, N, Scale, ZeroPoint);
}

void
MLASCALL
MlasQuantizeLinearS16KernelAvx512F(
    const float* Input,
    int16_t* Output,
    size_t N,
    float Scale,
    int16_t ZeroPoint
    )
{
    MlasQuantizeLinearAvx512F<int16_t>(Input, Output, N, Scale, ZeroPoint);
}

//
// DequantizeLinear implementations using AVX-512F instructions.
//

template <typename InputType>
MLAS_FORCEINLINE
__m512i
MlasLoad16ToI32Avx512F(const InputType* Input);

template <>
MLAS_FORCEINLINE
__m512i
MlasLoad16ToI32Avx512F<int8_t>(const int8_t* Input)
{
    return _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(Input)));
}

template <>
MLAS_FORCEINLINE
__m512i
MlasLoad16ToI32Avx512F<uint8_t>(const uint8_t* Input)
{
    return _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(Input)));
}

template <>
MLAS_FORCEINLINE
__m512i
MlasLoad16ToI32Avx512F<int16_t>(const int16_t* Input)
{
    return _mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(Input)));
}

template <>
MLAS_FORCEINLINE
__m512i
MlasLoad16ToI32Avx512F<uint16_t>(const uint16_t* Input)
{
    return _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(Input)));
}

template <typename InputType>
static
void
MlasDequantizeLinearAvx512F(
    const InputType* Input,
    float* Output,
    size_t N,
    float Scale,
    InputType ZeroPoint
    )
{
    const __m512 ScaleVector = _mm512_set1_ps(Scale);
    const __m512i ZeroPointVector = _mm512_set1_epi32(static_cast<int32_t>(ZeroPoint));

    while (N >= 64) {
        __m512i v0 = _mm512_sub_epi32(MlasLoad16ToI32Avx512F(Input), ZeroPointVector);
        __m512i v1 = _mm512_sub_epi32(MlasLoad16ToI32Avx512F(Input + 16), ZeroPointVector);
        __m512i v2 = _mm512_sub_epi32(MlasLoad16ToI32Avx512F(Input + 32), ZeroPointVector);
        __m512i v3 = _mm512_sub_epi32(MlasLoad16ToI32Avx512F(Input + 48), ZeroPointVector);

        _mm512_storeu_ps(Output, _mm512_mul_ps(_mm512_cvtepi32_ps(v0), ScaleVector));
        _mm512_storeu_ps(Output + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(v1), ScaleVector));
        _mm512_storeu_ps(Output + 32, _mm512_mul_ps(_mm512_cvtepi32_ps(v2), ScaleVector));
        _mm512_storeu_ps(Output + 48, _mm512_mul_ps(_mm512_cvtepi32_ps(v3), ScaleVector));

        Input += 64;
        Output += 64;
        N -= 64;
    }

    while (N >= 16) {
        __m512i v0 = _mm512_sub_epi32(MlasLoad16ToI32Avx512F(Input), ZeroPointVector);
        _mm512_storeu_ps(Output, _mm512_mul_ps(_mm512_cvtepi32_ps(v0), ScaleVector));
        Input += 16;
        Output += 16;
        N -= 16;
    }

    const int32_t zp = static_cast<int32_t>(ZeroPoint);
    for (size_t i = 0; i < N; ++i) {
        Output[i] = static_cast<float>(static_cast<int32_t>(Input[i]) - zp) * Scale;
    }
}

void
MLASCALL
MlasDequantizeLinearS8KernelAvx512F(
    const int8_t* Input,
    float* Output,
    size_t N,
    float Scale,
    int8_t ZeroPoint
    )
{
    MlasDequantizeLinearAvx512F<int8_t>(Input, Output, N, Scale, ZeroPoint);
}

void
MLASCALL
MlasDequantizeLinearU8KernelAvx512F(
    const uint8_t* Input,
    float* Output,
    size_t N,
    float Scale,
    uint8_t ZeroPoint
    )
{
    MlasDequantizeLinearAvx512F<uint8_t>(Input, Output, N, Scale, ZeroPoint);
}

void
MLASCALL
MlasDequantizeLinearS16KernelAvx512F(
    const int16_t* Input,
    float* Output,
    size_t N,
    float Scale,
    int16_t ZeroPoint
    )
{
    MlasDequantizeLinearAvx512F<int16_t>(Input, Output, N, Scale, ZeroPoint);
}

void
MLASCALL
MlasDequantizeLinearU16KernelAvx512F(
    const uint16_t* Input,
    float* Output,
    size_t N,
    float Scale,
    uint16_t ZeroPoint
    )
{
    MlasDequantizeLinearAvx512F<uint16_t>(Input, Output, N, Scale, ZeroPoint);
}

void
MLASCALL
MlasDequantizeLinearS4KernelAvx512F(
    const uint8_t* Input,
    float* Output,
    size_t N,
    float Scale,
    int8_t ZeroPoint
    )
{
    const __m512 ScaleVector = _mm512_set1_ps(Scale);
    const __m512i ZeroPointVector = _mm512_set1_epi32(static_cast<int32_t>(ZeroPoint));
    constexpr __mmask16 kOddMask = 0xAAAA;

    auto unpack_s4_16 = [](const uint8_t* ptr) -> __m512i {
        __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
        __m128i dup16 = _mm_unpacklo_epi8(raw8, raw8);
        __m512i v32 = _mm512_cvtepu8_epi32(dup16);
        __m512i sh = _mm512_mask_slli_epi32(_mm512_slli_epi32(v32, 28), kOddMask, v32, 24);
        return _mm512_srai_epi32(sh, 28);
    };

    while (N >= 64) {
        __m512i v0 = _mm512_sub_epi32(unpack_s4_16(Input), ZeroPointVector);
        __m512i v1 = _mm512_sub_epi32(unpack_s4_16(Input + 8), ZeroPointVector);
        __m512i v2 = _mm512_sub_epi32(unpack_s4_16(Input + 16), ZeroPointVector);
        __m512i v3 = _mm512_sub_epi32(unpack_s4_16(Input + 24), ZeroPointVector);

        _mm512_storeu_ps(Output, _mm512_mul_ps(_mm512_cvtepi32_ps(v0), ScaleVector));
        _mm512_storeu_ps(Output + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(v1), ScaleVector));
        _mm512_storeu_ps(Output + 32, _mm512_mul_ps(_mm512_cvtepi32_ps(v2), ScaleVector));
        _mm512_storeu_ps(Output + 48, _mm512_mul_ps(_mm512_cvtepi32_ps(v3), ScaleVector));

        Input += 32;
        Output += 64;
        N -= 64;
    }

    while (N >= 16) {
        __m512i v0 = _mm512_sub_epi32(unpack_s4_16(Input), ZeroPointVector);
        _mm512_storeu_ps(Output, _mm512_mul_ps(_mm512_cvtepi32_ps(v0), ScaleVector));
        Input += 8;
        Output += 16;
        N -= 16;
    }

    if (N > 0) {
        MlasDequantizeLinearS4Kernel(Input, Output, N, Scale, ZeroPoint);
    }
}

void
MLASCALL
MlasDequantizeLinearU4KernelAvx512F(
    const uint8_t* Input,
    float* Output,
    size_t N,
    float Scale,
    uint8_t ZeroPoint
    )
{
    const __m512 ScaleVector = _mm512_set1_ps(Scale);
    const __m512i ZeroPointVector = _mm512_set1_epi32(static_cast<int32_t>(ZeroPoint));
    const __m512i LowNibbleMask = _mm512_set1_epi32(0x0F);
    constexpr __mmask16 kOddMask = 0xAAAA;

    auto unpack_u4_16 = [&](const uint8_t* ptr) -> __m512i {
        __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
        __m128i dup16 = _mm_unpacklo_epi8(raw8, raw8);
        __m512i v32 = _mm512_cvtepu8_epi32(dup16);
        __m512i shifted = _mm512_mask_srli_epi32(v32, kOddMask, v32, 4);
        return _mm512_and_si512(shifted, LowNibbleMask);
    };

    while (N >= 64) {
        __m512i v0 = _mm512_sub_epi32(unpack_u4_16(Input), ZeroPointVector);
        __m512i v1 = _mm512_sub_epi32(unpack_u4_16(Input + 8), ZeroPointVector);
        __m512i v2 = _mm512_sub_epi32(unpack_u4_16(Input + 16), ZeroPointVector);
        __m512i v3 = _mm512_sub_epi32(unpack_u4_16(Input + 24), ZeroPointVector);

        _mm512_storeu_ps(Output, _mm512_mul_ps(_mm512_cvtepi32_ps(v0), ScaleVector));
        _mm512_storeu_ps(Output + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(v1), ScaleVector));
        _mm512_storeu_ps(Output + 32, _mm512_mul_ps(_mm512_cvtepi32_ps(v2), ScaleVector));
        _mm512_storeu_ps(Output + 48, _mm512_mul_ps(_mm512_cvtepi32_ps(v3), ScaleVector));

        Input += 32;
        Output += 64;
        N -= 64;
    }

    while (N >= 16) {
        __m512i v0 = _mm512_sub_epi32(unpack_u4_16(Input), ZeroPointVector);
        _mm512_storeu_ps(Output, _mm512_mul_ps(_mm512_cvtepi32_ps(v0), ScaleVector));
        Input += 8;
        Output += 16;
        N -= 16;
    }

    if (N > 0) {
        MlasDequantizeLinearU4Kernel(Input, Output, N, Scale, ZeroPoint);
    }
}
