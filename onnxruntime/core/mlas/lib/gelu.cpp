/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    gelu.cpp

Abstract:

    This module implements routines to compute the exact Gelu function.

--*/

#include <numbers>

#include "mlasi.h"

void
MLASCALL
MlasGeluErfKernel(
    const float* Input,
    float* Output,
    size_t N
    )
{
    // This kernel is not buffer alias safe because it is implemented in
    // multiple passes: first scale Input into Output, then apply erf in place,
    // and finally combine that intermediate with the original Input values.
    // Callers must guarantee that Input and Output do not overlap (see mlas.h for aliasing requirements).
    for (size_t i = 0; i < N; ++i) {
        Output[i] = Input[i] * (1.0f / std::numbers::sqrt2_v<float>);
    }

    MlasComputeErf(Output, Output, N);

    for (size_t i = 0; i < N; ++i) {
        Output[i] = 0.5f * Input[i] * (Output[i] + 1.0f);
    }

    //
    // For negative x, 1 + erf(x / sqrt(2)) cancels: the relative error grows as x
    // decreases and the result is exactly 0 below x = -5.55. Recompute the outputs
    // with x < -1.31 from erfc(t) = u * exp(P(2u - 1) - t * t), t = -x / sqrt(2),
    // u = 1 / (1 + t / 2), P fitted for t in [0.92, 10]. Those inputs are gathered in
    // blocks so that the cost follows their count.
    //

    constexpr float ErfcTailP[] = {-1.338173286e-03f, 2.021177206e-03f, 8.604870178e-03f, -9.936149232e-03f,
                                   -4.687948897e-02f, 4.734685272e-02f, 6.726428866e-01f, -6.717941165e-01f};
    constexpr size_t BlockSize = 256;
    size_t Index[BlockSize + 1];
    float T[BlockSize + 1];
    float U[BlockSize];
    float Q[BlockSize];

    size_t i = 0;
    while (i < N) {
        size_t Count = 0;
        for (; i < N && Count < BlockSize; ++i) {
            // branch free gather: always write, advance only for tail inputs
            Index[Count] = i;
            T[Count] = -Input[i] * (1.0f / std::numbers::sqrt2_v<float>);
            Count += (Input[i] < -1.31f) ? 1 : 0;
        }

        if (Count == 0) {
            continue;
        }

        for (size_t j = 0; j < Count; ++j) {
            const float t = T[j];
            const float u = 1.0f / (1.0f + 0.5f * t);
            const float w = 2.0f * u - 1.0f;
            float p = ErfcTailP[0];
            for (size_t k = 1; k < std::size(ErfcTailP); ++k) {
                p = p * w + ErfcTailP[k];
            }
            U[j] = u;
            Q[j] = p - t * t;
        }

#if defined(MLAS_USE_SVE)
        // The SVE exp kernel returns 0 below -86.64, where GELU is still a normal float (x = -13.1 gives
        // Q = -86.88), and uses expf for a single element: the generic kernel covers the full range.
        MlasComputeExpF32Kernel(Q, Q, Count);
#else
        MlasComputeExp(Q, Q, Count);
#endif

        for (size_t j = 0; j < Count; ++j) {
            Output[Index[j]] = 0.5f * Input[Index[j]] * (U[j] * Q[j]);
        }
    }
}

void
MLASCALL
MlasComputeGeluErf(
    const float* Input,
    float* Output,
    size_t N
    )
{
#if defined(MLAS_TARGET_AMD64) || defined(MLAS_TARGET_RISCV64)
    // TODO: Add an intermediate fused AVX2/FMA3 GELU(erf) path on AMD64.
    // Today the dispatch jumps from the generic multi-pass implementation to
    // AVX512F, so non-AVX512 x64 machines fall back to the generic kernel.
    GetMlasPlatform().GeluErfKernelRoutine(Input, Output, N);
#else
    MlasGeluErfKernel(Input, Output, N);
#endif
}

void
MLASCALL
MlasComputeFP16Gelu(const MLAS_FP16* input,
                    MLAS_FP16* output,
                    MLAS_FP16* temp,
                    size_t count,
                    MLAS_GELU_ALGORITHM algo)
{
    if(GetMlasPlatform().GeluFP16KernelRoutine){
        GetMlasPlatform().GeluFP16KernelRoutine(input, output, temp, count, algo);
        return;
    }
    MLAS_UNREFERENCED_PARAMETER(temp); // 'temp' is only used by vectorized kernel implementations and it is unused in the scalar fallback path.
    for (size_t i = 0; i < count; ++i) {
        float x = static_cast<float>(input[i]);
        float gelu_val;

        if (algo == MlasGeluTanh) {
            // GELU approximation (tanh)
            const float B = 0.7978845608f;
            const float C = 0.044715f * B;
            float tanh_arg = x * (B + C * x * x);
            // 0.5 * (1 + tanh(a)) = 1 / (1 + exp(-2a)), which does not cancel for negative x
            gelu_val = x / (1.0f + std::exp(-2.0f * tanh_arg));
        } else {
            // GELU exact (erf)
            gelu_val = 0.5f * x * std::erfc(-x * (1.0f / std::numbers::sqrt2_v<float>));
        }

        output[i] = MLAS_FP16(gelu_val);
    }
}