/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    logistic.cpp

Abstract:

    This module implements routines to compute the logistic function.

    The generic kernel uses a bounded exponential to preserve the negative tail.
    Platform-specific kernels may use different approximations.

--*/

#include "mlasi.h"
#include "elementwise_constants.h"
#include "exp.h"

//
// Bundles the floating point constants for use by kernels written in assembly.
//

MLAS_INTERNAL_DATA const MLAS_LOGISTIC_CONSTANTS MlasLogisticConstants = {
    -18.0f,
    18.0f,
    4.37031012579801e-11f,
    1.15627324459942e-07f,
    6.08574864600143e-05f,
    8.51377133304701e-03f,
    2.48287947061529e-01f,
    6.10247389755681e-13f,
    5.76102136993427e-09f,
    6.29106785017040e-06f,
    1.70198817374094e-03f,
    1.16817656904453e-01f,
    9.93151921023180e-01f,
    0.5f,
};

void
MLASCALL
MlasLogisticKernel(
    const float* Input,
    float* Output,
    size_t N
    )
/*++

Routine Description:

    This routine implements the generic kernel for the logistic function.

Arguments:

    Input - Supplies the input buffer.

    Output - Supplies the output buffer.

    N - Supplies the number of elements to process.

Return Value:

    None.

--*/
{
    const auto Zero = MlasZeroFloat32x4();
    const auto One = MlasBroadcastFloat32x4(1.0f);
    const auto SignBit = MlasBroadcastFloat32x4(-0.0f);
    const auto Compute = [&](MLAS_FLOAT32X4 Value) {
        const auto Exp = MlasComputeExpVector(MlasOrFloat32x4(Value, SignBit));

        // Compute the smaller ratio to avoid negative-tail cancellation and premature
        // positive saturation from rounding 1 + exp(-x).
        const auto Ratio = MlasDivideFloat32x4(Exp, MlasAddFloat32x4(One, Exp));
        return MlasBlendFloat32x4(Ratio, MlasSubtractFloat32x4(One, Ratio),
                                 MlasGreaterThanFloat32x4(Value, Zero));
    };

    while (N >= 16) {
        const auto Result0 = Compute(MlasLoadFloat32x4(Input));
        const auto Result1 = Compute(MlasLoadFloat32x4(Input + 4));
        const auto Result2 = Compute(MlasLoadFloat32x4(Input + 8));
        const auto Result3 = Compute(MlasLoadFloat32x4(Input + 12));
        MlasStoreFloat32x4(Output, Result0);
        MlasStoreFloat32x4(Output + 4, Result1);
        MlasStoreFloat32x4(Output + 8, Result2);
        MlasStoreFloat32x4(Output + 12, Result3);
        Input += 16;
        Output += 16;
        N -= 16;
    }

    while (N >= 4) {
        MlasStoreFloat32x4(Output, Compute(MlasLoadFloat32x4(Input)));
        Input += 4;
        Output += 4;
        N -= 4;
    }

    while (N > 0) {
        const float Value = *Input++;
        const float Exp = std::exp(-std::abs(Value));
        const float Ratio = Exp / (1.0f + Exp);
        *Output++ = Value > 0.0f ? 1.0f - Ratio : Ratio;
        N -= 1;
    }
}

void
MLASCALL
MlasComputeLogistic(
    const float* Input,
    float* Output,
    size_t N
    )
/*++

Routine Description:

    This routine computes the logistic function.

Arguments:

    Input - Supplies the input buffer.

    Output - Supplies the output buffer.

    N - Supplies the number of elements to process.

Return Value:

    None.

--*/
{
#if defined(MLAS_TARGET_AMD64) || defined(MLAS_USE_SVE) || defined(MLAS_TARGET_RISCV64)
    GetMlasPlatform().LogisticKernelRoutine(Input, Output, N);
#else
    MlasLogisticKernel(Input, Output, N);
#endif
}
