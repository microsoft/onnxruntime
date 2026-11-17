/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    LogisticKernelFma3.s

Abstract:

    This module implements a kernel for computing the logistic function for a
    buffer of elements.

    This implementation uses AVX fused multiply/add instructions.

--*/

#include "asmmacro.h"
#include "TransKernelCommon.h"

        .intel_syntax noprefix

        .text

// Keep the polynomial and split exponent reconstruction aligned with the Exp
// kernel. Input is in ymm5; output is a cancellation-free sigmoid in ymm0.
        .macro ComputeLogistic
        vpcmpeqd ymm0,ymm0,ymm0
        vpslld  ymm0,ymm0,31
        vorps   ymm0,ymm0,ymm5
        vmaxps  ymm0,ymm4,ymm0
        vbroadcastss ymm2,.LExpConstants_Log2Reciprocal[rax]
        vbroadcastss ymm3,.LExpConstants_Log2High[rax]
        vfmadd213ps ymm2,ymm0,ymm8
        vsubps  ymm1,ymm2,ymm8
        vfmadd231ps ymm0,ymm1,ymm3
        vfmadd231ps ymm0,ymm1,ymm9
        vmovaps ymm1,ymm10
        vfmadd213ps ymm1,ymm0,ymm11
        vpslld  ymm2,ymm2,23
        vfmadd213ps ymm1,ymm0,ymm12
        vpminsd ymm3,ymm2,ymm7
        vfmadd213ps ymm1,ymm0,ymm13
        vpmaxsd ymm3,ymm3,ymm6
        vfmadd213ps ymm1,ymm0,ymm14
        vpsubd  ymm2,ymm2,ymm3
        vpaddd  ymm3,ymm3,ymm7
        vpaddd  ymm2,ymm2,ymm7
        vfmadd213ps ymm1,ymm0,ymm15
        vmulps  ymm0,ymm0,ymm2
        vfmadd213ps ymm1,ymm0,ymm2
        vmulps  ymm1,ymm1,ymm3
        vblendvps ymm0,ymm7,ymm1,ymm5            # numerator: x < 0 ? exp(x) : 1
        vaddps  ymm1,ymm1,ymm7                   # denominator: 1 + exp(-abs(x))
        vdivps  ymm0,ymm0,ymm1
        .endm

/*++

Routine Description:

    This routine implements a vectorized kernel for the logistic function.

Arguments:

    Input (rdi) - Supplies the input buffer.

    Output (rsi) - Supplies the output buffer.

    N (rdx)  - Supplies the number of elements to process.

Return Value:

    None.

--*/

        FUNCTION_ENTRY MlasComputeLogisticF32KernelFma3

        lea     rax,C_UNDERSCORE(MlasExpConstants)[rip]
        vbroadcastss ymm4,.LExpConstants_LowerRange[rax]
        vbroadcastss ymm6,.LExpConstants_MinimumExponent[rax]
        vbroadcastss ymm7,.LExpConstants_MaximumExponent[rax] # also float32 1.0
        vbroadcastss ymm8,.LExpConstants_RoundingBias[rax]
        vbroadcastss ymm9,.LExpConstants_Log2Low[rax]
        vbroadcastss ymm10,.LExpConstants_poly_0[rax]
        vbroadcastss ymm11,.LExpConstants_poly_1[rax]
        vbroadcastss ymm12,.LExpConstants_poly_2[rax]
        vbroadcastss ymm13,.LExpConstants_poly_3[rax]
        vbroadcastss ymm14,.LExpConstants_poly_4[rax]
        vbroadcastss ymm15,.LExpConstants_poly_56[rax]

        sub     rdx,8
        jb      .LProcessRemainingCount

.LComputeLogisticBy8Loop:
        vmovups ymm5,YMMWORD PTR [rdi]
        ComputeLogistic
        add     rdi,8*4                         # advance input by 8 elements
        vmovups YMMWORD PTR [rsi],ymm0
        add     rsi,8*4                         # advance output by 8 elements
        sub     rdx,8
        jae     .LComputeLogisticBy8Loop

.LProcessRemainingCount:
        add     rdx,8                           # correct for over-subtract above
        jz      .LExitKernel
        neg     rdx
        lea     r10,C_UNDERSCORE(MlasMaskMoveTableAvx)[rip+8*4]
        vmovups ymm2,YMMWORD PTR [r10+rdx*4]
        vmaskmovps ymm5,ymm2,YMMWORD PTR [rdi]
        ComputeLogistic
        vmovups ymm2,YMMWORD PTR [r10+rdx*4]
        vmaskmovps YMMWORD PTR [rsi],ymm2,ymm0

.LExitKernel:
        vzeroupper
        ret

        .end
