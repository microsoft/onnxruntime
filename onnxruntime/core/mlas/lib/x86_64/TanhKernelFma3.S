/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    TanhKernelFma3.s

Abstract:

    This module implements a kernel for computing the hyperbolic tangent
    function for a buffer of elements.

    This implementation uses AVX fused multiply/add instructions.

--*/

#include "asmmacro.h"
#include "TransKernelCommon.h"

        .intel_syntax noprefix

        .text

/*++

Routine Description:

    This routine implements a vectorized kernel for the hyperbolic tangent
    function.

Arguments:

    Input (rdi) - Supplies the input buffer.

    Output (rsi) - Supplies the output buffer.

    N (rdx)  - Supplies the number of elements to process.

Return Value:

    None.

--*/

        FUNCTION_ENTRY MlasComputeTanhF32KernelFma3

        lea     rax,C_UNDERSCORE(MlasTanhConstants)[rip]
        vpcmpeqd ymm8,ymm8,ymm8
        vpslld  ymm8,ymm8,31                    # sign bit mask (0x80000000)
        vbroadcastss ymm9,.LTanhConstants_UpperRange[rax]
        vbroadcastss ymm10,.LTanhConstants_alpha_13[rax]
        vbroadcastss ymm11,.LTanhConstants_beta_6[rax]
        vbroadcastss ymm13,.LTanhConstants_PositiveOne[rax]
        vbroadcastss ymm14,.LTanhConstants_beta_2[rax]
        vbroadcastss ymm15,.LTanhConstants_beta_0[rax]

        sub     rdx,16
        jb      .LProcessRemainingBy8

.LComputeTanhBy16Loop:
        vmovups ymm0,YMMWORD PTR [rdi]
        vmovups ymm4,YMMWORD PTR [rdi+8*4]
        vandps  ymm3,ymm0,ymm8                  # save sign bits
        vandps  ymm7,ymm4,ymm8
        vandnps ymm0,ymm8,ymm0                  # |x|
        vandnps ymm4,ymm8,ymm4
        vminps  ymm0,ymm9,ymm0                  # clamp |x| <= 9.0f (NaN in src2 preserved)
        vminps  ymm4,ymm9,ymm4
        vmovaps ymm2,ymm10                      # alpha_13
        vmovaps ymm6,ymm10
        vmulps  ymm1,ymm0,ymm0                  # x2
        vmulps  ymm5,ymm4,ymm4
        vbroadcastss ymm12,.LTanhConstants_alpha_11[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * alpha_13 + alpha_11
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,.LTanhConstants_alpha_9[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_9
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,.LTanhConstants_alpha_7[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_7
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,.LTanhConstants_alpha_5[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_5
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,.LTanhConstants_alpha_3[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_3
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,.LTanhConstants_alpha_1[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_1
        vfmadd213ps ymm6,ymm5,ymm12
        vmulps  ymm2,ymm0,ymm2                  # p = |x| * p
        vmulps  ymm6,ymm4,ymm6
        vbroadcastss ymm12,.LTanhConstants_beta_4[rax]
        vmovaps ymm0,ymm11                      # beta_6
        vmovaps ymm4,ymm11
        vfmadd213ps ymm0,ymm1,ymm12             # q = x2 * beta_6 + beta_4
        vfmadd213ps ymm4,ymm5,ymm12
        vfmadd213ps ymm0,ymm1,ymm14             # q = x2 * q + beta_2
        vfmadd213ps ymm4,ymm5,ymm14
        vfmadd213ps ymm0,ymm1,ymm15             # q = x2 * q + beta_0
        vfmadd213ps ymm4,ymm5,ymm15
        vdivps  ymm0,ymm2,ymm0                  # tanh(|x|) = p / q
        vdivps  ymm4,ymm6,ymm4
        vminps  ymm0,ymm13,ymm0                 # clamp <= +1.0f (NaN in src2 preserved)
        vminps  ymm4,ymm13,ymm4
        vorps   ymm0,ymm0,ymm3                  # restore sign bits
        vorps   ymm4,ymm4,ymm7
        add     rdi,16*4                        # advance input by 16 elements
        vmovups YMMWORD PTR [rsi],ymm0
        vmovups YMMWORD PTR [rsi+8*4],ymm4
        add     rsi,16*4                        # advance output by 16 elements
        sub     rdx,16
        jae     .LComputeTanhBy16Loop

.LProcessRemainingBy8:
        add     rdx,16                          # correct for over-subtract above
        cmp     rdx,8
        jb      .LProcessRemainingCount
        vmovups ymm0,YMMWORD PTR [rdi]
        vandps  ymm3,ymm0,ymm8                  # save sign bits
        vandnps ymm0,ymm8,ymm0                  # |x|
        vminps  ymm0,ymm9,ymm0                  # clamp |x| <= 9.0f (NaN in src2 preserved)
        vmovaps ymm2,ymm10                      # alpha_13
        vmulps  ymm1,ymm0,ymm0                  # x2
        vbroadcastss ymm12,.LTanhConstants_alpha_11[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * alpha_13 + alpha_11
        vbroadcastss ymm12,.LTanhConstants_alpha_9[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_9
        vbroadcastss ymm12,.LTanhConstants_alpha_7[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_7
        vbroadcastss ymm12,.LTanhConstants_alpha_5[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_5
        vbroadcastss ymm12,.LTanhConstants_alpha_3[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_3
        vbroadcastss ymm12,.LTanhConstants_alpha_1[rax]
        vfmadd213ps ymm2,ymm1,ymm12             # p = x2 * p + alpha_1
        vmulps  ymm2,ymm0,ymm2                  # p = |x| * p
        vbroadcastss ymm12,.LTanhConstants_beta_4[rax]
        vmovaps ymm0,ymm11                      # beta_6
        vfmadd213ps ymm0,ymm1,ymm12             # q = x2 * beta_6 + beta_4
        vfmadd213ps ymm0,ymm1,ymm14             # q = x2 * q + beta_2
        vfmadd213ps ymm0,ymm1,ymm15             # q = x2 * q + beta_0
        vdivps  ymm0,ymm2,ymm0                  # tanh(|x|) = p / q
        vminps  ymm0,ymm13,ymm0                 # clamp <= +1.0f (NaN in src2 preserved)
        vorps   ymm0,ymm0,ymm3                  # restore sign bits
        vmovups YMMWORD PTR [rsi],ymm0
        add     rdi,8*4                         # advance input by 8 elements
        add     rsi,8*4                         # advance output by 8 elements
        sub     rdx,8

.LProcessRemainingCount:
        test    rdx,rdx
        jz      .LExitKernel
        neg     rdx
        lea     r10,C_UNDERSCORE(MlasMaskMoveTableAvx)[rip+8*4]
        vmovups ymm2,YMMWORD PTR [r10+rdx*4]
        vmaskmovps ymm0,ymm2,YMMWORD PTR [rdi]
        vandps  ymm3,ymm0,ymm8                  # save sign bits
        vandnps ymm0,ymm8,ymm0                  # |x|
        vminps  ymm0,ymm9,ymm0                  # clamp |x| <= 9.0f (NaN in src2 preserved)
        vmulps  ymm1,ymm0,ymm0                  # x2
        vbroadcastss ymm12,.LTanhConstants_alpha_11[rax]
        vfmadd213ps ymm10,ymm1,ymm12            # p = x2 * alpha_13 + alpha_11
        vbroadcastss ymm12,.LTanhConstants_alpha_9[rax]
        vfmadd213ps ymm10,ymm1,ymm12            # p = x2 * p + alpha_9
        vbroadcastss ymm12,.LTanhConstants_alpha_7[rax]
        vfmadd213ps ymm10,ymm1,ymm12            # p = x2 * p + alpha_7
        vbroadcastss ymm12,.LTanhConstants_alpha_5[rax]
        vfmadd213ps ymm10,ymm1,ymm12            # p = x2 * p + alpha_5
        vbroadcastss ymm12,.LTanhConstants_alpha_3[rax]
        vfmadd213ps ymm10,ymm1,ymm12            # p = x2 * p + alpha_3
        vbroadcastss ymm12,.LTanhConstants_alpha_1[rax]
        vfmadd213ps ymm10,ymm1,ymm12            # p = x2 * p + alpha_1
        vmulps  ymm10,ymm0,ymm10                # p = |x| * p
        vbroadcastss ymm12,.LTanhConstants_beta_4[rax]
        vfmadd213ps ymm11,ymm1,ymm12            # q = x2 * beta_6 + beta_4
        vfmadd213ps ymm11,ymm1,ymm14            # q = x2 * q + beta_2
        vfmadd213ps ymm11,ymm1,ymm15            # q = x2 * q + beta_0
        vdivps  ymm0,ymm10,ymm11                # tanh(|x|) = p / q
        vminps  ymm0,ymm13,ymm0                 # clamp <= +1.0f (NaN in src2 preserved)
        vorps   ymm0,ymm0,ymm3                  # restore sign bits
        vmaskmovps YMMWORD PTR [rsi],ymm2,ymm0

.LExitKernel:
        vzeroupper
        ret

        .end
