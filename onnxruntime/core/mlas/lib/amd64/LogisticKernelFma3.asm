;++
;
; Copyright (c) Microsoft Corporation. All rights reserved.
;
; Licensed under the MIT License.
;
; Module Name:
;
;   LogisticKernelFma3.asm
;
; Abstract:
;
;   This module implements a kernel for computing the logistic function for a
;   buffer of elements.
;
;   This implementation uses AVX fused multiply/add instructions.
;
;--

        .xlist
INCLUDE mlasi.inc
INCLUDE TransKernelCommon.inc
        .list

        EXTERN  MlasMaskMoveTableAvx:NEAR
        EXTERN  MlasExpConstants:NEAR

; Input is in ymm5. Reuse the full-range Exp kernel's polynomial and split
; exponent reconstruction for exp(-abs(x)), then select a cancellation-free ratio.

ComputeLogistic MACRO
        vpcmpeqd ymm0,ymm0,ymm0
        vpslld  ymm0,ymm0,31
        vorps   ymm0,ymm0,ymm5
        vmaxps  ymm0,ymm4,ymm0
        vbroadcastss ymm2,ExpConstants.Log2Reciprocal[rax]
        vbroadcastss ymm3,ExpConstants.Log2High[rax]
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
        vblendvps ymm0,ymm7,ymm1,ymm5            ; numerator: x < 0 ? exp(x) : 1
        vaddps  ymm1,ymm1,ymm7                   ; denominator: 1 + exp(-abs(x))
        vdivps  ymm0,ymm0,ymm1
        ENDM

;++
;
; Routine Description:
;
;   This routine implements the a vectorized kernel for the logistic function.
;
; Arguments:
;
;   Input (rcx) - Supplies the input buffer.
;
;   Output (rdx) - Supplies the output buffer.
;
;   N (r8)  - Supplies the number of elements to process.
;
; Return Value:
;
;   None.
;
;--

        NESTED_ENTRY MlasComputeLogisticF32KernelFma3, _TEXT

        alloc_stack (TransKernelFrame.ReturnAddress)

        save_xmm128 xmm6,TransKernelFrame.SavedXmm6
        save_xmm128 xmm7,TransKernelFrame.SavedXmm7
        save_xmm128 xmm8,TransKernelFrame.SavedXmm8
        save_xmm128 xmm9,TransKernelFrame.SavedXmm9
        save_xmm128 xmm10,TransKernelFrame.SavedXmm10
        save_xmm128 xmm11,TransKernelFrame.SavedXmm11
        save_xmm128 xmm12,TransKernelFrame.SavedXmm12
        save_xmm128 xmm13,TransKernelFrame.SavedXmm13
        save_xmm128 xmm14,TransKernelFrame.SavedXmm14
        save_xmm128 xmm15,TransKernelFrame.SavedXmm15

        END_PROLOGUE

        lea     rax,MlasExpConstants
        vbroadcastss ymm4,ExpConstants.LowerRange[rax]
        vbroadcastss ymm6,ExpConstants.MinimumExponent[rax]
        vbroadcastss ymm7,ExpConstants.MaximumExponent[rax] ; also float32 1.0
        vbroadcastss ymm8,ExpConstants.RoundingBias[rax]
        vbroadcastss ymm9,ExpConstants.Log2Low[rax]
        vbroadcastss ymm10,ExpConstants.poly_0[rax]
        vbroadcastss ymm11,ExpConstants.poly_1[rax]
        vbroadcastss ymm12,ExpConstants.poly_2[rax]
        vbroadcastss ymm13,ExpConstants.poly_3[rax]
        vbroadcastss ymm14,ExpConstants.poly_4[rax]
        vbroadcastss ymm15,ExpConstants.poly_56[rax]

        sub     r8,8
        jb      ProcessRemainingCount

ComputeLogisticBy8Loop:
        vmovups ymm5,YMMWORD PTR [rcx]
        ComputeLogistic
        add     rcx,8*4                         ; advance input by 8 elements
        vmovups YMMWORD PTR [rdx],ymm0
        add     rdx,8*4                         ; advance output by 8 elements
        sub     r8,8
        jae     ComputeLogisticBy8Loop

ProcessRemainingCount:
        add     r8,8                            ; correct for over-subtract above
        jz      ExitKernel
        neg     r8
        lea     r10,MlasMaskMoveTableAvx+8*4
        vmovups ymm2,YMMWORD PTR [r10+r8*4]
        vmaskmovps ymm5,ymm2,YMMWORD PTR [rcx]
        ComputeLogistic
        vmovups ymm2,YMMWORD PTR [r10+r8*4]
        vmaskmovps YMMWORD PTR [rdx],ymm2,ymm0

ExitKernel:
        vzeroupper
        movaps  xmm6,TransKernelFrame.SavedXmm6[rsp]
        movaps  xmm7,TransKernelFrame.SavedXmm7[rsp]
        movaps  xmm8,TransKernelFrame.SavedXmm8[rsp]
        movaps  xmm9,TransKernelFrame.SavedXmm9[rsp]
        movaps  xmm10,TransKernelFrame.SavedXmm10[rsp]
        movaps  xmm11,TransKernelFrame.SavedXmm11[rsp]
        movaps  xmm12,TransKernelFrame.SavedXmm12[rsp]
        movaps  xmm13,TransKernelFrame.SavedXmm13[rsp]
        movaps  xmm14,TransKernelFrame.SavedXmm14[rsp]
        movaps  xmm15,TransKernelFrame.SavedXmm15[rsp]
        add     rsp,(TransKernelFrame.ReturnAddress)

        BEGIN_EPILOGUE

        ret

        NESTED_END MlasComputeLogisticF32KernelFma3, _TEXT

        END
