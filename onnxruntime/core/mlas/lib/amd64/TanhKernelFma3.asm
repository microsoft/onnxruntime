;++
;
; Copyright (c) Microsoft Corporation. All rights reserved.
;
; Licensed under the MIT License.
;
; Module Name:
;
;   TanhKernelFma3.asm
;
; Abstract:
;
;   This module implements a kernel for computing the hyperbolic tangent
;   function for a buffer of elements.
;
;   This implementation uses AVX fused multiply/add instructions.
;
;--

        .xlist
INCLUDE mlasi.inc
INCLUDE TransKernelCommon.inc
        .list

        EXTERN  MlasMaskMoveTableAvx:NEAR
        EXTERN  MlasTanhConstants:NEAR

;++
;
; Routine Description:
;
;   This routine implements a vectorized kernel for the hyperbolic tangent
;   function.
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

        NESTED_ENTRY MlasComputeTanhF32KernelFma3, _TEXT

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

        lea     rax,MlasTanhConstants
        vpcmpeqd ymm8,ymm8,ymm8
        vpslld  ymm8,ymm8,31                    ; sign bit mask (0x80000000)
        vbroadcastss ymm9,TanhConstants.UpperRange[rax]
        vbroadcastss ymm10,TanhConstants.alpha_13[rax]
        vbroadcastss ymm11,TanhConstants.beta_6[rax]
        vbroadcastss ymm13,TanhConstants.PositiveOne[rax]
        vbroadcastss ymm14,TanhConstants.beta_2[rax]
        vbroadcastss ymm15,TanhConstants.beta_0[rax]

        sub     r8,16
        jb      ProcessRemainingBy8

ComputeTanhBy16Loop:
        vmovups ymm0,YMMWORD PTR [rcx]
        vmovups ymm4,YMMWORD PTR [rcx+8*4]
        vandps  ymm3,ymm0,ymm8                  ; save sign bits
        vandps  ymm7,ymm4,ymm8
        vandnps ymm0,ymm8,ymm0                  ; |x|
        vandnps ymm4,ymm8,ymm4
        vminps  ymm0,ymm9,ymm0                  ; clamp |x| <= 9.0f (NaN in src2 preserved)
        vminps  ymm4,ymm9,ymm4
        vmovaps ymm2,ymm10                      ; alpha_13
        vmovaps ymm6,ymm10
        vmulps  ymm1,ymm0,ymm0                  ; x2
        vmulps  ymm5,ymm4,ymm4
        vbroadcastss ymm12,TanhConstants.alpha_11[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * alpha_13 + alpha_11
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,TanhConstants.alpha_9[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_9
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,TanhConstants.alpha_7[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_7
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,TanhConstants.alpha_5[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_5
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,TanhConstants.alpha_3[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_3
        vfmadd213ps ymm6,ymm5,ymm12
        vbroadcastss ymm12,TanhConstants.alpha_1[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_1
        vfmadd213ps ymm6,ymm5,ymm12
        vmulps  ymm2,ymm0,ymm2                  ; p = |x| * p
        vmulps  ymm6,ymm4,ymm6
        vbroadcastss ymm12,TanhConstants.beta_4[rax]
        vmovaps ymm0,ymm11                      ; beta_6
        vmovaps ymm4,ymm11
        vfmadd213ps ymm0,ymm1,ymm12             ; q = x2 * beta_6 + beta_4
        vfmadd213ps ymm4,ymm5,ymm12
        vfmadd213ps ymm0,ymm1,ymm14             ; q = x2 * q + beta_2
        vfmadd213ps ymm4,ymm5,ymm14
        vfmadd213ps ymm0,ymm1,ymm15             ; q = x2 * q + beta_0
        vfmadd213ps ymm4,ymm5,ymm15
        vdivps  ymm0,ymm2,ymm0                  ; tanh(|x|) = p / q
        vdivps  ymm4,ymm6,ymm4
        vminps  ymm0,ymm13,ymm0                 ; clamp <= +1.0f (NaN in src2 preserved)
        vminps  ymm4,ymm13,ymm4
        vorps   ymm0,ymm0,ymm3                  ; restore sign bits
        vorps   ymm4,ymm4,ymm7
        add     rcx,16*4                        ; advance input by 16 elements
        vmovups YMMWORD PTR [rdx],ymm0
        vmovups YMMWORD PTR [rdx+8*4],ymm4
        add     rdx,16*4                        ; advance output by 16 elements
        sub     r8,16
        jae     ComputeTanhBy16Loop

ProcessRemainingBy8:
        add     r8,16                           ; correct for over-subtract above
        cmp     r8,8
        jb      ProcessRemainingCount
        vmovups ymm0,YMMWORD PTR [rcx]
        vandps  ymm3,ymm0,ymm8                  ; save sign bits
        vandnps ymm0,ymm8,ymm0                  ; |x|
        vminps  ymm0,ymm9,ymm0                  ; clamp |x| <= 9.0f (NaN in src2 preserved)
        vmovaps ymm2,ymm10                      ; alpha_13
        vmulps  ymm1,ymm0,ymm0                  ; x2
        vbroadcastss ymm12,TanhConstants.alpha_11[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * alpha_13 + alpha_11
        vbroadcastss ymm12,TanhConstants.alpha_9[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_9
        vbroadcastss ymm12,TanhConstants.alpha_7[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_7
        vbroadcastss ymm12,TanhConstants.alpha_5[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_5
        vbroadcastss ymm12,TanhConstants.alpha_3[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_3
        vbroadcastss ymm12,TanhConstants.alpha_1[rax]
        vfmadd213ps ymm2,ymm1,ymm12             ; p = x2 * p + alpha_1
        vmulps  ymm2,ymm0,ymm2                  ; p = |x| * p
        vbroadcastss ymm12,TanhConstants.beta_4[rax]
        vmovaps ymm0,ymm11                      ; beta_6
        vfmadd213ps ymm0,ymm1,ymm12             ; q = x2 * beta_6 + beta_4
        vfmadd213ps ymm0,ymm1,ymm14             ; q = x2 * q + beta_2
        vfmadd213ps ymm0,ymm1,ymm15             ; q = x2 * q + beta_0
        vdivps  ymm0,ymm2,ymm0                  ; tanh(|x|) = p / q
        vminps  ymm0,ymm13,ymm0                 ; clamp <= +1.0f (NaN in src2 preserved)
        vorps   ymm0,ymm0,ymm3                  ; restore sign bits
        vmovups YMMWORD PTR [rdx],ymm0
        add     rcx,8*4                         ; advance input by 8 elements
        add     rdx,8*4                         ; advance output by 8 elements
        sub     r8,8

ProcessRemainingCount:
        test    r8,r8
        jz      ExitKernel
        neg     r8
        lea     r10,MlasMaskMoveTableAvx+8*4
        vmovups ymm2,YMMWORD PTR [r10+r8*4]
        vmaskmovps ymm0,ymm2,YMMWORD PTR [rcx]
        vandps  ymm3,ymm0,ymm8                  ; save sign bits
        vandnps ymm0,ymm8,ymm0                  ; |x|
        vminps  ymm0,ymm9,ymm0                  ; clamp |x| <= 9.0f (NaN in src2 preserved)
        vmulps  ymm1,ymm0,ymm0                  ; x2
        vbroadcastss ymm12,TanhConstants.alpha_11[rax]
        vfmadd213ps ymm10,ymm1,ymm12            ; p = x2 * alpha_13 + alpha_11
        vbroadcastss ymm12,TanhConstants.alpha_9[rax]
        vfmadd213ps ymm10,ymm1,ymm12            ; p = x2 * p + alpha_9
        vbroadcastss ymm12,TanhConstants.alpha_7[rax]
        vfmadd213ps ymm10,ymm1,ymm12            ; p = x2 * p + alpha_7
        vbroadcastss ymm12,TanhConstants.alpha_5[rax]
        vfmadd213ps ymm10,ymm1,ymm12            ; p = x2 * p + alpha_5
        vbroadcastss ymm12,TanhConstants.alpha_3[rax]
        vfmadd213ps ymm10,ymm1,ymm12            ; p = x2 * p + alpha_3
        vbroadcastss ymm12,TanhConstants.alpha_1[rax]
        vfmadd213ps ymm10,ymm1,ymm12            ; p = x2 * p + alpha_1
        vmulps  ymm10,ymm0,ymm10                ; p = |x| * p
        vbroadcastss ymm12,TanhConstants.beta_4[rax]
        vfmadd213ps ymm11,ymm1,ymm12            ; q = x2 * beta_6 + beta_4
        vfmadd213ps ymm11,ymm1,ymm14            ; q = x2 * q + beta_2
        vfmadd213ps ymm11,ymm1,ymm15            ; q = x2 * q + beta_0
        vdivps  ymm0,ymm10,ymm11                ; tanh(|x|) = p / q
        vminps  ymm0,ymm13,ymm0                 ; clamp <= +1.0f (NaN in src2 preserved)
        vorps   ymm0,ymm0,ymm3                  ; restore sign bits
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

        NESTED_END MlasComputeTanhF32KernelFma3, _TEXT

        END
