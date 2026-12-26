// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Whether this build has the FP8 prefill route of MatMulNBits (ep.cuda.matmul_nbits_fp8_prefill): cuBLASLt multiplies E4M3
// matrices with per-row and per-column scales from version 12.9 on. Without it the option is accepted and has no effect.
// Shared with the tests, whose expected products depend on it.

#pragma once

#include <cublas_v2.h>

#if USE_FPA_INTB_GEMM && defined(CUBLAS_VER_MAJOR) && \
    (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 9))
#define ORT_MATMUL_NBITS_FP8_PREFILL 1
#else
#define ORT_MATMUL_NBITS_FP8_PREFILL 0
#endif
