// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Decoding of the NVFP4 codes of MatMulBlockQuantizedFp4Weight with weight_prepacked = 1.
//
// The weights are [N / 4, K / 128, 4 columns, 64 bytes], and in every word the 2-bit fields of the lower and the upper half
// alternate. A code is two such fields: the significand bit m with the low exponent bit e0, and the high exponent bit e1 with the
// sign s. So a nibble of (word & 0x33333333) holds one field of a code, the next nibble the other, and one prmt with them as
// selectors builds two BF16 numbers: low bytes e0 m 000000 from the first half of its table, high bytes s 000000 e1 from the
// second. These numbers are the values times 2^-126, the smallest ones subnormal.
#pragma once

#include <cstdint>

namespace onnxruntime::contrib::cuda::fp4_prepacked {

#if defined(__CUDACC__)

// The eight codes of a word times 2^-126, as four pairs of BF16 numbers.
__device__ __forceinline__ void DecodePairs(uint32_t word, uint32_t (&pairs)[4]) {
  const auto selectors = [](uint32_t fields) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(fields), "n"(0x33333333), "n"(0x40404040));  // (a & b) | c
    return d;
  };
  const auto lookup = [](uint32_t selector) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(0xC0804000u), "r"(0x81800100u), "r"(selector));
    return d;
  };
  const uint32_t lower = selectors(word), upper = selectors(word >> 2);
  pairs[0] = lookup(lower);
  pairs[1] = lookup(lower >> 16);
  pairs[2] = lookup(upper);
  pairs[3] = lookup(upper >> 16);
}

#endif  // __CUDACC__

}  // namespace onnxruntime::contrib::cuda::fp4_prepacked
