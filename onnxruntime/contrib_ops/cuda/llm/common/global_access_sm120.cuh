// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// 32-byte global memory accesses for SM 12.x kernels. Addresses must be 32-byte aligned. CUDA 12 has no 256-bit loads and
// stores and uses two 128-bit ones.

#pragma once

#include <cstdint>

namespace onnxruntime::llm::common {

// For data that no kernel writes at the same time.
__device__ __forceinline__ void LoadGlobal32(uint32_t (&words)[8], const void* source) {
#if __CUDACC_VER_MAJOR__ >= 13
  asm("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
#else
  asm("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%8];\n"
      "ld.global.nc.v4.b32 {%4, %5, %6, %7}, [%8 + 16];"
#endif
      : "=r"(words[0]), "=r"(words[1]), "=r"(words[2]), "=r"(words[3]), "=r"(words[4]), "=r"(words[5]), "=r"(words[6]),
        "=r"(words[7])
      : "l"(source));
}

__device__ __forceinline__ void StoreGlobal32(void* target, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                              uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7) {
#if __CUDACC_VER_MAJOR__ >= 13
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
#else
  asm volatile(
      "st.global.v4.b32 [%0], {%1, %2, %3, %4};\n"
      "st.global.v4.b32 [%0 + 16], {%5, %6, %7, %8};"
#endif
               : : "l"(target), "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(w4), "r"(w5), "r"(w6), "r"(w7) : "memory");
}

}  // namespace onnxruntime::llm::common
