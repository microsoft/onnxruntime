// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cfloat>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define ORT_NVFP4_HOST_DEVICE __host__ __device__
#else
#define ORT_NVFP4_HOST_DEVICE
#endif

// Activations of a few rows as sums of 2 or 3 NVFP4 values, "terms", for products on the FP4 tensor cores of SM 12.x. A
// term is an E2M1 code with an E4M3 scale per 16 values, in units of the consumer's input_scale, and holds what the terms
// before it leave: 2 terms are as exact as 8-bit activations, 3 as BF16. The kernel that computes the activations writes
// them, which saves a kernel in front of every product.
//
// Layout: [chunk of 256 values][term]{codes [step of 64 values][row][32 bytes], scales [step][row][4 bytes]}, with the rows
// padded to TileRows(). The word with the values 8 i .. 8 i + 7 of a step is stored at 2 (i % 4) + i / 4, so that what a
// lane of an MMA reads is one 8-byte load.
namespace onnxruntime::contrib::cuda::nvfp4_terms {

constexpr int kMinRows = 2;
constexpr int kMaxRows = 64;
constexpr int kChunkValues = 256;
constexpr int kStepValues = 64;
constexpr int kSteps = kChunkValues / kStepValues;
constexpr int kRowStepBytes = 36;

ORT_NVFP4_HOST_DEVICE constexpr int TileRows(int rows) { return rows <= 16 ? 16 : (rows <= 32 ? 32 : (rows <= 48 ? 48 : 64)); }
ORT_NVFP4_HOST_DEVICE constexpr int ChunkBytes(int tile_rows, int terms) { return kSteps * tile_rows * kRowStepBytes * terms; }

// Size of the encoded activations [rows, k]; 0 where they are not used, such as for prompts.
constexpr size_t Bytes(int64_t rows, int64_t k, int terms) {
  if (rows < kMinRows || rows > kMaxRows || k % kChunkValues != 0 || (terms != 2 && terms != 3)) return 0;
  return static_cast<size_t>(k / kChunkValues) * ChunkBytes(TileRows(static_cast<int>(rows)), terms);
}

// The unit of the block scales: `scale` where it is a positive normal number, else 1. A zero, negative or non-finite
// input_scale would make every term zero or NaN.
ORT_NVFP4_HOST_DEVICE inline float Unit(float scale) { return scale >= FLT_MIN && scale <= FLT_MAX ? scale : 1.0f; }

#if defined(__CUDACC__)
// Eight FP32 values to eight E2M1 codes, value i in nibble i.
__device__ __forceinline__ uint32_t ToE2M1(const float (&v)[8]) {
  uint32_t codes = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm("{\n.reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\ncvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\ncvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\nmov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(codes) : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
#endif
  return codes;
}

// Stores the values 8 group .. 8 group + 7 of a row. All lanes of a warp must call it, lane i ^ Partner with group ^ 1. A lane
// that shares its values with another one passes store = false.
template <int Terms, int Partner = 1>
__device__ __forceinline__ void Encode(float (&v)[8], float unit, uint8_t* encoded, int row, int group, int tile_rows,
                                       bool store = true) {
  const int step = (group >> 3) & 3, word = group & 7;
  unit = Unit(unit);
  const float inverse_unit = 1.0f / unit;
  // Every offset below is a multiple of 4 bytes, so the base tells whether the codes may be stored as words.
  const bool aligned = (reinterpret_cast<uintptr_t>(encoded) & 3) == 0;
  uint8_t* target = encoded + static_cast<size_t>(group >> 5) * ChunkBytes(tile_rows, Terms);
#pragma unroll
  for (int term = 0; term < Terms; ++term) {
    float block_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) block_max = fmaxf(block_max, fabsf(v[i]));
    block_max = fmaxf(block_max, __shfl_xor_sync(0xFFFFFFFFu, block_max, Partner));
    const uint8_t code = static_cast<uint8_t>(__nv_cvt_float_to_fp8(block_max * inverse_unit * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3));
    const float scale = __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3))) * unit;
    const float multiplier = scale > 0.0f ? 1.0f / scale : 0.0f;
    float q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = v[i] * multiplier;
    const uint32_t codes = ToE2M1(q);
    uint8_t* t = target + ChunkBytes(tile_rows, term);
    uint8_t* word_address = t + (step * tile_rows + row) * 32 + ((word & 3) * 2 + (word >> 2)) * 4;
    if (store && aligned) {
      *reinterpret_cast<uint32_t*>(word_address) = codes;
    } else if (store) {
#pragma unroll
      for (int i = 0; i < 4; ++i) word_address[i] = static_cast<uint8_t>(codes >> (8 * i));
    }
    if (store && (word & 1) == 0) t[kSteps * tile_rows * 32 + (step * tile_rows + row) * 4 + (word >> 1)] = code;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t c = (codes >> (4 * i)) & 15u, mag = c & 7u;
      const float value = mag < 4 ? 0.5f * mag : (mag == 4 ? 2.0f : (mag == 5 ? 3.0f : (mag == 6 ? 4.0f : 6.0f)));
      v[i] -= (c & 8u ? -value : value) * scale;
    }
  }
}

// Zeroes rows `rows` to TileRows(rows) - 1 of the encoded activations [rows, k]: products read them but store nothing of
// them, and the output must not show what the memory held. Thread `thread` of `threads` takes every threads-th word.
template <int Terms>
__device__ __forceinline__ void ZeroPadding(uint8_t* encoded, int rows, int k, int thread, int threads) {
  const int tile_rows = TileRows(rows), padding = tile_rows - rows;
  if (padding <= 0) return;
  const bool aligned = (reinterpret_cast<uintptr_t>(encoded) & 3) == 0;
  const int words_per_step = 9 * padding;  // 8 words of codes and one of scales per row
  const int total = k / kChunkValues * Terms * kSteps * words_per_step;
  for (int i = thread; i < total; i += threads) {
    const int part = i / words_per_step, w = i % words_per_step;  // part = (chunk * Terms + term) * kSteps + step
    const int step = part % kSteps;
    uint8_t* t = encoded + static_cast<size_t>(part / kSteps) * ChunkBytes(tile_rows, 1);
    uint8_t* address = w < 8 * padding ? t + (step * tile_rows + rows + w / 8) * 32 + (w % 8) * 4
                                       : t + kSteps * tile_rows * 32 + (step * tile_rows + rows + w - 8 * padding) * 4;
    if (aligned) {
      *reinterpret_cast<uint32_t*>(address) = 0;
    } else {
#pragma unroll
      for (int b = 0; b < 4; ++b) address[b] = 0;
    }
  }
}
#endif

}  // namespace onnxruntime::contrib::cuda::nvfp4_terms

#undef ORT_NVFP4_HOST_DEVICE
