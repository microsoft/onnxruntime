// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Native EXL3 ("mul1") FP16 codebook CUDA device primitives for 16x16 tail-biting trellis tiles.
// Tile bit packing and mul1 FP16 codebook follow the EXL3 specification (ExLlamaV3, MIT).

#pragma once

#include "contrib_ops/cuda/quantization/trellis/trellis_common.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace trellis {

inline constexpr uint32_t kMul1Multiplier = 0x83DCD12Du;
inline constexpr uint16_t kMul1ScaleHalfBits = 0x1EEEu;    // 0.0067672729 (1 / 147.77)
inline constexpr uint16_t kMul1BiasHalfBits = 0xC931u;     // -10.3828125
inline constexpr uint16_t kMul1Scale4xHalfBits = 0x26EEu;  // exact 4 * 0x1EEE (no subnormals for all 65536 states)
inline constexpr uint16_t kMul1Bias4xHalfBits = 0xD131u;   // exact 4 * 0xC931

// Decodes two 16-bit trellis states into a packed half2 of 4x-scaled native EXL3 mul1 FP16 values
// (exact exponent +2 shift over 1x for all 65,536 states; epilogues fold 0.25f to preserve exact
// FP16-accumulate activation scaling and bit-for-bit parity across existing EXL3 models).
__device__ __forceinline__ uint32_t DecodeMul1Pair(uint32_t state_lo, uint32_t state_hi) {
  const uint32_t prod_lo = state_lo * kMul1Multiplier;
  const uint32_t prod_hi = state_hi * kMul1Multiplier;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const uint32_t sum_lo = __dp4a(prod_lo, 0x01010101u, 0x6400u);
  const uint32_t sum_hi = __dp4a(prod_hi, 0x01010101u, 0x6400u);
#else
  const uint32_t sum_lo =
      0x6400u + (prod_lo & 255u) + ((prod_lo >> 8) & 255u) + ((prod_lo >> 16) & 255u) + (prod_lo >> 24);
  const uint32_t sum_hi =
      0x6400u + (prod_hi & 255u) + ((prod_hi >> 8) & 255u) + ((prod_hi >> 16) & 255u) + (prod_hi >> 24);
#endif
  const uint32_t packed = __byte_perm(sum_lo, sum_hi, 0x5410u);
  const __half2 val = __hfma2(*reinterpret_cast<const __half2*>(&packed),
                              __half2half2(__ushort_as_half(kMul1Scale4xHalfBits)),
                              __half2half2(__ushort_as_half(kMul1Bias4xHalfBits)));
  return *reinterpret_cast<const uint32_t*>(&val);
}

// Scalar decode of one ring position p (0..255) from a raw EXL3 tile (used by GatherPacked).
__device__ __forceinline__ float DecodeMul1Scalar(const uint8_t* tile, int rate_code, int ring_pos) {
  const bool is_half = rate_code >= 9;
  const int base = is_half ? (rate_code - 7) : rate_code;
  const int total_bits = 256 * base + (is_half ? 128 : 0);
  const int tile_words = total_bits >> 5;
  const int end_bit = (ring_pos + 1) * base + (is_half ? ((ring_pos + 1) >> 1) : 0);
  const int start_bit = (end_bit - 16 + total_bits) % total_bits;
  const int word_idx = start_bit >> 5;
  const int bit_off = start_bit & 31;
  const uint32_t w0 = gguf_cuda::ReadU32Dev(tile + 4 * word_idx);
  const uint32_t w1 = gguf_cuda::ReadU32Dev(tile + 4 * ((word_idx + 1) % tile_words));
  const uint64_t pair = (static_cast<uint64_t>(w0) << 32) | static_cast<uint64_t>(w1);
  const uint32_t state = static_cast<uint32_t>(pair >> (48 - bit_off)) & 0xFFFFu;
  const uint32_t prod = state * kMul1Multiplier;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const uint32_t sum = __dp4a(prod, 0x01010101u, 0x6400u);
#else
  const uint32_t sum = 0x6400u + (prod & 255u) + ((prod >> 8) & 255u) + ((prod >> 16) & 255u) + (prod >> 24);
#endif
  return __half2float(__hfma(__ushort_as_half(static_cast<unsigned short>(sum)),
                             __ushort_as_half(kMul1ScaleHalfBits),
                             __ushort_as_half(kMul1BiasHalfBits)));
}

// Decodes pre-loaded tile words into an m16n8k16 A fragment holding 4x-scaled native EXL3 mul1 FP16 values:
//   frag_a[0] = (p0, p1) -> row g,     cols 2q, 2q+1
//   frag_a[1] = (p4, p5) -> row g + 8, cols 2q, 2q+1
//   frag_a[2] = (p2, p3) -> row g,     cols 2q+8, 2q+9
//   frag_a[3] = (p6, p7) -> row g + 8, cols 2q+8, 2q+9
template <int kRateCode>
__device__ __forceinline__ void DecodeMul1FromWords(const uint32_t (&words)[LaneBitMeta<kRateCode>::kLoadWords],
                                                    const LaneBitMeta<kRateCode>& meta, uint32_t (&frag_a)[4]) {
  uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
  ExtractTileStates<kRateCode>(words, meta, s0, s1, s2, s3, s4, s5, s6, s7);
  frag_a[0] = DecodeMul1Pair(s0, s1);
  frag_a[1] = DecodeMul1Pair(s4, s5);
  frag_a[2] = DecodeMul1Pair(s2, s3);
  frag_a[3] = DecodeMul1Pair(s6, s7);
}

template <int kRateCode>
__device__ __forceinline__ void DecodeMul1Aligned(const uint32_t* tile_words, const LaneBitMeta<kRateCode>& meta,
                                                  uint32_t (&frag_a)[4]) {
  uint32_t words[LaneBitMeta<kRateCode>::kLoadWords];
  LoadLaneWordsAligned<kRateCode>(tile_words, meta, words);
  DecodeMul1FromWords<kRateCode>(words, meta, frag_a);
}

}  // namespace trellis
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime