// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Shared CUDA device primitives for native EXL3 ("mul1") 16x16 trellis-coded weights.
// Rate code kRateCode encodes 1..8 integer bits/weight, 9 = 2.5 bpw, 10 = 3.5 bpw.
// Tile bit packing and mul1 FP16 codebook follow the EXL3 specification (ExLlamaV3, MIT).

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "contrib_ops/cuda/quantization/exl3/exl3_kernels.h"
#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace exl3 {

inline constexpr uint32_t kMul1Multiplier = 0x83DCD12Du;
inline constexpr uint16_t kMul1ScaleHalfBits = 0x1EEEu;    // 0.0067672729 (1 / 147.77)
inline constexpr uint16_t kMul1BiasHalfBits = 0xC931u;     // -10.3828125
inline constexpr uint16_t kMul1Scale4xHalfBits = 0x26EEu;  // exact 4 * 0x1EEE (no subnormals for all 65536 states)
inline constexpr uint16_t kMul1Bias4xHalfBits = 0xD131u;   // exact 4 * 0xC931
inline constexpr float kInvSqrt128 = 0.08838834764831845f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define ORT_EXL3_SM80_ONLY(stmt) __trap()
#else
#define ORT_EXL3_SM80_ONLY(stmt) stmt
#endif

// ---- Type conversion & epilogue helpers --------------------------------------------------------

template <typename T>
__device__ __forceinline__ float ToFloat32(T v);

template <>
__device__ __forceinline__ float ToFloat32<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ float ToFloat32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float ToFloat32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ float ApplyActivation(float raw, int activation_type, float softcap,
                                                 ElementType act_round_type) {
  if (activation_type == 0) {
    return raw;
  }
  float v = raw;
  if (act_round_type == ElementType::kBFloat16) {
    v = __bfloat162float(__float2bfloat16_rn(raw));
  } else if (act_round_type == ElementType::kFloat16) {
    v = __half2float(__float2half_rn(raw));
  }
  if (activation_type == 1) {
    const float pos = v < 0.0f ? 0.0f : v;
    return pos * pos;
  }
  if (activation_type == 2) {
    return v / (1.0f + expf(-v));
  }
  if (activation_type == 3 && softcap > 0.0f) {
    return softcap * tanhf(v / softcap);
  }
  return v;
}

__device__ __forceinline__ void StoreElement(void* dst, ElementType dst_type, int64_t idx, float value) {
  if (dst_type == ElementType::kFloat32) {
    static_cast<float*>(dst)[idx] = value;
  } else if (dst_type == ElementType::kBFloat16) {
    static_cast<__nv_bfloat16*>(dst)[idx] = __float2bfloat16_rn(value);
  } else {
    static_cast<__half*>(dst)[idx] = __float2half_rn(value);
  }
}

// ---- SM80+ async copy & tensor-core MMA helpers ------------------------------------------------

__device__ __forceinline__ void CpAsync16(uint32_t smem_addr, const void* gmem_ptr) {
  ORT_EXL3_SM80_ONLY(asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_addr), "l"(gmem_ptr)));
}

__device__ __forceinline__ void CpAsync16PrefetchL2(uint32_t smem_addr, const void* gmem_ptr) {
  ORT_EXL3_SM80_ONLY(
      asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" ::"r"(smem_addr), "l"(gmem_ptr)));
}

__device__ __forceinline__ void CpAsyncCommit() {
  ORT_EXL3_SM80_ONLY(asm volatile("cp.async.commit_group;"));
}

template <int kPendingGroups>
__device__ __forceinline__ void CpAsyncWait() {
  ORT_EXL3_SM80_ONLY(asm volatile("cp.async.wait_group %0;" ::"n"(kPendingGroups)));
}

__device__ __forceinline__ void MmaM16N8K16F32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  ORT_EXL3_SM80_ONLY(asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]),
      "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)));
}

__device__ __forceinline__ void MmaM16N8K16F16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  ORT_EXL3_SM80_ONLY(asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};" : "+r"(d[0]),
      "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)));
}

__device__ __forceinline__ void LaunchDependentGrids() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// ---- Warp reductions & 128-point Sylvester Walsh-Hadamard transform ----------------------------

__device__ __forceinline__ float WarpMax(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
  }
  return val;
}

// Unnormalized 128-point Sylvester Hadamard across one warp: lane l holds indices l + 32*m (m = 0..3).
__device__ __forceinline__ void Hadamard128Warp(float (&v)[4], int lane) {
#pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    const bool is_high = (lane & h) != 0;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float other = __shfl_xor_sync(0xFFFFFFFFu, v[m], h);
      v[m] = is_high ? (other - v[m]) : (v[m] + other);
    }
  }
  const float a = v[0] + v[1];
  const float b = v[0] - v[1];
  const float c = v[2] + v[3];
  const float d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
}

// Position of input k (0..15) of a 16-input tile within a token's 16 halves in m16n8k16 B-fragment order.
__device__ __forceinline__ int BFragmentHalfIndex(int k_in_tile) {
  return 4 * ((k_in_tile & 7) >> 1) + 2 * (k_in_tile >> 3) + (k_in_tile & 1);
}

// ---- EXL3 mul1 codebook & compact per-lane bit-window extraction -------------------------------

template <int kRateCode>
struct RateTraits {
  static_assert((kRateCode >= 1 && kRateCode <= 10), "EXL3 rate code must be 1..8 (integer) or 9/10 (2.5/3.5 bpw)");
  static constexpr bool kIsHalfRate = (kRateCode >= 9);
  static constexpr int kBaseBits = kIsHalfRate ? (kRateCode - 7) : kRateCode;
  static constexpr int kTotalBits = 256 * kBaseBits + (kIsHalfRate ? 128 : 0);
  static constexpr int kTileWords = kTotalBits / 32;
  static constexpr int kLoadWords =
      kIsHalfRate ? 4 : ((kRateCode <= 4) ? 2 : ((kRateCode == 5 || kRateCode == 6) ? 4 : 3));
};

__device__ __forceinline__ uint32_t ExtractRight64(uint32_t lo, uint32_t hi, int shift) {
  const uint64_t combined = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
  return static_cast<uint32_t>(combined >> shift);
}

template <int kPos>
__device__ __forceinline__ uint32_t ExtractU16Const(uint32_t src) {
  if constexpr (kPos == 0) {
    return src & 0xFFFFu;
  } else if constexpr (kPos == 16) {
    return src >> 16;
  } else if constexpr (kPos == 8) {
    return __byte_perm(src, 0u, 0x4421u);
  } else {
    uint32_t dst;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(kPos));
    return dst;
  }
}

template <int kWords>
__device__ __forceinline__ int WrapWordIndex(int idx) {
  return idx >= kWords ? (idx - kWords) : idx;
}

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

// Compact packed per-lane extraction metadata (1-2 registers) for decoding the 8 ring positions
// 8*lane..8*lane+7 of a 16x16 EXL3 tile directly into an m16n8k16 A fragment.
template <int kRateCode>
struct LaneBitMeta {
  using Traits = RateTraits<kRateCode>;
  static constexpr bool kIsHalfRate = Traits::kIsHalfRate;
  static constexpr int kBaseBits = Traits::kBaseBits;
  static constexpr int kTileWords = Traits::kTileWords;
  static constexpr int kLoadWords = Traits::kLoadWords;

  uint32_t p0;
  uint32_t p1;

  __device__ __forceinline__ explicit LaneBitMeta(int lane) : p0(static_cast<uint32_t>(lane)), p1(0u) {
    const int t_offset = lane << 3;
    if constexpr (kIsHalfRate) {
      constexpr int kBits2 = 2 * kBaseBits + 1;
      constexpr int kSpan = 18 + 3 * kBaseBits;
      const int e7 = ((t_offset >> 1) + 4) * kBits2 + 128 * kBits2;
      const int e3 = e7 - 2 * kBits2;
      const uint32_t lo7 = static_cast<uint32_t>(WrapWordIndex<kTileWords>((e7 - kSpan) >> 5));
      const uint32_t hi7 = static_cast<uint32_t>(WrapWordIndex<kTileWords>((e7 - 1) >> 5));
      const uint32_t s7 = static_cast<uint32_t>((-e7) & 31);
      const uint32_t lo3 = static_cast<uint32_t>(WrapWordIndex<kTileWords>((e3 - kSpan) >> 5));
      const uint32_t hi3 = static_cast<uint32_t>(WrapWordIndex<kTileWords>((e3 - 1) >> 5));
      const uint32_t s3 = static_cast<uint32_t>((-e3) & 31);
      p0 = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
    } else if constexpr (kRateCode == 3) {
      const int b1 = (t_offset + 257) * 3;
      const int b0 = b1 - 16;
      const int b2 = b1 + 21;
      const uint32_t i0 = static_cast<uint32_t>(WrapWordIndex<24>(b0 >> 5));
      const uint32_t i1 = static_cast<uint32_t>(WrapWordIndex<24>((b2 - 1) >> 5));
      const uint32_t s0 = static_cast<uint32_t>((-b2) & 31);
      p0 = i0 | (i1 << 5) | (s0 << 10);
    } else if constexpr (kRateCode == 5 || kRateCode == 6) {
      const int b0a = (t_offset + 257) * kRateCode - 16;
      const int b2a = b0a + 3 * kRateCode + 16;
      const uint32_t a0 = static_cast<uint32_t>(WrapWordIndex<kTileWords>(b0a >> 5));
      const uint32_t b0 = static_cast<uint32_t>(WrapWordIndex<kTileWords>((b2a - 1) >> 5));
      const uint32_t s0 = static_cast<uint32_t>((-b2a) & 31);
      const int b0b = (t_offset + 261) * kRateCode - 16;
      const int b2b = b0b + 3 * kRateCode + 16;
      const uint32_t a1 = static_cast<uint32_t>(WrapWordIndex<kTileWords>(b0b >> 5));
      const uint32_t b1 = static_cast<uint32_t>(WrapWordIndex<kTileWords>((b2b - 1) >> 5));
      const uint32_t s1 = static_cast<uint32_t>((-b2b) & 31);
      p0 = a0 | (b0 << 6) | (s0 << 12);
      p1 = a1 | (b1 << 6) | (s1 << 12);
    } else if constexpr (kRateCode == 7) {
      const int i0 = (56 * lane + 1783) >> 5;
      const uint32_t idx0 = static_cast<uint32_t>(i0 >= 56 ? (i0 - 56) : i0);
      const uint32_t idx1 = idx0 == 55u ? 0u : (idx0 + 1u);
      const uint32_t idx2 = idx1 == 55u ? 0u : (idx1 + 1u);
      const uint32_t sh = static_cast<uint32_t>(((lane + 1) & 3) << 3);
      p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
    }
  }
};

template <int kRateCode, typename LoadWordFn>
__device__ __forceinline__ void LoadLaneWordsImpl(const LaneBitMeta<kRateCode>& meta, LoadWordFn&& load_word,
                                                  uint32_t (&words)[LaneBitMeta<kRateCode>::kLoadWords]) {
  if constexpr (kRateCode >= 9) {
    words[0] = load_word(meta.p0 & 31u);
    words[1] = load_word((meta.p0 >> 5) & 31u);
    words[2] = load_word((meta.p0 >> 15) & 31u);
    words[3] = load_word((meta.p0 >> 20) & 31u);
  } else if constexpr (kRateCode == 1) {
    const uint32_t i1 = meta.p0 >> 2;
    const uint32_t i0 = (i1 + 7u) & 7u;
    words[0] = load_word(i0);
    words[1] = load_word(i1);
  } else if constexpr (kRateCode == 2) {
    const uint32_t i1 = meta.p0 >> 1;
    const uint32_t i0 = (i1 + 15u) & 15u;
    words[0] = load_word(i0);
    words[1] = load_word(i1);
  } else if constexpr (kRateCode == 3) {
    words[0] = load_word(meta.p0 & 31u);
    words[1] = load_word((meta.p0 >> 5) & 31u);
  } else if constexpr (kRateCode == 4) {
    const uint32_t i1 = meta.p0;
    const uint32_t i0 = (i1 + 31u) & 31u;
    words[0] = load_word(i0);
    words[1] = load_word(i1);
  } else if constexpr (kRateCode == 5 || kRateCode == 6) {
    words[0] = load_word(meta.p0 & 63u);
    words[1] = load_word((meta.p0 >> 6) & 63u);
    words[2] = load_word(meta.p1 & 63u);
    words[3] = load_word((meta.p1 >> 6) & 63u);
  } else if constexpr (kRateCode == 7) {
    words[0] = load_word(meta.p0 & 63u);
    words[1] = load_word((meta.p0 >> 6) & 63u);
    words[2] = load_word((meta.p0 >> 12) & 63u);
  } else {  // kRateCode == 8
    const uint32_t lane = meta.p0;
    words[0] = load_word((2u * lane + 63u) & 63u);
    words[1] = load_word((2u * lane) & 63u);
    words[2] = load_word((2u * lane + 1u) & 63u);
  }
}

template <int kRateCode>
__device__ __forceinline__ void LoadLaneWordsAligned(const uint32_t* tile_words, const LaneBitMeta<kRateCode>& meta,
                                                     uint32_t (&words)[LaneBitMeta<kRateCode>::kLoadWords]) {
  LoadLaneWordsImpl<kRateCode>(meta, [tile_words](uint32_t idx) { return tile_words[idx]; }, words);
}

template <int kRateCode>
__device__ __forceinline__ void LoadLaneWordsUnaligned(const uint8_t* tile_bytes, const LaneBitMeta<kRateCode>& meta,
                                                       uint32_t (&words)[LaneBitMeta<kRateCode>::kLoadWords]) {
  LoadLaneWordsImpl<kRateCode>(
      meta, [tile_bytes](uint32_t idx) { return gguf_cuda::ReadU32Dev(tile_bytes + 4u * idx); }, words);
}

// Decodes pre-loaded tile words into an m16n8k16 A fragment holding 1x native EXL3 mul1 FP16 values:
//   frag_a[0] = (p0, p1) -> row g,     cols 2q, 2q+1
//   frag_a[1] = (p4, p5) -> row g + 8, cols 2q, 2q+1
//   frag_a[2] = (p2, p3) -> row g,     cols 2q+8, 2q+9
//   frag_a[3] = (p6, p7) -> row g + 8, cols 2q+8, 2q+9
template <int kRateCode>
__device__ __forceinline__ void DecodeMul1FromWords(const uint32_t (&words)[LaneBitMeta<kRateCode>::kLoadWords],
                                                    const LaneBitMeta<kRateCode>& meta, uint32_t (&frag_a)[4]) {
  uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
  if constexpr (kRateCode >= 9) {
    constexpr int kBase = LaneBitMeta<kRateCode>::kBaseBits;
    const uint32_t s7_sh = (meta.p0 >> 10) & 31u;
    const uint32_t s3_sh = (meta.p0 >> 25) & 31u;
    const uint32_t t7 = __funnelshift_r(words[1], words[0], s7_sh);
    s7 = t7 & 0xFFFFu;
    s6 = ExtractU16Const<kBase + 1>(t7);
    s5 = ExtractU16Const<2 * kBase + 1>(t7);
    s4 = ExtractU16Const<3 * kBase + 2>(t7);
    const uint32_t t3 = __funnelshift_r(words[3], words[2], s3_sh);
    s3 = t3 & 0xFFFFu;
    s2 = ExtractU16Const<kBase + 1>(t3);
    s1 = ExtractU16Const<2 * kBase + 1>(t3);
    s0 = ExtractU16Const<3 * kBase + 2>(t3);
  } else if constexpr (kRateCode == 1) {
    const uint32_t t_off = meta.p0 << 3;
    const uint32_t b = __funnelshift_r(words[1], words[0], (~t_off) & 24u);
    s7 = b & 0xFFFFu;
    s6 = ExtractU16Const<1>(b);
    s5 = ExtractU16Const<2>(b);
    s4 = ExtractU16Const<3>(b);
    s3 = ExtractU16Const<4>(b);
    s2 = ExtractU16Const<5>(b);
    s1 = ExtractU16Const<6>(b);
    s0 = ExtractU16Const<7>(b);
  } else if constexpr (kRateCode == 2) {
    const uint32_t t_off = meta.p0 << 3;
    const uint32_t b = __funnelshift_r(words[1], words[0], ((~t_off) & 8u) << 1);
    s7 = b & 0xFFFFu;
    s6 = ExtractU16Const<2>(b);
    s5 = ExtractU16Const<4>(b);
    s4 = ExtractU16Const<6>(b);
    s3 = ExtractU16Const<8>(b);
    s2 = ExtractU16Const<10>(b);
    s1 = ExtractU16Const<12>(b);
    s0 = ExtractU16Const<14>(b);
  } else if constexpr (kRateCode == 3) {
    const int sh = static_cast<int>((meta.p0 >> 10) & 31u);
    const uint32_t t7 = __funnelshift_r(words[1], words[0], sh);
    s7 = t7 & 0xFFFFu;
    s6 = (t7 >> 3) & 0xFFFFu;
    s5 = (t7 >> 6) & 0xFFFFu;
    s4 = (t7 >> 9) & 0xFFFFu;
    const uint32_t t3 = ExtractRight64(words[1], words[0], sh + 12);
    s3 = t3 & 0xFFFFu;
    s2 = (t3 >> 3) & 0xFFFFu;
    s1 = (t3 >> 6) & 0xFFFFu;
    s0 = (t3 >> 9) & 0xFFFFu;
  } else if constexpr (kRateCode == 4) {
    const uint32_t b = words[1];
    const uint32_t s = __funnelshift_r(b, words[0], 20u);
    s7 = b & 0xFFFFu;
    s6 = ExtractU16Const<4>(b);
    s5 = ExtractU16Const<8>(b);
    s4 = ExtractU16Const<12>(b);
    s3 = ExtractU16Const<16>(b);
    s2 = s & 0xFFFFu;
    s1 = ExtractU16Const<4>(s);
    s0 = ExtractU16Const<8>(s);
  } else if constexpr (kRateCode == 5 || kRateCode == 6) {
    const int sh0 = static_cast<int>((meta.p0 >> 12) & 31u);
    s3 = __funnelshift_r(words[1], words[0], sh0) & 0xFFFFu;
    s2 = ExtractRight64(words[1], words[0], sh0 + kRateCode) & 0xFFFFu;
    s1 = ExtractRight64(words[1], words[0], sh0 + 2 * kRateCode) & 0xFFFFu;
    s0 = ExtractRight64(words[1], words[0], sh0 + 3 * kRateCode) & 0xFFFFu;
    const int sh1 = static_cast<int>((meta.p1 >> 12) & 31u);
    s7 = __funnelshift_r(words[3], words[2], sh1) & 0xFFFFu;
    s6 = ExtractRight64(words[3], words[2], sh1 + kRateCode) & 0xFFFFu;
    s5 = ExtractRight64(words[3], words[2], sh1 + 2 * kRateCode) & 0xFFFFu;
    s4 = ExtractRight64(words[3], words[2], sh1 + 3 * kRateCode) & 0xFFFFu;
  } else if constexpr (kRateCode == 7) {
    const uint32_t sh = (meta.p0 >> 18) & 31u;
    const uint32_t lo = __funnelshift_r(words[2], words[1], sh);
    const uint32_t mid = __funnelshift_r(words[1], words[0], sh);
    const uint32_t hi = words[0] >> sh;
    const uint32_t m0 = __funnelshift_r(lo, mid, 21u);
    s7 = lo & 0xFFFFu;
    s6 = ExtractU16Const<7>(lo);
    s5 = ExtractU16Const<14>(lo);
    s4 = m0 & 0xFFFFu;
    s3 = ExtractU16Const<7>(m0);
    s2 = ExtractU16Const<14>(m0);
    s1 = ExtractU16Const<10>(mid);
    s0 = __funnelshift_r(mid, hi, 17u) & 0xFFFFu;
  } else {  // kRateCode == 8
    const uint32_t u0 = words[0];
    const uint32_t u1 = words[1];
    const uint32_t u2 = words[2];
    s7 = u2 & 0xFFFFu;
    s6 = ExtractU16Const<8>(u2);
    s5 = ExtractU16Const<16>(u2);
    s4 = __funnelshift_r(u2, u1, 24u) & 0xFFFFu;
    s3 = u1 & 0xFFFFu;
    s2 = ExtractU16Const<8>(u1);
    s1 = ExtractU16Const<16>(u1);
    s0 = __funnelshift_r(u1, u0, 24u) & 0xFFFFu;
  }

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

}  // namespace exl3
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
