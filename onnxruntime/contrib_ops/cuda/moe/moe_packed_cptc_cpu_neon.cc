// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// ARM64 NEON + DotProd (SDOT) body of the INT8-table CPTC cold-expert MatBlock, plus NEON RotateBlock128,
// QuantizeBlock128, and FinishBlock128 helpers (see moe_packed_trellis_cpu.cc).

#include "contrib_ops/cuda/moe/moe_packed_trellis_cpu.h"

#if defined(_M_ARM64) || defined(__aarch64__)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(_M_ARM64)
#include <arm64_neon.h>
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif
#else
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_trellis_cpu {

namespace {

constexpr int kMaxRows = 16;

alignas(16) constexpr int8_t kCptcDownNeon[64] = {
    -124,
    -110,
    -100,
    -94,
    -89,
    -85,
    -81,
    -78,
    -75,
    -73,
    -70,
    -68,
    -66,
    -64,
    -62,
    -60,
    -58,
    -57,
    -55,
    -53,
    -52,
    -50,
    -49,
    -47,
    -46,
    -45,
    -43,
    -42,
    -41,
    -39,
    -38,
    -37,
    -36,
    -35,
    -33,
    -32,
    -31,
    -30,
    -29,
    -28,
    -26,
    -25,
    -24,
    -23,
    -22,
    -21,
    -20,
    -19,
    -17,
    -16,
    -15,
    -14,
    -13,
    -12,
    -11,
    -10,
    -8,
    -7,
    -6,
    -5,
    -4,
    -2,
    -1,
    0,
};

inline float HalfBitsToFloatNeon(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t man = h & 0x3FFu;
  if (exp == 0u) {
    const float v = static_cast<float>(man) * 5.9604644775390625e-8f;
    return sign ? -v : v;
  }
  const uint32_t bits = sign | (exp == 31u ? (0xFFu << 23) | (man << 13) : ((exp + 112u) << 23) | (man << 13));
  float v;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline void Fwht128Neon(float32x4_t v[32]) {
  // h = 1 (pairs within each float32x4_t: [0,1] and [2,3])
  for (int i = 0; i < 32; ++i) {
    const float32x4_t even = vtrn1q_f32(v[i], v[i]);
    const float32x4_t odd = vtrn2q_f32(v[i], v[i]);
    const float32x4_t sum = vaddq_f32(even, odd);
    const float32x4_t diff = vsubq_f32(even, odd);
    // [a0+a1, a0-a1, a2+a3, a2-a3]
    v[i] = vtrn1q_f32(sum, diff);
  }
  // h = 2 (swap low/high 64-bit halves within each float32x4_t)
  for (int i = 0; i < 32; ++i) {
    const float32x2_t lo = vget_low_f32(v[i]);
    const float32x2_t hi = vget_high_f32(v[i]);
    v[i] = vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
  }
  // h = 4, 8, 16, 32, 64 (vector strides 1, 2, 4, 8, 16)
  for (int stride = 1; stride < 32; stride <<= 1) {
    for (int i = 0; i < 32; i += 2 * stride) {
      for (int j = i; j < i + stride; ++j) {
        const float32x4_t a = v[j];
        const float32x4_t b = v[j + stride];
        v[j] = vaddq_f32(a, b);
        v[j + stride] = vsubq_f32(a, b);
      }
    }
  }
}

inline void ExtractStates8Neon(const uint32_t* wext, const TilePositions& pos, int v,
                               uint16x4_t& out_lo, uint16x4_t& out_hi) {
  const uint8x16_t win = vld1q_u8(reinterpret_cast<const uint8_t*>(wext + pos.base[v]));
  const uint8x16_t idx_lo = vld1q_u8(pos.byte_idx + 32 * v);
  const uint8x16_t idx_hi = vld1q_u8(pos.byte_idx + 32 * v + 16);
  const uint32x4_t d_lo = vreinterpretq_u32_u8(vqtbl1q_u8(win, idx_lo));
  const uint32x4_t d_hi = vreinterpretq_u32_u8(vqtbl1q_u8(win, idx_hi));
  const int32x4_t sh_lo = vnegq_s32(vld1q_s32(pos.shift + 8 * v));
  const int32x4_t sh_hi = vnegq_s32(vld1q_s32(pos.shift + 8 * v + 4));
  out_lo = vmovn_u32(vshlq_u32(d_lo, sh_lo));
  out_hi = vmovn_u32(vshlq_u32(d_hi, sh_hi));
}

// Decode 16 16-bit CPTC states (two uint16x8_t) -> 16 signed int8 weights via 16-bit vmulq_u16
// and a single-instruction 64-byte NEON table lookup (vqtbl4q_s8) + sign mirror.
inline int8x16_t DecodeCptc16SignedNeon(uint16x8_t s0, uint16x8_t s1, uint16x8_t a0, uint16x8_t a1,
                                        int8x16x4_t tbl, uint8x16_t c63, uint8x16_t c126) {
  const uint16x8_t i0 = vaddq_u16(vshrq_n_u16(vmulq_u16(s0, a0), 10), vshrq_n_u16(vmulq_u16(s0, a1), 10));
  const uint16x8_t i1 = vaddq_u16(vshrq_n_u16(vmulq_u16(s1, a0), 10), vshrq_n_u16(vmulq_u16(s1, a1), 10));
  const uint8x16_t idx8 = vcombine_u8(vmovn_u16(i0), vmovn_u16(i1));
  const uint8x16_t gt63 = vcgtq_u8(idx8, c63);
  const uint8x16_t folded = vbslq_u8(gt63, vsubq_u8(c126, idx8), idx8);
  const int8x16_t val = vqtbl4q_s8(tbl, folded);
  return vbslq_s8(gt63, vnegq_s8(val), val);
}

inline uint32_t PackInput4I8Neon(const int8_t* x, int c) {
  const uint32_t b0 = static_cast<uint8_t>(x[2 * c]);
  const uint32_t b1 = static_cast<uint8_t>(x[2 * c + 1]);
  const uint32_t b2 = static_cast<uint8_t>(x[2 * c + 8]);
  const uint32_t b3 = static_cast<uint8_t>(x[2 * c + 9]);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

}  // namespace

bool CpuHasNeonDotProd() {
  static const bool has = [] {
#if defined(_M_ARM64)
    return IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
#elif defined(__linux__) && defined(AT_HWCAP)
    constexpr unsigned long kHwcapAsimddp = 1UL << 20;
    return (getauxval(AT_HWCAP) & kHwcapAsimddp) != 0;
#elif defined(__ARM_FEATURE_DOTPROD)
    return true;
#else
    return false;
#endif
  }();
  return has;
}

void RotateBlock128Neon(const float* x, const uint8_t* suh, float scale, float* out) {
  float32x4_t v[32];
  for (int i = 0; i < 32; ++i) {
    alignas(16) float s[4];
    for (int j = 0; j < 4; ++j) {
      s[j] = HalfBitsToFloatNeon(gguf_quant::ReadU16Le(suh + 2 * (4 * i + j)));
    }
    v[i] = vmulq_f32(vld1q_f32(x + 4 * i), vld1q_f32(s));
  }
  Fwht128Neon(v);
  const float32x4_t sc = vdupq_n_f32(scale);
  for (int i = 0; i < 32; ++i) {
    vst1q_f32(out + 4 * i, vmulq_f32(v[i], sc));
  }
}

void FinishBlock128Neon(float* y, const uint8_t* svh, float scale) {
  float32x4_t v[32];
  for (int i = 0; i < 32; ++i) {
    v[i] = vld1q_f32(y + 4 * i);
  }
  Fwht128Neon(v);
  for (int i = 0; i < 32; ++i) {
    alignas(16) float s[4];
    for (int j = 0; j < 4; ++j) {
      s[j] = scale * HalfBitsToFloatNeon(gguf_quant::ReadU16Le(svh + 2 * (4 * i + j)));
    }
    vst1q_f32(y + 4 * i, vmulq_f32(v[i], vld1q_f32(s)));
  }
}

float QuantizeBlock128Neon(const float* x, int8_t* q, int* isum) {
  const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
  float32x4_t vmax0 = vdupq_n_f32(0.0f);
  float32x4_t vmax1 = vdupq_n_f32(0.0f);
  uint32x4_t nonfin = vdupq_n_u32(0u);
  for (int i = 0; i < 32; i += 2) {
    const float32x4_t a = vld1q_f32(x + 4 * i);
    const float32x4_t b = vld1q_f32(x + 4 * (i + 1));
    nonfin = vorrq_u32(nonfin, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a), exp_mask), exp_mask));
    nonfin = vorrq_u32(nonfin, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b), exp_mask), exp_mask));
    vmax0 = vmaxq_f32(vmax0, vabsq_f32(a));
    vmax1 = vmaxq_f32(vmax1, vabsq_f32(b));
  }
  if (vmaxvq_u32(nonfin) != 0u) {
    std::memset(q, 0, 128);
    *isum = 0;
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
  const float inv_scale = amax > 0.0f ? 127.0f / amax : 0.0f;
  const bool reciprocal_overflows = amax > 0.0f && !(inv_scale <= std::numeric_limits<float>::max());
  const float32x4_t v_inv = vdupq_n_f32(inv_scale);
  const float32x4_t v_amax = vdupq_n_f32(amax);
  const float32x4_t v_127 = vdupq_n_f32(127.0f);
  const int32x4_t lo_clamp = vdupq_n_s32(-128);
  const int32x4_t hi_clamp = vdupq_n_s32(127);
  int32x4_t sum_v = vdupq_n_s32(0);

  for (int i = 0; i < 128; i += 16) {
    int32x4_t qi[4];
    for (int k = 0; k < 4; ++k) {
      const float32x4_t xv = vld1q_f32(x + i + 4 * k);
      const float32x4_t sc = reciprocal_overflows ? vmulq_f32(vdivq_f32(xv, v_amax), v_127) : vmulq_f32(xv, v_inv);
      const int32x4_t r = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vrndnq_f32(sc)), lo_clamp), hi_clamp);
      qi[k] = r;
      sum_v = vaddq_s32(sum_v, r);
    }
    const int16x8_t p01 = vcombine_s16(vqmovn_s32(qi[0]), vqmovn_s32(qi[1]));
    const int16x8_t p23 = vcombine_s16(vqmovn_s32(qi[2]), vqmovn_s32(qi[3]));
    vst1q_s8(q + i, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
  }
  *isum = vaddvq_s32(sum_v);
  return amax;
}

void CptcBlockNeonDotProd(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob,
                          const int8_t* xq, const float* xscale, int rows, float* y) {
  const int nw = pos.nw;
  const int kblocks = k / 128;
  const uint16x8_t a0 = vdupq_n_u16(0x9282u);
  const uint16x8_t a1 = vdupq_n_u16(0xA981u);
  const int8x16x4_t tbl = {{
      vld1q_s8(kCptcDownNeon + 0),
      vld1q_s8(kCptcDownNeon + 16),
      vld1q_s8(kCptcDownNeon + 32),
      vld1q_s8(kCptcDownNeon + 48),
  }};
  const uint8x16_t c63 = vdupq_n_u8(63);
  const uint8x16_t c126 = vdupq_n_u8(126);

  // Per-tile 4 NEON accumulators: [out 0..3], [out 4..7], [out 8..11], [out 12..15].
  alignas(16) float32x4_t accf[kMaxRows][8][4];
  alignas(16) int32x4_t acci[kMaxRows][8][4];
  alignas(16) int8x16_t xc[kMaxRows][4];
  uint32_t wext[64 + 8];
  std::memset(accf, 0, sizeof(float32x4_t) * 32 * static_cast<size_t>(rows));

  for (int kb = 0; kb < kblocks; ++kb) {
    std::memset(acci, 0, sizeof(int32x4_t) * 32 * static_cast<size_t>(rows));
    for (int kt = kb * 8; kt < kb * 8 + 8; ++kt) {
      for (int r = 0; r < rows; ++r) {
        const int8_t* x = xq + static_cast<size_t>(r) * k + kt * 16;
        for (int c = 0; c < 4; ++c) {
          xc[r][c] = vreinterpretq_s8_u32(vdupq_n_u32(PackInput4I8Neon(x, c)));
        }
      }
      for (int t8 = 0; t8 < 8; ++t8) {
        const uint8_t* w = codes + (static_cast<int64_t>(kt) * n_tiles + ob * 8 + t8) * nw * sizeof(uint32_t);
        std::memcpy(wext, w, sizeof(uint32_t) * nw);
        std::memcpy(wext + nw, w, sizeof(uint32_t) * 8);
        for (int c = 0; c < 4; ++c) {
          uint16x4_t l0, h0, l1, h1, l2, h2, l3, h3;
          ExtractStates8Neon(wext, pos, 0 + c, l0, h0);
          ExtractStates8Neon(wext, pos, 4 + c, l1, h1);
          ExtractStates8Neon(wext, pos, 8 + c, l2, h2);
          ExtractStates8Neon(wext, pos, 12 + c, l3, h3);
          const int8x16_t w_03 = DecodeCptc16SignedNeon(vcombine_u16(l0, l1), vcombine_u16(l2, l3), a0, a1, tbl, c63, c126);
          const int8x16_t w_8b = DecodeCptc16SignedNeon(vcombine_u16(h0, h1), vcombine_u16(h2, h3), a0, a1, tbl, c63, c126);

          uint16x4_t l4, h4, l5, h5, l6, h6, l7, h7;
          ExtractStates8Neon(wext, pos, 16 + c, l4, h4);
          ExtractStates8Neon(wext, pos, 20 + c, l5, h5);
          ExtractStates8Neon(wext, pos, 24 + c, l6, h6);
          ExtractStates8Neon(wext, pos, 28 + c, l7, h7);
          const int8x16_t w_47 = DecodeCptc16SignedNeon(vcombine_u16(l4, l5), vcombine_u16(l6, l7), a0, a1, tbl, c63, c126);
          const int8x16_t w_cf = DecodeCptc16SignedNeon(vcombine_u16(h4, h5), vcombine_u16(h6, h7), a0, a1, tbl, c63, c126);

          for (int r = 0; r < rows; ++r) {
            const int8x16_t xv = xc[r][c];
            acci[r][t8][0] = vdotq_s32(acci[r][t8][0], w_03, xv);
            acci[r][t8][1] = vdotq_s32(acci[r][t8][1], w_47, xv);
            acci[r][t8][2] = vdotq_s32(acci[r][t8][2], w_8b, xv);
            acci[r][t8][3] = vdotq_s32(acci[r][t8][3], w_cf, xv);
          }
        }
      }
    }
    for (int r = 0; r < rows; ++r) {
      const float32x4_t sc = vdupq_n_f32(xscale[r * kblocks + kb] * 0.03125f);
      float32x4_t* af = &accf[r][0][0];
      const int32x4_t* ai = &acci[r][0][0];
      for (int i = 0; i < 32; ++i) {
        af[i] = vfmaq_f32(af[i], vcvtq_f32_s32(ai[i]), sc);
      }
    }
  }

  for (int r = 0; r < rows; ++r) {
    for (int t8 = 0; t8 < 8; ++t8) {
      float* out = y + static_cast<size_t>(r) * 128 + t8 * 16;
      vst1q_f32(out + 0, accf[r][t8][0]);
      vst1q_f32(out + 4, accf[r][t8][1]);
      vst1q_f32(out + 8, accf[r][t8][2]);
      vst1q_f32(out + 12, accf[r][t8][3]);
    }
  }
}

}  // namespace moe_packed_trellis_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#endif  // defined(_M_ARM64) || defined(__aarch64__)
