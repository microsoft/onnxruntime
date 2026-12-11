// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Scalar CPU path for EXL3 cold experts of the MoEPacked offload decode: a 64K-entry table maps each 16-bit trellis
// state to its fp16-rounded mul1 value, and a per-rate table gives each tile position's state window. On x86-64 CPUs
// with AVX2, FMA and F16C, MatBlock runs TrellisBlockAvx2 (moe_packed_exl3_cpu_avx2.cc) instead, or with AVX-VNNI and
// int8 inputs requested, TrellisBlockAvxVnni.

#include "contrib_ops/cuda/moe/moe_packed_exl3_cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "core/common/common.h"

#if (defined(_M_AMD64) && !defined(_M_ARM64EC)) || defined(__x86_64__)
#define ORT_MOE_PACKED_EXL3_CPU_X86_64 1
#include "contrib_ops/cpu/moe/qmoe_shared_layout.h"
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define ORT_MOE_PACKED_EXL3_CPU_X86_64 0
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_exl3_cpu {

namespace {

constexpr uint32_t kMult = 0x83DCD12Du;
constexpr float kInvSqrt128 = 0.08838834764831845f;

float HalfBitsToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
  const uint32_t exp = (h >> 10) & 0x1F;
  const uint32_t man = h & 0x3FF;
  if (exp == 0) {
    const float v = static_cast<float>(man) * 5.9604644775390625e-8f;  // 2^-24, exact
    return sign ? -v : v;
  }
  const uint32_t bits = sign | (exp == 31 ? (0xFFu << 23) | (man << 13) : ((exp + 112) << 23) | (man << 13));
  float v;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

// Round to the nearest fp16 value, ties to even (the value stays far from the fp16 overflow range).
float RoundToHalf(double v) {
  if (v == 0.0) return 0.0f;
  int e = 0;
  std::frexp(v, &e);
  const double q = std::ldexp(1.0, std::max(e - 11, -24));
  return static_cast<float>(std::nearbyint(v / q) * q);
}

const std::vector<float>& MulLut() {
  static const std::vector<float> lut = [] {
    std::vector<float> t(65536);
    const double inv = HalfBitsToFloat(0x1EEE);
    const double bias = HalfBitsToFloat(0xC931);
    for (uint32_t s = 0; s < 65536; ++s) {
      const uint32_t p = s * kMult;
      const uint32_t sum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
      t[s] = RoundToHalf((1024.0 + sum) * inv + bias);
    }
    return t;
  }();
  return lut;
}

struct PosTable {
  int nw{0};
  std::array<uint8_t, 256> w0{}, w1{}, shift{}, dst{};  // dst = input * 16 + output within the tile
  TilePositions simd;
};

const PosTable& Positions(int bits) {
  static const std::array<PosTable, 11> tables = [] {
    std::array<PosTable, 11> all{};
    for (int b : {1, 2, 3, 4, 5, 6, 9, 10}) {
      const bool frac = b >= 9;
      const int base = frac ? b - 7 : b;
      const auto end = [&](int count) { return count * base + (frac ? count / 2 : 0); };
      const int total = end(256);
      PosTable& t = all[b];
      t.nw = total / 32;
      t.simd.nw = t.nw;
      for (int p = 0; p < 256; ++p) {
        const int s = (end(p + 1) - 16 + total) % total;
        const int w0 = s >> 5;
        t.w0[p] = static_cast<uint8_t>(w0);
        t.w1[p] = static_cast<uint8_t>((w0 + 1) % t.nw);
        t.shift[p] = static_cast<uint8_t>(48 - (s & 31));
        if (p % 8 == 0) t.simd.base[p / 8] = w0;
        // Eight states span at most four words, including a state crossing the last word boundary.
        const int delta = (w0 - t.simd.base[p / 8] + t.nw) % t.nw;
        const int sh = t.shift[p];
        uint8_t* idx = t.simd.byte_idx + 4 * p;
        const int off = 4 * delta;
        // A window in hi uses its four bytes; a crossing window uses lo's high half followed by hi's low half.
        if (sh >= 32) {
          for (int j = 0; j < 4; ++j) idx[j] = static_cast<uint8_t>(off + j);
          t.simd.shift[p] = sh - 32;
        } else {
          idx[0] = static_cast<uint8_t>(off + 6);
          idx[1] = static_cast<uint8_t>(off + 7);
          idx[2] = static_cast<uint8_t>(off);
          idx[3] = static_cast<uint8_t>(off + 1);
          t.simd.shift[p] = sh - 16;
        }
        // ExtractStates8 broadcasts only 16 bytes (four words) per group.
        ORT_ENFORCE(*std::max_element(idx, idx + 4) < 16, "EXL3 state window exceeds four words for bits=", b);
        const int lane = p / 8, j = p % 8;
        const int out = lane / 4 + 8 * ((j >> 2) & 1);
        const int in = (lane % 4) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
        t.dst[p] = static_cast<uint8_t>(in * 16 + out);
      }
    }
    return all;
  }();
  return tables[bits];
}

void Fwht128(float* v) {
  for (int h = 1; h < 128; h <<= 1) {
    for (int i = 0; i < 128; i += 2 * h) {
      for (int j = i; j < i + h; ++j) {
        const float a = v[j], b = v[j + h];
        v[j] = a + b;
        v[j + h] = a - b;
      }
    }
  }
}

int64_t TrellisBytes(int type, int k, int n) {
  return gguf_quant::GgmlRowBytes(type, k) * n;
}

}  // namespace

bool CpuHasAvxVnni() {
#if ORT_MOE_PACKED_EXL3_CPU_X86_64 && defined(ORT_MOE_PACKED_EXL3_AVXVNNI)
  static const bool has = [] {
    if (!qmoe_shared::CpuHasAvx2FmaF16c()) return false;
    unsigned int eax = 0;
#if defined(_MSC_VER)
    int regs[4] = {};
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 7, 1);
    eax = static_cast<unsigned int>(regs[0]);
#else
    unsigned int ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(7, 1, eax, ebx, ecx, edx);
#endif
    return (eax & (1u << 4)) != 0;  // CPUID.(EAX=7,ECX=1):EAX[4] = AVX-VNNI
  }();
  return has;
#else
  return false;
#endif
}

int64_t SlabRowBytes(int type, int64_t k, int64_t n) {
  const int64_t base = gguf_quant::GgmlRowBytes(type, k);
  if (base <= 0 || n <= 0) return -1;
  int64_t side = (2 * k + 2 * n + n - 1) / n;
  while ((n * (base + side)) % 16 != 0) ++side;
  return base + side;
}

void RotateRows(const float* const* x, int rows, const uint8_t* slab, int type, int k, int n, float* out) {
  const uint8_t* suh = slab + TrellisBytes(type, k, n);
#if ORT_MOE_PACKED_EXL3_CPU_X86_64
  static const bool use_avx2 = qmoe_shared::CpuHasAvx2FmaF16c();
  if (use_avx2) {
    for (int r = 0; r < rows; ++r) {
      for (int b = 0; b < k; b += 128) {
        RotateBlock128Avx2(x[r] + b, suh + 2 * b, kInvSqrt128, out + static_cast<size_t>(r) * k + b);
      }
    }
    return;
  }
#endif
  float s[128];
  for (int b = 0; b < k; b += 128) {
    for (int i = 0; i < 128; ++i) s[i] = HalfBitsToFloat(gguf_quant::ReadU16Le(suh + 2 * (b + i)));
    for (int r = 0; r < rows; ++r) {
      float* o = out + static_cast<size_t>(r) * k + b;
      for (int i = 0; i < 128; ++i) o[i] = x[r][b + i] * s[i];
      Fwht128(o);
      for (int i = 0; i < 128; ++i) o[i] *= kInvSqrt128;
    }
  }
}

void MatBlock(const uint8_t* slab, int type, int k, int n, int ob, const float* xr, int rows, float* y, bool int8_x) {
  const PosTable& pt = Positions(gguf_quant::TrellisBits(type));
  const uint8_t* codes = slab;
  const int n_tiles = n / 16;
#if ORT_MOE_PACKED_EXL3_CPU_X86_64
  static const bool use_avx2 = qmoe_shared::CpuHasAvx2FmaF16c();
#if defined(ORT_MOE_PACKED_EXL3_AVXVNNI)
  static const bool use_vnni = use_avx2 && CpuHasAvxVnni();
  if (int8_x && use_vnni && rows <= 16) {
    // Each call quantizes its rows again: k values against the k * 128 multiply-adds of the block.
    thread_local std::vector<int8_t> xq;
    thread_local std::vector<float> xscale;
    float xsum[16];
    const int kblocks = k / 128;
    xq.resize(static_cast<size_t>(rows) * k);
    xscale.resize(static_cast<size_t>(rows) * kblocks);
    for (int r = 0; r < rows; ++r) {
      float sum = 0.0f;
      for (int b = 0; b < kblocks; ++b) {
        const float* xb = xr + static_cast<size_t>(r) * k + b * 128;
        int8_t* qb = xq.data() + static_cast<size_t>(r) * k + b * 128;
        int isum = 0;
        const float d = QuantizeBlock128Avx2(xb, qb, &isum) / 127.0f;
        xscale[static_cast<size_t>(r) * kblocks + b] = d;
        sum += static_cast<float>(isum) * d;
      }
      xsum[r] = sum;
    }
    TrellisBlockAvxVnni(codes, pt.simd, k, n_tiles, ob, xq.data(), xscale.data(), xsum, rows, y);
  } else
#else
  static_cast<void>(int8_x);
#endif
      if (use_avx2 && rows <= 16) {
    TrellisBlockAvx2(codes, pt.simd, k, n_tiles, ob, xr, rows, y);
  } else
#else
  static_cast<void>(int8_x);
#endif
  {
    const std::vector<float>& lut = MulLut();
    std::memset(y, 0, static_cast<size_t>(rows) * 128 * sizeof(float));
    float tile[256];
    for (int kt = 0; kt < k / 16; ++kt) {
      for (int t8 = 0; t8 < 8; ++t8) {
        const uint8_t* w = codes + (static_cast<int64_t>(kt) * n_tiles + ob * 8 + t8) * pt.nw * sizeof(uint32_t);
        for (int p = 0; p < 256; ++p) {
          const uint64_t pair = (static_cast<uint64_t>(gguf_quant::ReadU32Le(w + 4 * pt.w0[p])) << 32) |
                                gguf_quant::ReadU32Le(w + 4 * pt.w1[p]);
          tile[pt.dst[p]] = lut[static_cast<uint32_t>(pair >> pt.shift[p]) & 0xFFFFu];
        }
        for (int r = 0; r < rows; ++r) {
          const float* xs = xr + static_cast<size_t>(r) * k + kt * 16;
          float* acc = y + static_cast<size_t>(r) * 128 + t8 * 16;
          for (int i = 0; i < 16; ++i) {
            const float xv = xs[i];
            const float* ti = tile + i * 16;
            for (int o = 0; o < 16; ++o) acc[o] += ti[o] * xv;
          }
        }
      }
    }
  }
  const uint8_t* svh = slab + TrellisBytes(type, k, n) + 2 * (k + ob * 128);
#if ORT_MOE_PACKED_EXL3_CPU_X86_64
  if (use_avx2) {
    for (int r = 0; r < rows; ++r) FinishBlock128Avx2(y + static_cast<size_t>(r) * 128, svh, kInvSqrt128);
    return;
  }
#endif
  for (int r = 0; r < rows; ++r) {
    float* v = y + static_cast<size_t>(r) * 128;
    Fwht128(v);
    for (int o = 0; o < 128; ++o) v[o] *= kInvSqrt128 * HalfBitsToFloat(gguf_quant::ReadU16Le(svh + 2 * o));
  }
}

}  // namespace moe_packed_exl3_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
