// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Scalar CPU path for EXL3 cold experts of the MoEPacked offload decode: a 64K-entry table maps each 16-bit trellis
// state to its fp16-rounded mul1 value, and a per-rate table gives each tile position's state window. On x86-64 CPUs
// with AVX2, FMA and F16C, MatBlock runs TrellisBlockAvx2 (moe_packed_trellis_cpu_avx2.cc) instead, or with AVX-VNNI and
// int8 inputs requested, TrellisBlockAvxVnni. CPTC formats read INT8 activations (QuantizeRows) on every path.

#include "contrib_ops/cuda/moe/moe_packed_trellis_cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "contrib_ops/cpu/quantization/trellis_quant.h"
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
namespace moe_packed_trellis_cpu {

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

const std::vector<float>& CptcLut() {
  static const std::vector<float> lut = [] {
    std::vector<float> t(65536);
    for (uint32_t s = 0; s < 65536; ++s) {
      t[s] = static_cast<float>(trellis_quant::DecodeCptcStateInt8(s)) * trellis_quant::kCptcInvScale;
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
      // Build 512-bit paired-lane extraction tables for CPTC AVX-512:
      // g = 4*c + slot, where slot 0=(0+c,4+c), 1=(16+c,20+c), 2=(8+c,12+c), 3=(24+c,28+c).
      constexpr int kSlotVa[4] = {0, 16, 8, 24};
      constexpr int kSlotVb[4] = {4, 20, 12, 28};
      for (int c = 0; c < 4; ++c) {
        for (int slot = 0; slot < 4; ++slot) {
          const int g = 4 * c + slot;
          const int va = kSlotVa[slot] + c;
          const int vb = kSlotVb[slot] + c;
          t.simd.base512_a[g] = t.simd.base[va];
          t.simd.base512_b[g] = t.simd.base[vb];
          uint8_t* bi = t.simd.byte_idx512 + 64 * g;
          int32_t* sh = t.simd.shift512 + 16 * g;
          std::memcpy(bi + 0, t.simd.byte_idx + 32 * va + 0, 16);
          std::memcpy(bi + 16, t.simd.byte_idx + 32 * vb + 0, 16);
          std::memcpy(bi + 32, t.simd.byte_idx + 32 * va + 16, 16);
          std::memcpy(bi + 48, t.simd.byte_idx + 32 * vb + 16, 16);
          std::memcpy(sh + 0, t.simd.shift + 8 * va + 0, 16);
          std::memcpy(sh + 4, t.simd.shift + 8 * vb + 0, 16);
          std::memcpy(sh + 8, t.simd.shift + 8 * va + 4, 16);
          std::memcpy(sh + 12, t.simd.shift + 8 * vb + 4, 16);
          if (t.nw <= 32) {
            const int ps[16] = {
                8 * va + 0,
                8 * va + 1,
                8 * va + 2,
                8 * va + 3,
                8 * vb + 0,
                8 * vb + 1,
                8 * vb + 2,
                8 * vb + 3,
                8 * va + 4,
                8 * va + 5,
                8 * va + 6,
                8 * va + 7,
                8 * vb + 4,
                8 * vb + 5,
                8 * vb + 6,
                8 * vb + 7,
            };
            uint16_t cmask = 0;
            for (int lane_i = 0; lane_i < 16; ++lane_i) {
              const int p = ps[lane_i];
              const int sh_p = t.shift[p];
              const bool is_cross = (sh_p < 32);
              if (is_cross) cmask |= static_cast<uint16_t>(1u << lane_i);
              // When nw <= 16, pack W0 (0..15) and C0 (16..31) into a single vpermt2d index.
              t.simd.widx512[16 * g + lane_i] =
                  (t.nw <= 16) ? (static_cast<int32_t>(t.w0[p]) + (is_cross ? 16 : 0)) : static_cast<int32_t>(t.w0[p]);
              t.simd.wshift512[16 * g + lane_i] = is_cross ? (sh_p - 16) : (sh_p - 32);
            }
            t.simd.cross_mask512[g] = cmask;
          }
        }
      }
      if (t.nw <= 32) {
        for (int i = 0; i < 16; ++i) {
          t.simd.next_idx0[i] = (i < t.nw) ? ((i + 1) % t.nw) : 0;
          t.simd.next_idx1[i] = (16 + i < t.nw) ? ((16 + i + 1) % t.nw) : 0;
        }
      }
    }
    return all;
  }();
  return tables[bits];
}

[[maybe_unused]] void Fwht128(float* v) {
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

bool CpuHasAvx512Vnni() {
#if ORT_MOE_PACKED_EXL3_CPU_X86_64
  static const bool has = [] {
    if (!qmoe_shared::CpuHasAvx2FmaF16c()) return false;
#if defined(_MSC_VER)
    int regs[4] = {};
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if ((regs[2] & (1 << 27)) == 0) return false;  // OSXSAVE
    const uint64_t xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;  // XMM + YMM + opmask + ZMM
    __cpuidex(regs, 7, 0);
    const bool has_ebx = (regs[1] & (1 << 8)) != 0 && (regs[1] & (1 << 16)) != 0 && (regs[1] & (1 << 17)) != 0 &&
                         (regs[1] & (1 << 30)) != 0 && (regs[1] & (1 << 31)) != 0;
    const bool has_vnni = (regs[2] & (1 << 11)) != 0;
    return has_ebx && has_vnni;
#else
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("bmi2") &&
           __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#endif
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
#elif defined(_M_ARM64) || defined(__aarch64__)
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < k; b += 128) {
      RotateBlock128Neon(x[r] + b, suh + 2 * b, kInvSqrt128, out + static_cast<size_t>(r) * k + b);
    }
  }
#endif
#if !(defined(_M_ARM64) || defined(__aarch64__))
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
#endif
}

namespace {

// Portable form of QuantizeBlock128Avx2 with the same codes: nearbyint rounds to nearest even, as cvtps does under the
// default MXCSR.
[[maybe_unused]] float QuantizeBlock128Scalar(const float* x, int8_t* q, int* isum) {
  float amax = 0.0f;
  bool nonfinite = false;
  for (int i = 0; i < 128; ++i) {
    nonfinite = nonfinite || !std::isfinite(x[i]);
    amax = std::max(amax, std::fabs(x[i]));
  }
  if (nonfinite) {
    std::memset(q, 0, 128);
    *isum = 0;
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float inv_scale = amax > 0.0f ? 127.0f / amax : 0.0f;
  const bool reciprocal_overflows = amax > 0.0f && !(inv_scale <= std::numeric_limits<float>::max());
  int sum = 0;
  for (int i = 0; i < 128; ++i) {
    const float scaled = reciprocal_overflows ? (x[i] / amax) * 127.0f : x[i] * inv_scale;
    const int v = std::clamp(static_cast<int>(std::nearbyint(scaled)), -128, 127);
    q[i] = static_cast<int8_t>(v);
    sum += v;
  }
  *isum = sum;
  return amax;
}

// Scalar MatBlock body before the output transform. With xq, the activations are the dequantized INT8 rows.
void ScalarBlock(const uint8_t* codes, const PosTable& pt, const std::vector<float>& lut, int k, int n_tiles, int ob,
                 const float* xr, const QuantizedRows* xq, int rows, float* y) {
  const int kblocks = k / 128;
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
        float* acc = y + static_cast<size_t>(r) * 128 + t8 * 16;
        const size_t x0 = static_cast<size_t>(r) * k + kt * 16;
        const float d = xq != nullptr ? xq->scale[static_cast<size_t>(r) * kblocks + (kt * 16) / 128] : 0.0f;
        for (int i = 0; i < 16; ++i) {
          const float xv = xq != nullptr ? static_cast<float>(xq->q[x0 + i]) * d : xr[x0 + i];
          const float* ti = tile + i * 16;
          for (int o = 0; o < 16; ++o) acc[o] += ti[o] * xv;
        }
      }
    }
  }
}

}  // namespace

void QuantizeRows(const float* x, int rows, int k, int8_t* q, float* scale, int32_t* isum, float* xsum) {
  const int kblocks = k / 128;
#if ORT_MOE_PACKED_EXL3_CPU_X86_64
  static const bool use_avx2 = qmoe_shared::CpuHasAvx2FmaF16c();
#endif
  for (int r = 0; r < rows; ++r) {
    float sum = 0.0f;
    for (int b = 0; b < kblocks; ++b) {
      const float* xb = x + static_cast<size_t>(r) * k + b * 128;
      int8_t* qb = q + static_cast<size_t>(r) * k + b * 128;
      int s = 0;
#if ORT_MOE_PACKED_EXL3_CPU_X86_64
      const float amax = use_avx2 ? QuantizeBlock128Avx2(xb, qb, &s) : QuantizeBlock128Scalar(xb, qb, &s);
#elif defined(_M_ARM64) || defined(__aarch64__)
      const float amax = QuantizeBlock128Neon(xb, qb, &s);
#else
      const float amax = QuantizeBlock128Scalar(xb, qb, &s);
#endif
      const float d = amax / 127.0f;
      scale[static_cast<size_t>(r) * kblocks + b] = d;
      isum[static_cast<size_t>(r) * kblocks + b] = s;
      sum += static_cast<float>(s) * d;
    }
    xsum[r] = sum;
  }
}

bool MatBlockUsesInt8(int type, int rows, bool int8_x) {
  if (gguf_quant::IsCptcType(type)) return true;
#if ORT_MOE_PACKED_EXL3_CPU_X86_64 && defined(ORT_MOE_PACKED_EXL3_AVXVNNI)
  return int8_x && qmoe_shared::CpuHasAvx2FmaF16c() && CpuHasAvxVnni() && rows <= 16;
#else
  static_cast<void>(rows);
  static_cast<void>(int8_x);
  return false;
#endif
}

void MatBlock(const uint8_t* slab, int type, int k, int n, int ob, const float* xr, int rows, float* y, bool int8_x,
              const QuantizedRows* xq) {
  const PosTable& pt = Positions(gguf_quant::TrellisBits(type));
  const uint8_t* codes = slab;
  const int n_tiles = n / 16;
  const bool is_cptc = gguf_quant::IsCptcType(type);
  const bool use_int8 = MatBlockUsesInt8(type, rows, int8_x);
  QuantizedRows local;
  if (use_int8 && xq == nullptr) {
    thread_local std::vector<int8_t> q_buf;
    thread_local std::vector<float> scale_buf;
    thread_local std::vector<int32_t> isum_buf;
    thread_local std::vector<float> xsum_buf;
    const size_t blocks = static_cast<size_t>(rows) * (k / 128);
    q_buf.resize(static_cast<size_t>(rows) * k);
    scale_buf.resize(blocks);
    isum_buf.resize(blocks);
    xsum_buf.resize(static_cast<size_t>(rows));
    QuantizeRows(xr, rows, k, q_buf.data(), scale_buf.data(), isum_buf.data(), xsum_buf.data());
    local = QuantizedRows{q_buf.data(), scale_buf.data(), isum_buf.data(), xsum_buf.data()};
    xq = &local;
  }
  bool done = false;
#if ORT_MOE_PACKED_EXL3_CPU_X86_64
  static const bool use_avx2 = qmoe_shared::CpuHasAvx2FmaF16c();
  if (is_cptc) {
    // Optional ISA override for benchmarking/testing: "scalar", "avx2", "avxvnni", or "avx512" (default auto). Every
    // choice reads the same INT8 activations.
    static const std::string isa_override = []() {
#if defined(_MSC_VER)
      char* raw = nullptr;
      size_t len = 0;
      std::string out;
      if (_dupenv_s(&raw, &len, "ORT_MOE_PACKED_CPTC_CPU_ISA") == 0 && raw != nullptr) {
        out.assign(raw);
        std::free(raw);
      }
      return out;
#else
      const char* v = std::getenv("ORT_MOE_PACKED_CPTC_CPU_ISA");
      return v != nullptr ? std::string(v) : std::string{};
#endif
    }();
    static const bool use_avx512 = use_avx2 && CpuHasAvx512Vnni();
#if defined(ORT_MOE_PACKED_EXL3_AVXVNNI)
    static const bool use_avxvnni = use_avx2 && CpuHasAvxVnni();
#else
    constexpr bool use_avxvnni = false;
#endif
    if ((isa_override != "scalar") && use_avx2 && rows <= 16) {
      if (use_avx512 && (isa_override.empty() || isa_override == "avx512")) {
        CptcBlockAvx512Vnni(codes, pt.simd, k, n_tiles, ob, xq->q, xq->scale, xq->isum, rows, y);
      } else if (use_avxvnni && (isa_override.empty() || isa_override == "avxvnni")) {
#if defined(ORT_MOE_PACKED_EXL3_AVXVNNI)
        CptcBlockAvxVnni(codes, pt.simd, k, n_tiles, ob, xq->q, xq->scale, xq->isum, rows, y);
#endif
      } else {
        CptcBlockAvx2(codes, pt.simd, k, n_tiles, ob, xq->q, xq->scale, rows, y);
      }
      done = true;
    }
  } else {
#if defined(ORT_MOE_PACKED_EXL3_AVXVNNI)
    if (use_int8) {
      TrellisBlockAvxVnni(codes, pt.simd, k, n_tiles, ob, xq->q, xq->scale, xq->xsum, rows, y);
      done = true;
    }
#endif
    if (!done && use_avx2 && rows <= 16) {
      TrellisBlockAvx2(codes, pt.simd, k, n_tiles, ob, xr, rows, y);
      done = true;
    }
  }
#elif defined(_M_ARM64) || defined(__aarch64__)
  if (is_cptc && rows <= 16) {
    static const std::string isa_override = []() {
#if defined(_MSC_VER)
      char* raw = nullptr;
      size_t len = 0;
      std::string out;
      if (_dupenv_s(&raw, &len, "ORT_MOE_PACKED_CPTC_CPU_ISA") == 0 && raw != nullptr) {
        out.assign(raw);
        std::free(raw);
      }
      return out;
#else
      const char* v = std::getenv("ORT_MOE_PACKED_CPTC_CPU_ISA");
      return v != nullptr ? std::string(v) : std::string{};
#endif
    }();
    static const bool use_neon_sdot = CpuHasNeonDotProd();
    if (use_neon_sdot && isa_override != "scalar") {
      CptcBlockNeonDotProd(codes, pt.simd, k, n_tiles, ob, xq->q, xq->scale, rows, y);
      done = true;
    }
  }
#endif
  if (!done) {
    ScalarBlock(codes, pt, is_cptc ? CptcLut() : MulLut(), k, n_tiles, ob, xr, use_int8 ? xq : nullptr, rows, y);
  }
  const uint8_t* svh = slab + TrellisBytes(type, k, n) + 2 * (k + ob * 128);
#if ORT_MOE_PACKED_EXL3_CPU_X86_64
  if (use_avx2) {
    for (int r = 0; r < rows; ++r) FinishBlock128Avx2(y + static_cast<size_t>(r) * 128, svh, kInvSqrt128);
    return;
  }
#elif defined(_M_ARM64) || defined(__aarch64__)
  for (int r = 0; r < rows; ++r) FinishBlock128Neon(y + static_cast<size_t>(r) * 128, svh, kInvSqrt128);
#endif
#if !(defined(_M_ARM64) || defined(__aarch64__))
  for (int r = 0; r < rows; ++r) {
    float* v = y + static_cast<size_t>(r) * 128;
    Fwht128(v);
    for (int o = 0; o < 128; ++o) v[o] *= kInvSqrt128 * HalfBitsToFloat(gguf_quant::ReadU16Le(svh + 2 * o));
  }
#endif
}

}  // namespace moe_packed_trellis_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
