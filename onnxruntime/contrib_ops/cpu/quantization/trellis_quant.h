// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Host helpers for native EXL3 ("mul1") 16x16 trellis-coded quantized weights (packed_type 111..118, 122, 123).

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "core/common/float16.h"

namespace onnxruntime {
namespace contrib {
namespace trellis_quant {

// Self-describing container format for kPackedTypeCptcInt8Var (141) 1D uint8 MoEPacked weight blobs:
//   [CptcVarHeader (24 B)] [CptcVarExpertEntry x num_experts (16 B each)] [zero pad to 64 B] [expert slabs...]
// Each expert slab is a standard fixed-rate CPTC expert slab [trellis tiles, suh fp16[K], svh fp16[N], 16B pad].
inline constexpr uint32_t kCptcVarMagic = 0x56545043u;  // "CPTV" little-endian
inline constexpr uint32_t kCptcVarVersion = 1u;
inline constexpr size_t kCptcVarHeaderAlign = 64u;
// Upper bound on out_dim/in_dim; checked before any slab-size math so that products cannot overflow.
inline constexpr uint32_t kCptcVarMaxDim = 4096u;
inline constexpr uint32_t kCptcVarMaxExperts = 512u;

struct CptcVarHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t num_experts;
  uint32_t out_dim;
  uint32_t in_dim;
  uint32_t reserved;
};
static_assert(sizeof(CptcVarHeader) == 24, "CptcVarHeader must be 24 bytes");

struct CptcVarExpertEntry {
  uint64_t byte_offset;
  uint32_t byte_length;
  uint8_t packed_type;
  uint8_t bits_code;
  uint16_t pad;
};
static_assert(sizeof(CptcVarExpertEntry) == 16, "CptcVarExpertEntry must be 16 bytes");

inline size_t CptcVarDataStart(uint32_t num_experts) {
  const size_t raw = sizeof(CptcVarHeader) + static_cast<size_t>(num_experts) * sizeof(CptcVarExpertEntry);
  return (raw + kCptcVarHeaderAlign - 1u) & ~(kCptcVarHeaderAlign - 1u);
}

inline int64_t CptcSlabRowBytes(int type, int64_t k, int64_t n) {
  if (k <= 0 || n <= 0 || k > static_cast<int64_t>(kCptcVarMaxDim) || n > static_cast<int64_t>(kCptcVarMaxDim)) {
    return -1;
  }
  const int64_t base = gguf_quant::GgmlRowBytes(type, k);
  if (base <= 0) return -1;
  int64_t side = (2 * k + 2 * n + n - 1) / n;
  while ((n * (base + side)) % 16 != 0) ++side;
  return base + side;
}

inline bool CptcVarHeaderValid(const CptcVarHeader& hdr) {
  return hdr.magic == kCptcVarMagic && hdr.version == kCptcVarVersion && hdr.reserved == 0u &&
         hdr.num_experts > 0u && hdr.num_experts <= kCptcVarMaxExperts && hdr.out_dim > 0u && hdr.in_dim > 0u &&
         hdr.out_dim <= kCptcVarMaxDim && hdr.in_dim <= kCptcVarMaxDim && (hdr.out_dim % 128u) == 0u &&
         (hdr.in_dim % 128u) == 0u;
}

// Requires CptcVarHeaderValid(hdr), so every product below is bounded and cannot overflow.
inline bool CptcVarEntryValid(const CptcVarExpertEntry& ent, const CptcVarHeader& hdr, size_t data_start,
                              size_t size_bytes) {
  if (!gguf_quant::IsCptcMoEType(ent.packed_type)) return false;
  if (ent.bits_code != static_cast<uint8_t>(gguf_quant::TrellisBits(ent.packed_type))) return false;
  const int64_t rb = CptcSlabRowBytes(ent.packed_type, hdr.in_dim, hdr.out_dim);
  if (rb <= 0) return false;
  const uint64_t expected_len = static_cast<uint64_t>(hdr.out_dim) * static_cast<uint64_t>(rb);
  if (ent.byte_length != expected_len) return false;
  if ((ent.byte_offset & 15u) != 0u) return false;
  return ent.byte_offset >= data_start && ent.byte_offset <= size_bytes &&
         expected_len <= size_bytes - ent.byte_offset;
}

inline bool ParseCptcVarContainer(const uint8_t* data, size_t size_bytes, CptcVarHeader& out_hdr,
                                  std::vector<CptcVarExpertEntry>& out_entries) {
  if (data == nullptr || size_bytes < sizeof(CptcVarHeader)) return false;
  std::memcpy(&out_hdr, data, sizeof(CptcVarHeader));
  if (!CptcVarHeaderValid(out_hdr)) return false;
  const size_t data_start = CptcVarDataStart(out_hdr.num_experts);
  if (size_bytes < data_start) return false;
  out_entries.resize(out_hdr.num_experts);
  std::memcpy(out_entries.data(), data + sizeof(CptcVarHeader),
              static_cast<size_t>(out_hdr.num_experts) * sizeof(CptcVarExpertEntry));
  for (uint32_t e = 0; e < out_hdr.num_experts; ++e) {
    if (!CptcVarEntryValid(out_entries[e], out_hdr, data_start, size_bytes)) return false;
  }
  return true;
}

inline constexpr uint32_t kExl3Mul1Multiplier = 0x83DCD12Du;

// INT8-table CPTC (arXiv:2611.22019, L=16 unified pair, Q=6 mirrored 64-byte INT8 table, scale = 32):
// For a 16-bit state s, idx = (((s * a0) & 0xFFFF) >> 10) + (((s * a1) & 0xFFFF) >> 10) in [0, 126].
// Signed integer codepoint is kCptcInt8TableDown[idx] for idx < 64, else -kCptcInt8TableDown[126 - idx].
// Real weight value is codepoint * (1 / 32), which is exact in INT8 (at scale 1/32), FP16, BF16, and FP32.
inline constexpr uint16_t kCptcA0 = 0x9282u;
inline constexpr uint16_t kCptcA1 = 0xA981u;
inline constexpr float kCptcInvScale = 0.03125f;  // 1 / 32

inline constexpr int8_t kCptcInt8TableDown[64] = {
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

inline constexpr int8_t CptcTableLookup(uint32_t idx) {
  return idx < 64u ? kCptcInt8TableDown[idx] : static_cast<int8_t>(-kCptcInt8TableDown[126u - idx]);
}

inline constexpr int8_t DecodeCptcStateInt8(uint32_t state) {
  const uint32_t x0 = (static_cast<uint32_t>(static_cast<uint16_t>(state * kCptcA0))) >> 10;
  const uint32_t x1 = (static_cast<uint32_t>(static_cast<uint16_t>(state * kCptcA1))) >> 10;
  return CptcTableLookup(x0 + x1);
}

struct TrellisDesc {
  bool had_out{false};  // rows_kind == 1 (normalized 128-point Sylvester Hadamard)
  bool had_in{false};   // cols_kind == 1 (normalized 128-point Sylvester Hadamard)
};

inline bool ParseTrellisDesc(const std::vector<int64_t>& raw, int64_t k, int64_t n, TrellisDesc& out) {
  out = TrellisDesc{};
  if (k <= 0 || n <= 0 || (k % 16) != 0 || (n % 16) != 0) {
    return false;
  }
  if (raw.empty()) {
    return true;
  }
  if (raw.size() != 7 || raw[6] != 0) {
    return false;
  }
  auto parse_side = [](int64_t dim, int64_t kind, int64_t block, int64_t shards, bool& had128) -> bool {
    if (kind == 0) {
      had128 = false;
      return true;
    }
    if (kind == 1 && block == 128 && shards == 1 && (dim % 128) == 0) {
      had128 = true;
      return true;
    }
    return false;
  };
  return parse_side(n, raw[0], raw[1], raw[2], out.had_out) &&
         parse_side(k, raw[3], raw[4], raw[5], out.had_in);
}

// GatherPacked descriptor: gathered rows are never rotated, so rows_kind must be 0 and only the column side depends on
// the weights. It is checked at kernel creation, independent of the vocabulary size.
inline bool ParseGatherTrellisDesc(const std::vector<int64_t>& raw, int64_t k, TrellisDesc& out) {
  out = TrellisDesc{};
  if (!raw.empty() && (raw.size() != 7 || raw[0] != 0)) {
    return false;
  }
  // With rows_kind == 0 the row side only needs a positive multiple of 16; any such stand-in for vocab_size works.
  constexpr int64_t kAnyRowCount = 16;
  return ParseTrellisDesc(raw, k, kAnyRowCount, out) && !out.had_out;
}

inline void Hadamard128Cpu(float* v, int64_t n) {
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  for (int64_t base = 0; base < n; base += 128) {
    float* u = v + base;
    for (int64_t h = 1; h < 128; h *= 2) {
      for (int64_t i = 0; i < 128; i += 2 * h) {
        for (int64_t j = i; j < i + h; ++j) {
          const float a = u[j];
          const float b = u[j + h];
          u[j] = a + b;
          u[j + h] = a - b;
        }
      }
    }
    for (int64_t i = 0; i < 128; ++i) {
      u[i] *= kInvSqrt128;
    }
  }
}

#if !defined(__CUDA_ARCH__)
inline float DecodeExl3Value(const uint8_t* tile, int rate_code, int ring_pos) {
  const bool is_half = rate_code >= 9;
  const int base = is_half ? (rate_code - 7) : rate_code;
  const int total_bits = 256 * base + (is_half ? 128 : 0);
  const int tile_words = total_bits / 32;
  const int end_bit = (ring_pos + 1) * base + (is_half ? ((ring_pos + 1) / 2) : 0);
  const int start_bit = (end_bit - 16 + total_bits) % total_bits;
  const int w = start_bit >> 5;
  const int o = start_bit & 31;
  const uint64_t pair = (static_cast<uint64_t>(gguf_quant::ReadU32Le(tile + 4 * w)) << 32) |
                        gguf_quant::ReadU32Le(tile + 4 * ((w + 1) % tile_words));
  const uint32_t state = static_cast<uint32_t>(pair >> (48 - o)) & 0xFFFFu;
  const uint32_t x = state * kExl3Mul1Multiplier;
  const uint32_t sum = (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
  const float value = std::fma(MLFloat16::FromBits(static_cast<uint16_t>(0x6400u + sum)).ToFloat(),
                               MLFloat16::FromBits(0x1EEEu).ToFloat(),
                               MLFloat16::FromBits(0xC931u).ToFloat());
  return MLFloat16(value).ToFloat();
}

// Decode an embedding row from input-tile-major native EXL3 codes. Requires !desc.had_out.
inline bool GatherRowCpu(const uint8_t* codes, int rate_code, int64_t k, int64_t vocab_size, int64_t row_idx,
                         const float* pre, const float* post, const TrellisDesc& desc, float* out) {
  if (desc.had_out || row_idx < 0 || row_idx >= vocab_size || (k % 16) != 0 || (vocab_size % 16) != 0) {
    return false;
  }
  const int64_t kt = k / 16;
  const int64_t nt = vocab_size / 16;
  const int nw = rate_code >= 9 ? 8 * (rate_code - 7) + 4 : 8 * rate_code;
  const int64_t tile_row = row_idx / 16;
  const int r = static_cast<int>(row_idx % 16);
  for (int64_t i = 0; i < kt; ++i) {
    const int64_t tile_idx = i * nt + tile_row;
    const uint8_t* tile = codes + static_cast<size_t>(tile_idx) * nw * sizeof(uint32_t);
    for (int c = 0; c < 16; ++c) {
      const int p = 8 * (4 * (r % 8) + (c % 8) / 2) + 4 * (r / 8) + 2 * (c / 8) + (c % 2);
      out[16 * i + c] = DecodeExl3Value(tile, rate_code, p);
    }
  }
  if (desc.had_in) {
    Hadamard128Cpu(out, k);
  }
  if (pre != nullptr) {
    for (int64_t j = 0; j < k; ++j) {
      out[j] *= pre[j];
    }
  }
  if (post != nullptr) {
    const float post_val = post[row_idx];
    for (int64_t j = 0; j < k; ++j) {
      out[j] *= post_val;
    }
  }
  return true;
}
#endif  // !defined(__CUDA_ARCH__)

}  // namespace trellis_quant
}  // namespace contrib
}  // namespace onnxruntime
