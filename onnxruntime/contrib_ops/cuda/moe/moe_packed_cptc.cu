// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// INT8-table CPTC (arXiv:2611.22019, Q=6 mirrored 64-byte INT8 table, scale 32) experts for MoEPacked.
// Expert slabs reuse the EXL3 slab layout: [trellis tiles (k-tile major, 16x16), suh fp16[K], svh fp16[N], zero pad].
//   - Decode (8 routes/pass, 16 warps): exact FP16 rotated activations x 128-entry FP16 SMEM LUT via m16n8k16 FP32-acc.
//   - Prefill (32 or 64 routes/pass, 8 warps): per-128-block INT8 quantized activations x 128-entry INT8 SMEM LUT via
//     m16n8k32.row.col.s32.s8.s8.s32 IMMA (half the staging SMEM and 2x tensor-core throughput on SM80+).

#include "contrib_ops/cuda/moe/moe_packed_trellis.h"
#include "contrib_ops/cuda/moe/moe_packed_trellis_sm90_prefill.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cmath>
#include <type_traits>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "contrib_ops/cuda/quantization/trellis/cptc_codebook.cuh"
#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"
#include "core/providers/cuda/shared_inc/cuda_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

constexpr int kCptcDecodeWarps = 16;  // 8 output tiles x 2 k-splits
constexpr int kCptcDecodeThreads = kCptcDecodeWarps * 32;
constexpr int kCptcDecodeRoutes = 8;

constexpr int kCptcPrefillWarps = 8;
constexpr int kCptcPrefillThreads = kCptcPrefillWarps * 32;
constexpr int kCptcPrefillRoutes = 32;
constexpr int kCptcPrefillGroups = kCptcPrefillRoutes / 8;
constexpr int kCptcPrefillRedStride = 132;
constexpr float kInvSqrt128 = trellis::kInvSqrt128;

template <typename T>
__device__ __forceinline__ T CptcFromF32(float v);
template <>
__device__ __forceinline__ half CptcFromF32<half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 CptcFromF32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T>
__device__ __forceinline__ float CptcToF32(T v) { return trellis::ToFloat32<T>(v); }

template <typename CudaT>
__device__ __forceinline__ float CptcRoundTrip(float v) { return CptcToF32<CudaT>(CptcFromF32<CudaT>(v)); }

template <const uint8_t* MoEPackedSlotWeights::* Weight>
__device__ __forceinline__ const uint8_t* CptcSlab(const MoEPackedParams& p, const uint8_t* bank,
                                                   const uint8_t* const* ptrs, int expert, int64_t expert_bytes) {
  if (ptrs != nullptr) return ptrs[expert];
  if (p.borrowed_weights != nullptr && expert >= p.native_slots) {
    return p.borrowed_weights[expert - p.native_slots].*Weight;
  }
  return bank + static_cast<int64_t>(expert) * expert_bytes;
}

template <int B>
__host__ __device__ __forceinline__ int64_t CptcTileBytes(int k, int n) {
  if constexpr (B == 0) {
    return 0;
  } else {
    return static_cast<int64_t>(k / 16) * (n / 16) * trellis::RateTraits<B>::kTileWords * 4;
  }
}

__host__ __device__ __forceinline__ int CptcTileWordsForBits(int bits) {
  return (bits >= 9) ? (8 * (bits - 7) + 4) : (8 * bits);
}

__host__ __device__ __forceinline__ int64_t CptcTileBytesForBits(int bits, int k, int n) {
  return static_cast<int64_t>(k / 16) * (n / 16) * CptcTileWordsForBits(bits) * 4;
}

template <typename CudaT>
__device__ __forceinline__ CudaT CptcEvalGatedFromRoundedG(float g_val, float u_scaled, const MoEPackedParams& p) {
  const float u_val = CptcRoundTrip<CudaT>(u_scaled);
  if (p.situ_activation) {
    const float sig = 1.0f / (1.0f + expf(-g_val));
    const float g_act = (p.situ_beta * tanhf(g_val / p.situ_beta)) * sig;
    const float u_act = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tanhf(u_val / p.situ_linear_beta)) : u_val;
    return CptcFromF32<CudaT>(g_act * u_act);
  }
  return CptcFromF32<CudaT>(u_val * (g_val / (1.0f + expf(-g_val))));
}

// relu2 experts have a single FC1 projection: the projection rounded to the activation type, optionally
// soft-clamped as c * tanh(x / c), then relu(.)^2 (matches EvalMoEPackedFc1Activation).
template <typename CudaT>
__device__ __forceinline__ CudaT CptcRelu2FromScaled(float g_scaled, const MoEPackedParams& p) {
  float g = CptcRoundTrip<CudaT>(g_scaled);
  if (p.relu2_softcap > 0.0f) g = p.relu2_softcap * tanhf(g / p.relu2_softcap);
  g = fmaxf(g, 0.0f);
  return CptcFromF32<CudaT>(g * g);
}

template <typename CudaT>
__device__ __forceinline__ CudaT CptcFc1Activation(float g_raw, float u_raw, int expert, const MoEPackedParams& p) {
  if (p.gate_up_scales != nullptr) {
    const float sc = __ldg(p.gate_up_scales + expert);
    g_raw *= sc;
    u_raw *= sc;
  }
  if (p.relu_squared) return CptcRelu2FromScaled<CudaT>(g_raw, p);
  return CptcEvalGatedFromRoundedG<CudaT>(CptcRoundTrip<CudaT>(g_raw), u_raw, p);
}

// ---- Decode path (per-128-block INT8 activations x 128-entry INT8 CPTC SMEM LUT via m16n8k32 IMMA) ----
// Using INT8 m16n8k32 cuts decode staging SMEM in half (19 KB vs 38 KB for K=2304), doubles IMMA throughput,
// and uses lightweight 2-tile pair prefetch (4-8 regs vs 32-64 regs) to hit 2 CTAs/SM with zero stack spills
// across all bitrates including 2.5 and 3.5 bpw.

template <typename T>
__device__ __forceinline__ void CptcDecodeStageInt8(const T* __restrict__ src, const int* s_row, int cnt, int k,
                                                    const uint8_t* __restrict__ suh, int8_t* s_b, float* s_inv) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nblk = k >> 7;
  const int active_tasks = cnt * nblk;
  for (int task = warp; task < active_tasks; task += kCptcDecodeWarps) {
    const int m = task / nblk;
    const int b = task - m * nblk;
    const T* x = src + static_cast<int64_t>(s_row[m]) * k + b * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = lane + 32 * j;
      v[j] = CptcToF32<T>(x[i]) *
             gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(suh + 2 * (b * 128 + i)));
    }
    trellis::Hadamard128Warp(v, lane);
    float mx = 0.f;
    bool nonfinite = false;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] *= kInvSqrt128;
      if (!isfinite(v[j])) nonfinite = true;
      mx = fmaxf(mx, fabsf(v[j]));
    }
    const bool any_nonfinite = __any_sync(0xFFFFFFFFu, nonfinite);
    mx = trellis::WarpMax(mx);
    const bool valid = (!any_nonfinite && mx > 0.f && isfinite(mx));
    const float inv = any_nonfinite ? __int_as_float(0x7fc00000) : (valid ? (mx * (1.f / 127.f)) : 0.f);
    const float qscale = valid ? (127.f / mx) : 0.f;
    // For tiny BF16 rows 127 / mx overflows to inf; divide first so the normalized value stays finite.
    const bool qscale_overflows = valid && !isfinite(qscale);
    if (lane == 0) s_inv[m * nblk + b] = inv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = lane + 32 * j;
      const int kt = col >> 4;
      const int p = kt >> 1;
      const int half_idx = kt & 1;
      const int bf = trellis::BFragmentHalfIndex(col & 15);
      const int q_bf = bf >> 2;
      const int b_in = bf & 3;
      const int qi =
          valid ? __float2int_rn(qscale_overflows ? __fdiv_rn(v[j], mx) * 127.f : v[j] * qscale) : 0;
      s_b[((b * 4 + p) * 32 + m * 4 + q_bf) * 8 + half_idx * 4 + b_in] =
          static_cast<int8_t>(min(127, max(-127, qi)));
    }
  }
  for (int task = active_tasks + warp; task < kCptcDecodeRoutes * nblk; task += kCptcDecodeWarps) {
    const int m = task / nblk;
    const int b = task - m * nblk;
    if (lane == 0) s_inv[m * nblk + b] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = lane + 32 * j;
      const int kt = col >> 4;
      const int p = kt >> 1;
      const int half_idx = kt & 1;
      const int bf = trellis::BFragmentHalfIndex(col & 15);
      const int q_bf = bf >> 2;
      const int b_in = bf & 3;
      s_b[((b * 4 + p) * 32 + m * 4 + q_bf) * 8 + half_idx * 4 + b_in] = 0;
    }
  }
}

template <int B>
__device__ __forceinline__ void CptcDecodeAccumulateInt8(const uint8_t* __restrict__ codes, int k, int n, int ntg,
                                                         const uint32_t* cptc_lut, const int8_t* s_b,
                                                         const float* s_inv, float (&acc)[4]) {
  constexpr int kTileBytes = trellis::RateTraits<B>::kTileWords * 4;
  constexpr int kLoadWords = trellis::RateTraits<B>::kLoadWords;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane & 3;
  const int ks = warp >> 3;
  const int nblk = k >> 7;
  const int b_begin = (ks * nblk) >> 1;
  const int b_end = ((ks + 1) * nblk) >> 1;
  const int n_tiles = n >> 4;
  const trellis::LaneBitMeta<B> meta(lane);
  const uint2* xb = reinterpret_cast<const uint2*>(s_b);
#pragma unroll
  for (int e = 0; e < 4; ++e) acc[e] = 0.f;

  auto load_pair = [&](int b, int p, uint32_t (&w0)[kLoadWords], uint32_t (&w1)[kLoadWords]) {
    const uint8_t* t0 = codes + (static_cast<int64_t>(b * 8 + 2 * p) * n_tiles + ntg) * kTileBytes;
    const uint8_t* t1 = codes + (static_cast<int64_t>(b * 8 + 2 * p + 1) * n_tiles + ntg) * kTileBytes;
    trellis::LoadLaneWordsUnaligned<B>(t0, meta, w0);
    trellis::LoadLaneWordsUnaligned<B>(t1, meta, w1);
  };

  for (int b = b_begin; b < b_end; ++b) {
    int32_t g[4] = {0, 0, 0, 0};
    uint32_t w0[kLoadWords], w1[kLoadWords];
    load_pair(b, 0, w0, w1);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint32_t nw0[kLoadWords], nw1[kLoadWords];
      if (p + 1 < 4) load_pair(b, p + 1, nw0, nw1);
      uint32_t af[4];
      trellis::DecodeCptcInt8HalfFromWords<B>(w0, meta, cptc_lut, af[0], af[1]);
      trellis::DecodeCptcInt8HalfFromWords<B>(w1, meta, cptc_lut, af[2], af[3]);
      const uint2 bb = xb[(b * 4 + p) * 32 + lane];
      trellis::MmaM16N8K32S8(g, af, bb.x, bb.y);
      if (p + 1 < 4) {
#pragma unroll
        for (int x = 0; x < kLoadWords; ++x) {
          w0[x] = nw0[x];
          w1[x] = nw1[x];
        }
      }
    }
    const float s0 = s_inv[(2 * q) * nblk + b];
    const float s1 = s_inv[(2 * q + 1) * nblk + b];
    acc[0] = fmaf(static_cast<float>(g[0]), s0, acc[0]);
    acc[1] = fmaf(static_cast<float>(g[1]), s1, acc[1]);
    acc[2] = fmaf(static_cast<float>(g[2]), s0, acc[2]);
    acc[3] = fmaf(static_cast<float>(g[3]), s1, acc[3]);
  }
}

struct CptcVarLanePlan {
  uint32_t tile_bytes{0};
  uint32_t offs{0};    // byte offsets: off0 | (off1<<8) | (off2<<16) | (off3<<24)
  uint32_t shifts{0};  // sh7:6 | sh3:6 | d1:4 | d2:4 | d3:5 | is_4word:1 | is_b6:1

  __device__ __forceinline__ CptcVarLanePlan(int bits, int lane) {
    const int t_off = lane << 3;
    uint32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    uint32_t sh7 = 0, sh3 = 0, d1 = 0, d2 = 0, d3 = 0, is4 = 0, is6 = 0;
    switch (bits) {
      case 1:
        tile_bytes = 32u;
        i1 = static_cast<uint32_t>(lane >> 2);
        i0 = (i1 + 7u) & 7u;
        sh7 = static_cast<uint32_t>((~t_off) & 24);
        sh3 = sh7 + 4u;
        d1 = 1u;
        d2 = 2u;
        d3 = 3u;
        break;
      case 2:
        tile_bytes = 64u;
        i1 = static_cast<uint32_t>(lane >> 1);
        i0 = (i1 + 15u) & 15u;
        sh7 = static_cast<uint32_t>(((~t_off) & 8) << 1);
        sh3 = sh7 + 8u;
        d1 = 2u;
        d2 = 4u;
        d3 = 6u;
        break;
      case 3: {
        tile_bytes = 96u;
        const int b1 = (t_off + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        i0 = static_cast<uint32_t>(trellis::WrapWordIndex<24>(b0 >> 5));
        i1 = static_cast<uint32_t>(trellis::WrapWordIndex<24>((b2 - 1) >> 5));
        sh7 = static_cast<uint32_t>((-b2) & 31);
        sh3 = sh7 + 12u;
        d1 = 3u;
        d2 = 6u;
        d3 = 9u;
        break;
      }
      case 4:
        tile_bytes = 128u;
        i1 = static_cast<uint32_t>(lane);
        i0 = (i1 + 31u) & 31u;
        sh7 = 0u;
        sh3 = 16u;
        d1 = 4u;
        d2 = 8u;
        d3 = 12u;
        break;
      case 9: {
        tile_bytes = 80u;
        const int e7 = ((lane << 2) + 4) * 5 + 640;
        const int e3 = e7 - 10;
        i0 = static_cast<uint32_t>(trellis::WrapWordIndex<20>((e7 - 24) >> 5));
        i1 = static_cast<uint32_t>(trellis::WrapWordIndex<20>((e7 - 1) >> 5));
        i2 = static_cast<uint32_t>(trellis::WrapWordIndex<20>((e3 - 24) >> 5));
        i3 = static_cast<uint32_t>(trellis::WrapWordIndex<20>((e3 - 1) >> 5));
        sh7 = static_cast<uint32_t>((-e7) & 31);
        sh3 = static_cast<uint32_t>((-e3) & 31);
        d1 = 3u;
        d2 = 5u;
        d3 = 8u;
        is4 = 1u;
        break;
      }
      case 10: {
        tile_bytes = 112u;
        const int e7 = ((lane << 2) + 4) * 7 + 896;
        const int e3 = e7 - 14;
        i0 = static_cast<uint32_t>(trellis::WrapWordIndex<28>((e7 - 27) >> 5));
        i1 = static_cast<uint32_t>(trellis::WrapWordIndex<28>((e7 - 1) >> 5));
        i2 = static_cast<uint32_t>(trellis::WrapWordIndex<28>((e3 - 27) >> 5));
        i3 = static_cast<uint32_t>(trellis::WrapWordIndex<28>((e3 - 1) >> 5));
        sh7 = static_cast<uint32_t>((-e7) & 31);
        sh3 = static_cast<uint32_t>((-e3) & 31);
        d1 = 4u;
        d2 = 7u;
        d3 = 11u;
        is4 = 1u;
        break;
      }
      case 5: {
        tile_bytes = 160u;
        const int b0b = (t_off + 261) * 5 - 16;
        const int b2b = b0b + 31;
        const int b0a = (t_off + 257) * 5 - 16;
        const int b2a = b0a + 31;
        i0 = static_cast<uint32_t>(trellis::WrapWordIndex<40>(b0b >> 5));
        i1 = static_cast<uint32_t>(trellis::WrapWordIndex<40>((b2b - 1) >> 5));
        i2 = static_cast<uint32_t>(trellis::WrapWordIndex<40>(b0a >> 5));
        i3 = static_cast<uint32_t>(trellis::WrapWordIndex<40>((b2a - 1) >> 5));
        sh7 = static_cast<uint32_t>((-b2b) & 31);
        sh3 = static_cast<uint32_t>((-b2a) & 31);
        d1 = 5u;
        d2 = 10u;
        d3 = 15u;
        is4 = 1u;
        break;
      }
      case 6: {
        tile_bytes = 192u;
        const int b0b = (t_off + 261) * 6 - 16;
        const int b2b = b0b + 34;
        const int b0a = (t_off + 257) * 6 - 16;
        const int b2a = b0a + 34;
        i0 = static_cast<uint32_t>(trellis::WrapWordIndex<48>(b0b >> 5));
        i1 = static_cast<uint32_t>(trellis::WrapWordIndex<48>((b2b - 1) >> 5));
        i2 = static_cast<uint32_t>(trellis::WrapWordIndex<48>(b0a >> 5));
        i3 = static_cast<uint32_t>(trellis::WrapWordIndex<48>((b2a - 1) >> 5));
        sh7 = static_cast<uint32_t>((-b2b) & 31);
        sh3 = static_cast<uint32_t>((-b2a) & 31);
        d1 = 6u;
        d2 = 12u;
        d3 = 18u;
        is4 = 1u;
        is6 = 1u;
        break;
      }
      default:
        break;
    }
    offs = (i0 << 2) | ((i1 << 2) << 8) | ((i2 << 2) << 16) | ((i3 << 2) << 24);
    shifts = sh7 | (sh3 << 6) | (d1 << 12) | (d2 << 16) | (d3 << 20) | (is4 << 25) | (is6 << 26);
  }

  __device__ __forceinline__ uint32_t Off0() const { return offs & 0xFFu; }
  __device__ __forceinline__ uint32_t Off1() const { return (offs >> 8) & 0xFFu; }
  __device__ __forceinline__ uint32_t Off2() const { return (offs >> 16) & 0xFFu; }
  __device__ __forceinline__ uint32_t Off3() const { return (offs >> 24) & 0xFFu; }
  __device__ __forceinline__ uint32_t Sh7() const { return shifts & 63u; }
  __device__ __forceinline__ uint32_t Sh3() const { return (shifts >> 6) & 63u; }
  __device__ __forceinline__ uint32_t D1() const { return (shifts >> 12) & 15u; }
  __device__ __forceinline__ uint32_t D2() const { return (shifts >> 16) & 15u; }
  __device__ __forceinline__ uint32_t D3() const { return (shifts >> 20) & 31u; }
  __device__ __forceinline__ bool Is4Word() const { return ((shifts >> 25) & 1u) != 0u; }
  __device__ __forceinline__ bool IsB6() const { return ((shifts >> 26) & 1u) != 0u; }
};

__device__ __forceinline__ void CptcVarDecodeHalf2Word(
    uint32_t w0, uint32_t w1, const CptcVarLanePlan& plan, const uint32_t* cptc_lut,
    uint32_t& a_lo, uint32_t& a_hi) {
  const uint32_t t7 = __funnelshift_r(w1, w0, plan.Sh7());
  const uint32_t t3 = trellis::ExtractRight64(w1, w0, static_cast<int>(plan.Sh3()));
  const uint32_t d1 = plan.D1();
  const uint32_t d2 = plan.D2();
  const uint32_t d3 = plan.D3();
  const uint32_t s7 = t7 & 0xFFFFu;
  const uint32_t s6 = (t7 >> d1) & 0xFFFFu;
  const uint32_t s5 = (t7 >> d2) & 0xFFFFu;
  const uint32_t s4 = (t7 >> d3) & 0xFFFFu;
  const uint32_t s3 = t3 & 0xFFFFu;
  const uint32_t s2 = (t3 >> d1) & 0xFFFFu;
  const uint32_t s1 = (t3 >> d2) & 0xFFFFu;
  const uint32_t s0 = (t3 >> d3) & 0xFFFFu;
  a_lo = trellis::PackCptcInt8Quad(s0, s1, s2, s3, cptc_lut);
  a_hi = trellis::PackCptcInt8Quad(s4, s5, s6, s7, cptc_lut);
}

__device__ __forceinline__ void CptcVarDecodeHalf4Word(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const CptcVarLanePlan& plan, const uint32_t* cptc_lut,
    uint32_t& a_lo, uint32_t& a_hi) {
  const uint32_t sh7 = plan.Sh7();
  const uint32_t sh3 = plan.Sh3();
  const uint32_t t7 = __funnelshift_r(w1, w0, sh7);
  const uint32_t t3 = __funnelshift_r(w3, w2, sh3);
  const uint32_t d1 = plan.D1();
  const uint32_t d2 = plan.D2();
  const uint32_t d3 = plan.D3();
  const uint32_t s7 = t7 & 0xFFFFu;
  const uint32_t s6 = (t7 >> d1) & 0xFFFFu;
  const uint32_t s5 = (t7 >> d2) & 0xFFFFu;
  const uint32_t s4 =
      plan.IsB6() ? (trellis::ExtractRight64(w1, w0, static_cast<int>(sh7 + 18u)) & 0xFFFFu) : ((t7 >> d3) & 0xFFFFu);
  const uint32_t s3 = t3 & 0xFFFFu;
  const uint32_t s2 = (t3 >> d1) & 0xFFFFu;
  const uint32_t s1 = (t3 >> d2) & 0xFFFFu;
  const uint32_t s0 =
      plan.IsB6() ? (trellis::ExtractRight64(w3, w2, static_cast<int>(sh3 + 18u)) & 0xFFFFu) : ((t3 >> d3) & 0xFFFFu);
  a_lo = trellis::PackCptcInt8Quad(s0, s1, s2, s3, cptc_lut);
  a_hi = trellis::PackCptcInt8Quad(s4, s5, s6, s7, cptc_lut);
}

// Slab offsets are 16-byte aligned within the container, but the container itself may start at any byte address
// (e.g. an unaligned external-data initializer), so use the alignment-aware load.
__device__ __forceinline__ uint32_t CptcVarLoadU32(const uint8_t* p) {
  return gguf_cuda::ReadU32Dev(p);
}

__device__ __forceinline__ void CptcVarLoadAndDecodePair(
    const uint8_t* __restrict__ codes, int64_t row_pair, int n_tiles, int ntg,
    const CptcVarLanePlan& plan, const uint32_t* cptc_lut, uint32_t (&af)[4]) {
  const int64_t tb = static_cast<int64_t>(plan.tile_bytes);
  const uint8_t* t0 = codes + (row_pair * n_tiles + ntg) * tb;
  const uint8_t* t1 = t0 + static_cast<int64_t>(n_tiles) * tb;
  const uint32_t o0 = plan.Off0();
  const uint32_t o1 = plan.Off1();
  if (!plan.Is4Word()) {
    const uint32_t a0 = CptcVarLoadU32(t0 + o0);
    const uint32_t a1 = CptcVarLoadU32(t0 + o1);
    const uint32_t b0 = CptcVarLoadU32(t1 + o0);
    const uint32_t b1 = CptcVarLoadU32(t1 + o1);
    CptcVarDecodeHalf2Word(a0, a1, plan, cptc_lut, af[0], af[1]);
    CptcVarDecodeHalf2Word(b0, b1, plan, cptc_lut, af[2], af[3]);
  } else {
    const uint32_t o2 = plan.Off2();
    const uint32_t o3 = plan.Off3();
    const uint32_t a0 = CptcVarLoadU32(t0 + o0);
    const uint32_t a1 = CptcVarLoadU32(t0 + o1);
    const uint32_t a2 = CptcVarLoadU32(t0 + o2);
    const uint32_t a3 = CptcVarLoadU32(t0 + o3);
    CptcVarDecodeHalf4Word(a0, a1, a2, a3, plan, cptc_lut, af[0], af[1]);
    const uint32_t b0 = CptcVarLoadU32(t1 + o0);
    const uint32_t b1 = CptcVarLoadU32(t1 + o1);
    const uint32_t b2 = CptcVarLoadU32(t1 + o2);
    const uint32_t b3 = CptcVarLoadU32(t1 + o3);
    CptcVarDecodeHalf4Word(b0, b1, b2, b3, plan, cptc_lut, af[2], af[3]);
  }
}

// Unified runtime-parameterized CPTC decode loop for B==0: handles all 8 rates in ~1/6th the SASS size
// with zero local-stack spills and full software-pipelined global memory prefetch.
__device__ __forceinline__ void CptcDecodeAccumulateInt8Var(
    int bits, const uint8_t* __restrict__ codes, int k, int n, int ntg,
    const uint32_t* cptc_lut, const int8_t* s_b, const float* s_inv, float (&acc)[4]) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane & 3;
  const int ks = warp >> 3;
  const int nblk = k >> 7;
  const int b_begin = (ks * nblk) >> 1;
  const int b_end = ((ks + 1) * nblk) >> 1;
  const int n_tiles = n >> 4;
  const CptcVarLanePlan plan(bits, lane);
  const uint2* xb = reinterpret_cast<const uint2*>(s_b);
#pragma unroll
  for (int e = 0; e < 4; ++e) acc[e] = 0.f;
  if (plan.tile_bytes == 0u) return;

  const int64_t tb = static_cast<int64_t>(plan.tile_bytes);
  const int64_t row_stride = static_cast<int64_t>(n_tiles) * tb;
  const uint8_t* base_col = codes + static_cast<int64_t>(ntg) * tb;
  const uint32_t o0 = plan.Off0();
  const uint32_t o1 = plan.Off1();

  if (!plan.Is4Word()) {
    for (int b = b_begin; b < b_end; ++b) {
      int32_t g[4] = {0, 0, 0, 0};
      const uint8_t* p_ptr = base_col + static_cast<int64_t>(b * 8) * row_stride;
      uint32_t w00 = CptcVarLoadU32(p_ptr + o0);
      uint32_t w01 = CptcVarLoadU32(p_ptr + o1);
      uint32_t w10 = CptcVarLoadU32(p_ptr + row_stride + o0);
      uint32_t w11 = CptcVarLoadU32(p_ptr + row_stride + o1);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t n00 = 0, n01 = 0, n10 = 0, n11 = 0;
        if (p + 1 < 4) {
          const uint8_t* np = p_ptr + 2 * row_stride;
          n00 = CptcVarLoadU32(np + o0);
          n01 = CptcVarLoadU32(np + o1);
          n10 = CptcVarLoadU32(np + row_stride + o0);
          n11 = CptcVarLoadU32(np + row_stride + o1);
          p_ptr = np;
        }
        uint32_t af[4];
        CptcVarDecodeHalf2Word(w00, w01, plan, cptc_lut, af[0], af[1]);
        CptcVarDecodeHalf2Word(w10, w11, plan, cptc_lut, af[2], af[3]);
        const uint2 bb = xb[(b * 4 + p) * 32 + lane];
        trellis::MmaM16N8K32S8(g, af, bb.x, bb.y);
        if (p + 1 < 4) {
          w00 = n00;
          w01 = n01;
          w10 = n10;
          w11 = n11;
        }
      }
      const float s0 = s_inv[(2 * q) * nblk + b];
      const float s1 = s_inv[(2 * q + 1) * nblk + b];
      acc[0] = fmaf(static_cast<float>(g[0]), s0, acc[0]);
      acc[1] = fmaf(static_cast<float>(g[1]), s1, acc[1]);
      acc[2] = fmaf(static_cast<float>(g[2]), s0, acc[2]);
      acc[3] = fmaf(static_cast<float>(g[3]), s1, acc[3]);
    }
  } else {
    auto load_decode_4w = [&](const uint8_t* t_ptr, uint32_t (&dst)[4]) {
      const uint32_t a0 = CptcVarLoadU32(t_ptr + o0);
      const uint32_t a1 = CptcVarLoadU32(t_ptr + o1);
      const uint32_t a2 = CptcVarLoadU32(t_ptr + plan.Off2());
      const uint32_t a3 = CptcVarLoadU32(t_ptr + plan.Off3());
      CptcVarDecodeHalf4Word(a0, a1, a2, a3, plan, cptc_lut, dst[0], dst[1]);
      const uint8_t* t1 = t_ptr + row_stride;
      const uint32_t b0 = CptcVarLoadU32(t1 + o0);
      const uint32_t b1 = CptcVarLoadU32(t1 + o1);
      const uint32_t b2 = CptcVarLoadU32(t1 + plan.Off2());
      const uint32_t b3 = CptcVarLoadU32(t1 + plan.Off3());
      CptcVarDecodeHalf4Word(b0, b1, b2, b3, plan, cptc_lut, dst[2], dst[3]);
    };
    for (int b = b_begin; b < b_end; ++b) {
      int32_t g[4] = {0, 0, 0, 0};
      const uint8_t* p_ptr = base_col + static_cast<int64_t>(b * 8) * row_stride;
      uint32_t af[4];
      load_decode_4w(p_ptr, af);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t an[4];
        if (p + 1 < 4) {
          p_ptr += 2 * row_stride;
          load_decode_4w(p_ptr, an);
        }
        const uint2 bb = xb[(b * 4 + p) * 32 + lane];
        trellis::MmaM16N8K32S8(g, af, bb.x, bb.y);
        if (p + 1 < 4) {
          af[0] = an[0];
          af[1] = an[1];
          af[2] = an[2];
          af[3] = an[3];
        }
      }
      const float s0 = s_inv[(2 * q) * nblk + b];
      const float s1 = s_inv[(2 * q + 1) * nblk + b];
      acc[0] = fmaf(static_cast<float>(g[0]), s0, acc[0]);
      acc[1] = fmaf(static_cast<float>(g[1]), s1, acc[1]);
      acc[2] = fmaf(static_cast<float>(g[2]), s0, acc[2]);
      acc[3] = fmaf(static_cast<float>(g[3]), s1, acc[3]);
    }
  }
}

template <int B>
__device__ __forceinline__ void CptcDecodeAccumulateInt8MaybeVar(
    int bits, const uint8_t* __restrict__ codes, int k, int n, int ntg,
    const uint32_t* cptc_lut, const int8_t* s_b, const float* s_inv, float (&acc)[4]) {
  if constexpr (B != 0) {
    CptcDecodeAccumulateInt8<B>(codes, k, n, ntg, cptc_lut, s_b, s_inv, acc);
  } else {
    CptcDecodeAccumulateInt8Var(bits, codes, k, n, ntg, cptc_lut, s_b, s_inv, acc);
  }
}

__device__ __forceinline__ void CptcDecodeStorePartial(float* red, const float (&acc)[4]) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = (warp & 7) * 16 + (lane >> 2);
  const int t0 = (warp >> 3) * kCptcDecodeRoutes + 2 * (lane & 3);
  red[t0 * 128 + o] = acc[0];
  red[(t0 + 1) * 128 + o] = acc[1];
  red[t0 * 128 + o + 8] = acc[2];
  red[(t0 + 1) * 128 + o + 8] = acc[3];
}

__device__ __forceinline__ void CptcDecodeFinish(const float* red, int m, const uint8_t* __restrict__ svh,
                                                 float (&v)[4]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int o = lane + 32 * j;
    v[j] = red[m * 128 + o] + red[(kCptcDecodeRoutes + m) * 128 + o];
  }
  trellis::Hadamard128Warp(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] *= trellis::kCptcInvScale * kInvSqrt128 *
            gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(svh + 2 * (lane + 32 * j)));
}

__host__ __device__ __forceinline__ size_t CptcDecodeStageBytes(int k) {
  const size_t stage_bytes =
      static_cast<size_t>(k) * kCptcDecodeRoutes * sizeof(int8_t) +
      static_cast<size_t>(kCptcDecodeRoutes) * (k / 128) * sizeof(float);
  const size_t red_bytes = 2 * kCptcDecodeRoutes * 128 * sizeof(float);
  return stage_bytes > red_bytes ? stage_bytes : red_bytes;
}

template <typename CudaT, int B>
__global__ __launch_bounds__(kCptcDecodeThreads, 2) void MoEPackedCptcFc1Kernel(
    const CudaT* __restrict__ input,
    const uint8_t* __restrict__ gate_bank,
    const uint8_t* __restrict__ up_bank,
    const uint8_t* const* __restrict__ gate_ptrs,
    const uint8_t* const* __restrict__ up_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc1_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_num_tiles) return;
  extern __shared__ __align__(16) unsigned char cptc_smem[];
  __shared__ uint32_t cptc_lut[128];
  __shared__ int s_route[kCptcDecodeRoutes];
  __shared__ int s_row[kCptcDecodeRoutes];
  trellis::InitCptcInt8Lut(cptc_lut);

  const int k = p.hidden_size;
  const int n = p.inter_size;
  int8_t* s_b = reinterpret_cast<int8_t*>(cptc_smem);
  float* s_inv = reinterpret_cast<float*>(cptc_smem + static_cast<size_t>(k) * kCptcDecodeRoutes * sizeof(int8_t));
  float* s_red = reinterpret_cast<float*>(cptc_smem);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const int64_t gate_stride =
      p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : static_cast<int64_t>(n) * p.gate_row_bytes;
  const int64_t up_stride =
      p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : static_cast<int64_t>(n) * p.up_row_bytes;
  const uint8_t* g_slab = CptcSlab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, gate_stride);
  const uint8_t* u_slab = CptcSlab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, up_stride);
  const int bits = (B == 0) ? static_cast<int>(__ldg(p.var_gate_bits + expert)) : B;
  const int64_t tile_bytes = (B == 0) ? CptcTileBytesForBits(bits, k, n) : CptcTileBytes<B>(k, n);
  const uint8_t* g_suh = g_slab + tile_bytes;
  const uint8_t* u_suh = u_slab + tile_bytes;
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const uint8_t* g_svh = g_suh + 2 * (k + o0);
  const uint8_t* u_svh = u_suh + 2 * (k + o0);
  const float gu_sc = p.gate_up_scales != nullptr ? __ldg(p.gate_up_scales + expert) : 1.0f;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = static_cast<int>(blockIdx.x) * 8 + (warp & 7);

  for (int c0 = 0; c0 < tile.count; c0 += kCptcDecodeRoutes) {
    const int cnt = min(kCptcDecodeRoutes, tile.count - c0);
    if (threadIdx.x < kCptcDecodeRoutes) {
      const int r = static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
      s_route[threadIdx.x] = r;
      s_row[threadIdx.x] = r / p.k;
    }
    __syncthreads();
    if constexpr (B == 0) {
      // Share one copy of Stage/Accumulate/Store/Finish across gate & up to keep SASS compact inside L1 icache.
      const int num_proj = p.relu_squared ? 1 : 2;
#pragma unroll 1
      for (int gu = 0; gu < num_proj; ++gu) {
        const uint8_t* slab = gu == 0 ? g_slab : u_slab;
        const uint8_t* suh = gu == 0 ? g_suh : u_suh;
        const uint8_t* svh = gu == 0 ? g_svh : u_svh;
        float acc[4];
        CptcDecodeStageInt8<CudaT>(input, s_row, cnt, k, suh, s_b, s_inv);
        __syncthreads();
        CptcDecodeAccumulateInt8Var(bits, slab, k, n, ntg, cptc_lut, s_b, s_inv, acc);
        __syncthreads();
        CptcDecodeStorePartial(s_red, acc);
        __syncthreads();
        if (warp < cnt) {
          float v[4];
          CptcDecodeFinish(s_red, warp, svh, v);
          CudaT* dst = fc1_out + static_cast<int64_t>(s_route[warp]) * n + o0;
          if (p.relu_squared) {
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = CptcRelu2FromScaled<CudaT>(v[j] * gu_sc, p);
          } else if (gu == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = CptcFromF32<CudaT>(v[j] * gu_sc);
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float g_val = CptcToF32<CudaT>(dst[lane + 32 * j]);
              dst[lane + 32 * j] = CptcEvalGatedFromRoundedG<CudaT>(g_val, v[j] * gu_sc, p);
            }
          }
        }
        __syncthreads();
      }
    } else {
      float acc[4];
      CptcDecodeStageInt8<CudaT>(input, s_row, cnt, k, g_suh, s_b, s_inv);
      __syncthreads();
      CptcDecodeAccumulateInt8MaybeVar<B>(bits, g_slab, k, n, ntg, cptc_lut, s_b, s_inv, acc);
      __syncthreads();
      CptcDecodeStorePartial(s_red, acc);
      __syncthreads();
      if (warp < cnt) {
        float gv[4];
        CptcDecodeFinish(s_red, warp, g_svh, gv);
        CudaT* dst = fc1_out + static_cast<int64_t>(s_route[warp]) * n + o0;
        if (p.relu_squared) {
#pragma unroll
          for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = CptcRelu2FromScaled<CudaT>(gv[j] * gu_sc, p);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = CptcFromF32<CudaT>(gv[j] * gu_sc);
        }
      }
      __syncthreads();
      if (p.relu_squared) continue;
      CptcDecodeStageInt8<CudaT>(input, s_row, cnt, k, u_suh, s_b, s_inv);
      __syncthreads();
      CptcDecodeAccumulateInt8MaybeVar<B>(bits, u_slab, k, n, ntg, cptc_lut, s_b, s_inv, acc);
      __syncthreads();
      CptcDecodeStorePartial(s_red, acc);
      __syncthreads();
      if (warp < cnt) {
        float uv[4];
        CptcDecodeFinish(s_red, warp, u_svh, uv);
        CudaT* dst = fc1_out + static_cast<int64_t>(s_route[warp]) * n + o0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float g_val = CptcToF32<CudaT>(dst[lane + 32 * j]);
          dst[lane + 32 * j] = CptcEvalGatedFromRoundedG<CudaT>(g_val, uv[j] * gu_sc, p);
        }
      }
      __syncthreads();
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

template <typename CudaT, int B>
__global__ __launch_bounds__(kCptcDecodeThreads, 2) void MoEPackedCptcFc2Kernel(
    const CudaT* __restrict__ fc1_out,
    const uint8_t* __restrict__ down_bank,
    const uint8_t* const* __restrict__ down_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc2_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_num_tiles) return;
  extern __shared__ __align__(16) unsigned char cptc_smem[];
  __shared__ uint32_t cptc_lut[128];
  __shared__ int s_route[kCptcDecodeRoutes];
  trellis::InitCptcInt8Lut(cptc_lut);

  const int k = p.inter_size;
  const int n = p.hidden_size;
  int8_t* s_b = reinterpret_cast<int8_t*>(cptc_smem);
  float* s_inv = reinterpret_cast<float*>(cptc_smem + static_cast<size_t>(k) * kCptcDecodeRoutes * sizeof(int8_t));
  float* s_red = reinterpret_cast<float*>(cptc_smem);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const uint8_t* d_slab = CptcSlab<&MoEPackedSlotWeights::down>(
      p, down_bank, down_ptrs, expert, static_cast<int64_t>(n) * p.down_row_bytes);
  const int bits = (B == 0) ? static_cast<int>(__ldg(p.var_down_bits + expert)) : B;
  const uint8_t* d_suh = d_slab + ((B == 0) ? CptcTileBytesForBits(bits, k, n) : CptcTileBytes<B>(k, n));
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const uint8_t* d_svh = d_suh + 2 * (k + o0);
  const float down_sc = p.down_scales != nullptr ? __ldg(p.down_scales + expert) : 1.0f;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = static_cast<int>(blockIdx.x) * 8 + (warp & 7);

  for (int c0 = 0; c0 < tile.count; c0 += kCptcDecodeRoutes) {
    const int cnt = min(kCptcDecodeRoutes, tile.count - c0);
    if (threadIdx.x < kCptcDecodeRoutes) {
      s_route[threadIdx.x] =
          static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
    }
    __syncthreads();
    float acc[4];
    CptcDecodeStageInt8<CudaT>(fc1_out, s_route, cnt, k, d_suh, s_b, s_inv);
    __syncthreads();
    CptcDecodeAccumulateInt8MaybeVar<B>(bits, d_slab, k, n, ntg, cptc_lut, s_b, s_inv, acc);
    __syncthreads();
    CptcDecodeStorePartial(s_red, acc);
    __syncthreads();
    if (warp < cnt) {
      float v[4];
      CptcDecodeFinish(s_red, warp, d_svh, v);
      CudaT* dst = fc2_out + static_cast<int64_t>(s_route[warp]) * n + o0;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = CptcFromF32<CudaT>(v[j] * down_sc);
    }
    __syncthreads();
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

// ---- SM90 Fast Decode Kernels (8 warps / 256 threads, 4 CTAs/SM, coalesced tile loads, uint8 LUT) ----

template <typename T>
__device__ __forceinline__ void CptcDecodeStageInt8Slice8W(const T* __restrict__ src, const int* s_row, int cnt,
                                                           int k, int b_begin, int nblk_slice,
                                                           const uint8_t* __restrict__ suh, int8_t* s_b,
                                                           float* s_inv) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int active_tasks = cnt * nblk_slice;
  for (int task = warp; task < active_tasks; task += 8) {
    const int m = task / nblk_slice;
    const int lb = task - m * nblk_slice;
    const int b = b_begin + lb;
    const T* x = src + static_cast<int64_t>(s_row[m]) * k + b * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = lane + 32 * j;
      v[j] = CptcToF32<T>(x[i]) * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(suh + 2 * (b * 128 + i)));
    }
    trellis::Hadamard128Warp(v, lane);
    float mx = 0.f;
    bool nonfinite = false;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] *= kInvSqrt128;
      if (!isfinite(v[j])) nonfinite = true;
      mx = fmaxf(mx, fabsf(v[j]));
    }
    const bool any_nonfinite = __any_sync(0xFFFFFFFFu, nonfinite);
    mx = trellis::WarpMax(mx);
    const bool valid = (!any_nonfinite && mx > 0.f && isfinite(mx));
    const float inv = any_nonfinite ? __int_as_float(0x7fc00000) : (valid ? (mx * (1.f / 127.f)) : 0.f);
    const float qscale = valid ? (127.f / mx) : 0.f;
    const bool qscale_overflows = valid && !isfinite(qscale);
    if (lane == 0) s_inv[m * nblk_slice + lb] = inv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = lane + 32 * j;
      const int kt = col >> 4;
      const int p = kt >> 1;
      const int half_idx = kt & 1;
      const int bf = trellis::BFragmentHalfIndex(col & 15);
      const int q_bf = bf >> 2;
      const int b_in = bf & 3;
      const int qi =
          valid ? __float2int_rn(qscale_overflows ? __fdiv_rn(v[j], mx) * 127.f : v[j] * qscale) : 0;
      s_b[((lb * 4 + p) * 32 + m * 4 + q_bf) * 8 + half_idx * 4 + b_in] =
          static_cast<int8_t>(min(127, max(-127, qi)));
    }
  }
}

template <int B>
__device__ __forceinline__ void CptcDecodeAccumSlice8W(const uint8_t* __restrict__ codes, int n, int ntg,
                                                       int b_begin, int nblk_slice, const uint8_t* cptc_lut,
                                                       const int8_t* s_b, const float* s_inv, float (&acc)[4]) {
  constexpr int kTileWords = trellis::RateTraits<B>::kTileWords;
  constexpr int kTileBytes = kTileWords * 4;
  constexpr int kLoadWords = trellis::RateTraits<B>::kLoadWords;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane & 3;
  const int n_tiles = n >> 4;
  const trellis::LaneBitMeta<B> meta(lane);
  const uint2* xb = reinterpret_cast<const uint2*>(s_b);
#pragma unroll
  for (int e = 0; e < 4; ++e) acc[e] = 0.f;

  const bool aligned4 = (reinterpret_cast<uintptr_t>(codes) & 3u) == 0u;
  if constexpr (kTileWords <= 32) {
    if (aligned4) {
      const uint32_t* codes_u32 = reinterpret_cast<const uint32_t*>(codes);
      uint32_t raw[8];
      auto prefetch_block = [&](int b) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const uint32_t* tw = codes_u32 + (static_cast<int64_t>(b * 8 + d) * n_tiles + ntg) * kTileWords;
          raw[d] = (lane < kTileWords) ? __ldg(tw + lane) : 0u;
        }
      };
      for (int lb = 0; lb < nblk_slice; ++lb) {
        prefetch_block(b_begin + lb);
        int32_t g[4] = {0, 0, 0, 0};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint32_t w0[kLoadWords], w1[kLoadWords];
          trellis::ExtractWordsFromSingleReg<B>(raw[2 * p], meta, w0);
          trellis::ExtractWordsFromSingleReg<B>(raw[2 * p + 1], meta, w1);
          uint32_t af[4];
          trellis::DecodeCptcInt8HalfFromWordsU8<B>(w0, meta, cptc_lut, af[0], af[1]);
          trellis::DecodeCptcInt8HalfFromWordsU8<B>(w1, meta, cptc_lut, af[2], af[3]);
          const uint2 bb = xb[(lb * 4 + p) * 32 + lane];
          trellis::MmaM16N8K32S8(g, af, bb.x, bb.y);
        }
        const float s0 = s_inv[(2 * q) * nblk_slice + lb];
        const float s1 = s_inv[(2 * q + 1) * nblk_slice + lb];
        acc[0] = fmaf(static_cast<float>(g[0]), s0, acc[0]);
        acc[1] = fmaf(static_cast<float>(g[1]), s1, acc[1]);
        acc[2] = fmaf(static_cast<float>(g[2]), s0, acc[2]);
        acc[3] = fmaf(static_cast<float>(g[3]), s1, acc[3]);
      }
      return;
    }
  }

  auto load_pair = [&](int b, int p, uint32_t (&w0)[kLoadWords], uint32_t (&w1)[kLoadWords]) {
    const uint8_t* t0 = codes + (static_cast<int64_t>(b * 8 + 2 * p) * n_tiles + ntg) * kTileBytes;
    const uint8_t* t1 = codes + (static_cast<int64_t>(b * 8 + 2 * p + 1) * n_tiles + ntg) * kTileBytes;
    if (aligned4) {
      trellis::LoadLaneWordsAligned<B>(reinterpret_cast<const uint32_t*>(t0), meta, w0);
      trellis::LoadLaneWordsAligned<B>(reinterpret_cast<const uint32_t*>(t1), meta, w1);
    } else {
      trellis::LoadLaneWordsUnaligned<B>(t0, meta, w0);
      trellis::LoadLaneWordsUnaligned<B>(t1, meta, w1);
    }
  };
  for (int lb = 0; lb < nblk_slice; ++lb) {
    const int b = b_begin + lb;
    int32_t g[4] = {0, 0, 0, 0};
    uint32_t w0[kLoadWords], w1[kLoadWords];
    load_pair(b, 0, w0, w1);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint32_t nw0[kLoadWords], nw1[kLoadWords];
      if (p + 1 < 4) load_pair(b, p + 1, nw0, nw1);
      uint32_t af[4];
      trellis::DecodeCptcInt8HalfFromWordsU8<B>(w0, meta, cptc_lut, af[0], af[1]);
      trellis::DecodeCptcInt8HalfFromWordsU8<B>(w1, meta, cptc_lut, af[2], af[3]);
      const uint2 bb = xb[(lb * 4 + p) * 32 + lane];
      trellis::MmaM16N8K32S8(g, af, bb.x, bb.y);
      if (p + 1 < 4) {
#pragma unroll
        for (int x = 0; x < kLoadWords; ++x) {
          w0[x] = nw0[x];
          w1[x] = nw1[x];
        }
      }
    }
    const float s0 = s_inv[(2 * q) * nblk_slice + lb];
    const float s1 = s_inv[(2 * q + 1) * nblk_slice + lb];
    acc[0] = fmaf(static_cast<float>(g[0]), s0, acc[0]);
    acc[1] = fmaf(static_cast<float>(g[1]), s1, acc[1]);
    acc[2] = fmaf(static_cast<float>(g[2]), s0, acc[2]);
    acc[3] = fmaf(static_cast<float>(g[3]), s1, acc[3]);
  }
}

// CptcDecodeAccumSlice8W for a compile-time rate, or for CPTC_INT8_VAR (B == 0) the expert's rate code: the branch is
// uniform across the CTA (one expert per tile), so every rate runs the fixed-rate decoder.
template <int B>
__device__ __forceinline__ void CptcDecodeAccumSlice8WAny(int bits, const uint8_t* __restrict__ codes, int n, int ntg,
                                                          int b_begin, int nblk_slice, const uint8_t* cptc_lut,
                                                          const int8_t* s_b, const float* s_inv, float (&acc)[4]) {
  if constexpr (B != 0) {
    CptcDecodeAccumSlice8W<B>(codes, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
  } else {
    switch (bits) {
      case 1:
        CptcDecodeAccumSlice8W<1>(codes, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
        break;
      case 2:
        CptcDecodeAccumSlice8W<2>(codes, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
        break;
      case 3:
        CptcDecodeAccumSlice8W<3>(codes, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
        break;
      case 4:
        CptcDecodeAccumSlice8W<4>(codes, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
        break;
      case 5:
        CptcDecodeAccumSlice8W<5>(codes, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
        break;
      case 6:
        CptcDecodeAccumSlice8W<6>(codes, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
        break;
      case 9:
        CptcDecodeAccumSlice8W<9>(codes, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
        break;
      case 10:
        CptcDecodeAccumSlice8W<10>(codes, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
        break;
      default:
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = 0.f;
        break;
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
template <typename CudaT, int B>
__global__ void MoEPackedCptcFc1ClusterKernel(const CudaT*, const uint8_t*, const uint8_t*, const uint8_t* const*,
                                              const uint8_t* const*, const int*, const MoEPackedTile*, const int*,
                                              MoEPackedParams, CudaT*) {}
template <typename CudaT, int B>
__global__ void MoEPackedCptcFc2ClusterKernel(const CudaT*, const uint8_t*, const uint8_t* const*, const int*,
                                              const MoEPackedTile*, const int*, MoEPackedParams, CudaT*) {}
#else
// Split-K decode over a thread-block cluster (SM90). The cluster size C is a launch attribute that divides K / 128:
// each of the C CTAs decodes K / C of one 128-column output tile with 8 warps, and the partial sums are reduced through
// distributed shared memory, route m by warp m / C of the CTA with rank m % C. FC1: K = hidden_size, N = inter_size.
template <typename CudaT, int B>
__global__ void __launch_bounds__(256, 4) MoEPackedCptcFc1ClusterKernel(
    const CudaT* __restrict__ input,
    const uint8_t* __restrict__ gate_bank,
    const uint8_t* __restrict__ up_bank,
    const uint8_t* const* __restrict__ gate_ptrs,
    const uint8_t* const* __restrict__ up_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc1_out) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_num_tiles) return;

  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const int csize = static_cast<int>(cluster.num_blocks());
  const int rank = static_cast<int>(cluster.block_rank());
  const int ch_blk = static_cast<int>(blockIdx.x) / csize;

  extern __shared__ __align__(16) unsigned char dyn_smem[];
  __shared__ uint8_t cptc_lut[128];
  __shared__ int s_route[kCptcDecodeRoutes];
  __shared__ int s_row[kCptcDecodeRoutes];
  __shared__ float s_part[2 * kCptcDecodeRoutes * 128];  // [proj=0..1][route=0..7][128]
  trellis::InitCptcInt8LutU8(cptc_lut);

  const int k = p.hidden_size;
  const int n = p.inter_size;
  const int nblk_slice = (k >> 7) / csize;
  const int b_begin = rank * nblk_slice;
  int8_t* s_b = reinterpret_cast<int8_t*>(dyn_smem);
  float* s_inv = reinterpret_cast<float*>(dyn_smem + static_cast<size_t>(nblk_slice) * 128 * kCptcDecodeRoutes);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const int64_t gate_stride =
      p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : static_cast<int64_t>(n) * p.gate_row_bytes;
  const int64_t up_stride =
      p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : static_cast<int64_t>(n) * p.up_row_bytes;
  const uint8_t* g_slab = CptcSlab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, gate_stride);
  const uint8_t* u_slab = CptcSlab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, up_stride);
  const int bits = (B == 0) ? static_cast<int>(__ldg(p.var_gate_bits + expert)) : B;
  const int64_t tile_bytes = (B == 0) ? CptcTileBytesForBits(bits, k, n) : CptcTileBytes<B>(k, n);
  const uint8_t* g_suh = g_slab + tile_bytes;
  const uint8_t* u_suh = u_slab + tile_bytes;
  const int o0 = ch_blk * 128;
  const uint8_t* g_svh = g_suh + 2 * (k + o0);
  const uint8_t* u_svh = u_suh + 2 * (k + o0);
  const float gu_sc = p.gate_up_scales != nullptr ? __ldg(p.gate_up_scales + expert) : 1.0f;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = ch_blk * 8 + warp;
  const int o_local = warp * 16 + (lane >> 2);
  const int t0 = 2 * (lane & 3);
  const int num_proj = p.relu_squared ? 1 : 2;

  for (int c0 = 0; c0 < tile.count; c0 += kCptcDecodeRoutes) {
    const int cnt = min(kCptcDecodeRoutes, tile.count - c0);
    if (threadIdx.x < kCptcDecodeRoutes) {
      const int r = static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
      s_route[threadIdx.x] = r;
      s_row[threadIdx.x] = r / p.k;
    }
    __syncthreads();

    // One copy of the (rate-switched) decoder serves gate and up.
#pragma unroll 1
    for (int gu = 0; gu < num_proj; ++gu) {
      float acc[4];
      CptcDecodeStageInt8Slice8W<CudaT>(input, s_row, cnt, k, b_begin, nblk_slice, gu == 0 ? g_suh : u_suh, s_b,
                                        s_inv);
      __syncthreads();
      CptcDecodeAccumSlice8WAny<B>(bits, gu == 0 ? g_slab : u_slab, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv,
                                   acc);
      float* part = s_part + gu * (kCptcDecodeRoutes * 128);
      part[t0 * 128 + o_local] = acc[0];
      part[(t0 + 1) * 128 + o_local] = acc[1];
      part[t0 * 128 + o_local + 8] = acc[2];
      part[(t0 + 1) * 128 + o_local + 8] = acc[3];
      __syncthreads();
    }

    cluster.sync();

    for (int m = rank + warp * csize; m < cnt; m += 8 * csize) {
      float gv[4] = {0.f, 0.f, 0.f, 0.f};
      float uv[4] = {0.f, 0.f, 0.f, 0.f};
      for (int rk = 0; rk < csize; ++rk) {
        const float* rem = cluster.map_shared_rank(s_part, rk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int o = lane + 32 * j;
          gv[j] += rem[m * 128 + o];
          if (!p.relu_squared) uv[j] += rem[kCptcDecodeRoutes * 128 + m * 128 + o];
        }
      }
      trellis::Hadamard128Warp(gv, lane);
      if (!p.relu_squared) trellis::Hadamard128Warp(uv, lane);
      CudaT* dst = fc1_out + static_cast<int64_t>(s_route[m]) * n + o0;
      const float sc = trellis::kCptcInvScale * kInvSqrt128 * gu_sc;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = lane + 32 * j;
        const float g_scaled = gv[j] * sc * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(g_svh + 2 * col));
        if (p.relu_squared) {
          dst[col] = CptcRelu2FromScaled<CudaT>(g_scaled, p);
        } else {
          const float g_val = CptcRoundTrip<CudaT>(g_scaled);
          const float u_scaled = uv[j] * sc * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(u_svh + 2 * col));
          dst[col] = CptcEvalGatedFromRoundedG<CudaT>(g_val, u_scaled, p);
        }
      }
    }
    cluster.sync();
  }
  asm volatile("griddepcontrol.launch_dependents;\n");
}

// FC2 counterpart of MoEPackedCptcFc1ClusterKernel: K = inter_size (the FC1 output of each route), N = hidden_size.
template <typename CudaT, int B>
__global__ void __launch_bounds__(256, 4) MoEPackedCptcFc2ClusterKernel(
    const CudaT* __restrict__ fc1_out,
    const uint8_t* __restrict__ down_bank,
    const uint8_t* const* __restrict__ down_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc2_out) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_num_tiles) return;

  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const int csize = static_cast<int>(cluster.num_blocks());
  const int rank = static_cast<int>(cluster.block_rank());
  const int ch_blk = static_cast<int>(blockIdx.x) / csize;

  extern __shared__ __align__(16) unsigned char dyn_smem[];
  __shared__ uint8_t cptc_lut[128];
  __shared__ int s_route[kCptcDecodeRoutes];
  __shared__ float s_part[kCptcDecodeRoutes * 128];
  trellis::InitCptcInt8LutU8(cptc_lut);

  const int k = p.inter_size;
  const int n = p.hidden_size;
  const int nblk_slice = (k >> 7) / csize;
  const int b_begin = rank * nblk_slice;
  int8_t* s_b = reinterpret_cast<int8_t*>(dyn_smem);
  float* s_inv = reinterpret_cast<float*>(dyn_smem + static_cast<size_t>(nblk_slice) * 128 * kCptcDecodeRoutes);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const uint8_t* d_slab = CptcSlab<&MoEPackedSlotWeights::down>(
      p, down_bank, down_ptrs, expert, static_cast<int64_t>(n) * p.down_row_bytes);
  const int bits = (B == 0) ? static_cast<int>(__ldg(p.var_down_bits + expert)) : B;
  const uint8_t* d_suh = d_slab + ((B == 0) ? CptcTileBytesForBits(bits, k, n) : CptcTileBytes<B>(k, n));
  const int o0 = ch_blk * 128;
  const uint8_t* d_svh = d_suh + 2 * (k + o0);
  const float down_sc = p.down_scales != nullptr ? __ldg(p.down_scales + expert) : 1.0f;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = ch_blk * 8 + warp;
  const int o_local = warp * 16 + (lane >> 2);
  const int t0 = 2 * (lane & 3);

  for (int c0 = 0; c0 < tile.count; c0 += kCptcDecodeRoutes) {
    const int cnt = min(kCptcDecodeRoutes, tile.count - c0);
    if (threadIdx.x < kCptcDecodeRoutes) {
      s_route[threadIdx.x] =
          static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
    }
    __syncthreads();
    float acc[4];
    CptcDecodeStageInt8Slice8W<CudaT>(fc1_out, s_route, cnt, k, b_begin, nblk_slice, d_suh, s_b, s_inv);
    __syncthreads();
    CptcDecodeAccumSlice8WAny<B>(bits, d_slab, n, ntg, b_begin, nblk_slice, cptc_lut, s_b, s_inv, acc);
    s_part[t0 * 128 + o_local] = acc[0];
    s_part[(t0 + 1) * 128 + o_local] = acc[1];
    s_part[t0 * 128 + o_local + 8] = acc[2];
    s_part[(t0 + 1) * 128 + o_local + 8] = acc[3];
    cluster.sync();

    for (int m = rank + warp * csize; m < cnt; m += 8 * csize) {
      float v[4] = {0.f, 0.f, 0.f, 0.f};
      for (int rk = 0; rk < csize; ++rk) {
        const float* rem = cluster.map_shared_rank(s_part, rk);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] += rem[m * 128 + lane + 32 * j];
      }
      trellis::Hadamard128Warp(v, lane);
      CudaT* dst = fc2_out + static_cast<int64_t>(s_route[m]) * n + o0;
      const float sc = trellis::kCptcInvScale * kInvSqrt128 * down_sc;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = lane + 32 * j;
        dst[col] = CptcFromF32<CudaT>(v[j] * sc * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(d_svh + 2 * col)));
      }
    }
    cluster.sync();
  }
  asm volatile("griddepcontrol.launch_dependents;\n");
}
#endif

template <typename CudaT, int B>
__global__ void __launch_bounds__(256, 4) MoEPackedCptcFc2FastKernel(
    const CudaT* __restrict__ fc1_out,
    const uint8_t* __restrict__ down_bank,
    const uint8_t* const* __restrict__ down_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc2_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_num_tiles) return;
  extern __shared__ __align__(16) unsigned char dyn_smem[];
  __shared__ uint8_t cptc_lut[128];
  __shared__ int s_route[kCptcDecodeRoutes];
  trellis::InitCptcInt8LutU8(cptc_lut);

  const int k = p.inter_size;
  const int n = p.hidden_size;
  const int nblk = k >> 7;
  int8_t* s_b = reinterpret_cast<int8_t*>(dyn_smem);
  float* s_inv = reinterpret_cast<float*>(dyn_smem + static_cast<size_t>(k) * kCptcDecodeRoutes);
  float* s_red = reinterpret_cast<float*>(dyn_smem);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const uint8_t* d_slab = CptcSlab<&MoEPackedSlotWeights::down>(
      p, down_bank, down_ptrs, expert, static_cast<int64_t>(n) * p.down_row_bytes);
  const uint8_t* d_suh = d_slab + CptcTileBytes<B>(k, n);
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const uint8_t* d_svh = d_suh + 2 * (k + o0);
  const float down_sc = p.down_scales != nullptr ? __ldg(p.down_scales + expert) : 1.0f;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = static_cast<int>(blockIdx.x) * 8 + warp;
  const int o_local = warp * 16 + (lane >> 2);
  const int t0 = 2 * (lane & 3);

  for (int c0 = 0; c0 < tile.count; c0 += kCptcDecodeRoutes) {
    const int cnt = min(kCptcDecodeRoutes, tile.count - c0);
    if (threadIdx.x < kCptcDecodeRoutes) {
      s_route[threadIdx.x] =
          static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
    }
    __syncthreads();
    float acc[4];
    CptcDecodeStageInt8Slice8W<CudaT>(fc1_out, s_route, cnt, k, 0, nblk, d_suh, s_b, s_inv);
    __syncthreads();
    CptcDecodeAccumSlice8W<B>(d_slab, n, ntg, 0, nblk, cptc_lut, s_b, s_inv, acc);
    __syncthreads();
    s_red[t0 * 128 + o_local] = acc[0];
    s_red[(t0 + 1) * 128 + o_local] = acc[1];
    s_red[t0 * 128 + o_local + 8] = acc[2];
    s_red[(t0 + 1) * 128 + o_local + 8] = acc[3];
    __syncthreads();
    if (warp < cnt) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = s_red[warp * 128 + lane + 32 * j];
      trellis::Hadamard128Warp(v, lane);
      CudaT* dst = fc2_out + static_cast<int64_t>(s_route[warp]) * n + o0;
      const float sc = trellis::kCptcInvScale * kInvSqrt128 * down_sc;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = lane + 32 * j;
        dst[col] = CptcFromF32<CudaT>(v[j] * sc * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(d_svh + 2 * col)));
      }
    }
    __syncthreads();
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

// ---- Prefill path (32/64 routes, per-128-block INT8 activation staging + m16n8k32 INT8 IMMA) ----

template <int kGroups>
__device__ __forceinline__ void CptcRotateAndPackBlock128Int8(float (&v)[4], int m, int8_t* s_b, float* s_inv) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  trellis::Hadamard128Warp(v, lane);
  float mx = 0.f;
  bool nonfinite = false;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] *= kInvSqrt128;
    if (!isfinite(v[j])) nonfinite = true;
    mx = fmaxf(mx, fabsf(v[j]));
  }
  const bool any_nonfinite = __any_sync(0xFFFFFFFFu, nonfinite);
  mx = trellis::WarpMax(mx);
  const bool valid = (!any_nonfinite && mx > 0.f && isfinite(mx));
  const float inv = any_nonfinite ? __int_as_float(0x7fc00000) : (valid ? (mx * (1.f / 127.f)) : 0.f);
  const float qscale = valid ? (127.f / mx) : 0.f;
  // For tiny BF16 rows 127 / mx overflows to inf; divide first so the normalized value stays finite.
  const bool qscale_overflows = valid && !isfinite(qscale);
  if (lane == 0) s_inv[m] = inv;

  const int r = m >> 3;
  const int rm = m & 7;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = lane + 32 * j;
    const int kt = col >> 4;
    const int p = kt >> 1;
    const int half_idx = kt & 1;
    const int bf = trellis::BFragmentHalfIndex(col & 15);
    const int q_bf = bf >> 2;
    const int b_in = bf & 3;
    const int qi =
        valid ? __float2int_rn(qscale_overflows ? __fdiv_rn(v[j], mx) * 127.f : v[j] * qscale) : 0;
    s_b[((p * kGroups + r) * 32 + rm * 4 + q_bf) * 8 + half_idx * 4 + b_in] =
        static_cast<int8_t>(min(127, max(-127, qi)));
  }
}

template <int kGroups>
__device__ __forceinline__ void CptcZeroBlock128Int8(int m, int8_t* s_b, float* s_inv) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) s_inv[m] = 0.f;
  const int r = m >> 3;
  const int rm = m & 7;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = lane + 32 * j;
    const int kt = col >> 4;
    const int p = kt >> 1;
    const int half_idx = kt & 1;
    const int bf = trellis::BFragmentHalfIndex(col & 15);
    const int q_bf = bf >> 2;
    const int b_in = bf & 3;
    s_b[((p * kGroups + r) * 32 + rm * 4 + q_bf) * 8 + half_idx * 4 + b_in] = 0;
  }
}

template <int B, int kGroups>
__device__ __forceinline__ void CptcAccumBlockInt8(
    const uint8_t* __restrict__ codes, int b, int n_tiles, int ntg,
    const uint32_t* cptc_lut, const int8_t* s_b, const float* s_inv,
    int active_groups, float (&acc)[kGroups][4]) {
  constexpr int kTileBytes = trellis::RateTraits<B>::kTileWords * 4;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane & 3;
  const trellis::LaneBitMeta<B> plan(lane);
  const uint2* xb = reinterpret_cast<const uint2*>(s_b);

  int32_t g[kGroups][4];
#pragma unroll
  for (int r = 0; r < kGroups; ++r)
#pragma unroll
    for (int e = 0; e < 4; ++e) g[r][e] = 0;

  uint32_t af[4];
  {
    const uint8_t* t0 = codes + (static_cast<int64_t>(b * 8 + 0) * n_tiles + ntg) * kTileBytes;
    const uint8_t* t1 = codes + (static_cast<int64_t>(b * 8 + 1) * n_tiles + ntg) * kTileBytes;
    trellis::DecodeCptcInt8PairUnaligned<B>(t0, t1, plan, cptc_lut, af);
  }
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint32_t an[4];
    if (p + 1 < 4) {
      const uint8_t* t0 = codes + (static_cast<int64_t>(b * 8 + 2 * (p + 1) + 0) * n_tiles + ntg) * kTileBytes;
      const uint8_t* t1 = codes + (static_cast<int64_t>(b * 8 + 2 * (p + 1) + 1) * n_tiles + ntg) * kTileBytes;
      trellis::DecodeCptcInt8PairUnaligned<B>(t0, t1, plan, cptc_lut, an);
    }
#pragma unroll
    for (int r = 0; r < kGroups; ++r) {
      if (r < active_groups) {
        const uint2 bb = xb[(p * kGroups + r) * 32 + lane];
        trellis::MmaM16N8K32S8(g[r], af, bb.x, bb.y);
      }
    }
    if (p + 1 < 4) {
#pragma unroll
      for (int e = 0; e < 4; ++e) af[e] = an[e];
    }
  }
#pragma unroll
  for (int r = 0; r < kGroups; ++r) {
    if (r < active_groups) {
      const float s0 = s_inv[r * 8 + 2 * q];
      const float s1 = s_inv[r * 8 + 2 * q + 1];
      acc[r][0] = fmaf(static_cast<float>(g[r][0]), s0, acc[r][0]);
      acc[r][1] = fmaf(static_cast<float>(g[r][1]), s1, acc[r][1]);
      acc[r][2] = fmaf(static_cast<float>(g[r][2]), s0, acc[r][2]);
      acc[r][3] = fmaf(static_cast<float>(g[r][3]), s1, acc[r][3]);
    }
  }
}

template <int kGroups>
__device__ __forceinline__ void CptcAccumBlockInt8Var(
    int bits, const uint8_t* __restrict__ codes, int b, int n_tiles, int ntg,
    const uint32_t* cptc_lut, const int8_t* s_b, const float* s_inv,
    int active_groups, float (&acc)[kGroups][4]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane & 3;
  const CptcVarLanePlan plan(bits, lane);
  if (plan.tile_bytes == 0u) return;
  const uint2* xb = reinterpret_cast<const uint2*>(s_b);

  int32_t g[kGroups][4];
#pragma unroll
  for (int r = 0; r < kGroups; ++r)
#pragma unroll
    for (int e = 0; e < 4; ++e) g[r][e] = 0;

  uint32_t af[4];
  CptcVarLoadAndDecodePair(codes, static_cast<int64_t>(b * 8), n_tiles, ntg, plan, cptc_lut, af);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint32_t an[4];
    if (p + 1 < 4) {
      CptcVarLoadAndDecodePair(codes, static_cast<int64_t>(b * 8 + 2 * (p + 1)), n_tiles, ntg, plan, cptc_lut, an);
    }
#pragma unroll
    for (int r = 0; r < kGroups; ++r) {
      if (r < active_groups) {
        const uint2 bb = xb[(p * kGroups + r) * 32 + lane];
        trellis::MmaM16N8K32S8(g[r], af, bb.x, bb.y);
      }
    }
    if (p + 1 < 4) {
#pragma unroll
      for (int e = 0; e < 4; ++e) af[e] = an[e];
    }
  }
#pragma unroll
  for (int r = 0; r < kGroups; ++r) {
    if (r < active_groups) {
      const float s0 = s_inv[r * 8 + 2 * q];
      const float s1 = s_inv[r * 8 + 2 * q + 1];
      acc[r][0] = fmaf(static_cast<float>(g[r][0]), s0, acc[r][0]);
      acc[r][1] = fmaf(static_cast<float>(g[r][1]), s1, acc[r][1]);
      acc[r][2] = fmaf(static_cast<float>(g[r][2]), s0, acc[r][2]);
      acc[r][3] = fmaf(static_cast<float>(g[r][3]), s1, acc[r][3]);
    }
  }
}

template <int B, int kGroups>
__device__ __forceinline__ void CptcAccumBlockInt8MaybeVar(
    int bits, const uint8_t* __restrict__ codes, int b, int n_tiles, int ntg,
    const uint32_t* cptc_lut, const int8_t* s_b, const float* s_inv,
    int active_groups, float (&acc)[kGroups][4]) {
  if constexpr (B != 0) {
    CptcAccumBlockInt8<B, kGroups>(codes, b, n_tiles, ntg, cptc_lut, s_b, s_inv, active_groups, acc);
  } else {
    CptcAccumBlockInt8Var<kGroups>(bits, codes, b, n_tiles, ntg, cptc_lut, s_b, s_inv, active_groups, acc);
  }
}

template <typename CudaT, int B>
__global__ __launch_bounds__(kCptcPrefillThreads, 2) void MoEPackedCptcFc1Prefill64Kernel(
    const CudaT* __restrict__ input,
    const uint8_t* __restrict__ gate_bank,
    const uint8_t* __restrict__ up_bank,
    const uint8_t* const* __restrict__ gate_ptrs,
    const uint8_t* const* __restrict__ up_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc1_out) {
  int ch_blk = static_cast<int>(blockIdx.x);
  int tile_idx = static_cast<int>(blockIdx.y);
  if ((gridDim.y & 3u) == 0u && gridDim.y >= 16u) {
    const uint32_t cta_lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t span = gridDim.x * 4u;
    const uint32_t tgrp = cta_lin / span;
    const uint32_t rem = cta_lin - tgrp * span;
    ch_blk = static_cast<int>(rem >> 2);
    tile_idx = static_cast<int>((tgrp << 2) + (rem & 3u));
  }
  if (tile_idx >= *d_num_tiles) return;

  constexpr int kRoutes = 64;
  constexpr int kGroups = kRoutes / 8;
  __shared__ __align__(16) union {
    struct {
      int8_t b[kRoutes * 128];
      float inv[kRoutes];
    } st;
    float red[32 * kCptcPrefillRedStride];
  } sm;
  __shared__ uint32_t cptc_lut[128];
  __shared__ int s_route[kRoutes];
  __shared__ int s_row[kRoutes];
  trellis::InitCptcInt8Lut(cptc_lut);

  const int k = p.hidden_size;
  const int n = p.inter_size;
  const int nblk = k >> 7;
  const int n_tiles = n >> 4;
  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const int64_t gate_stride =
      p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : static_cast<int64_t>(n) * p.gate_row_bytes;
  const int64_t up_stride =
      p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : static_cast<int64_t>(n) * p.up_row_bytes;
  const uint8_t* g_slab = CptcSlab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, gate_stride);
  const uint8_t* u_slab = CptcSlab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, up_stride);
  const int bits = (B == 0) ? static_cast<int>(__ldg(p.var_gate_bits + expert)) : B;
  const int64_t tile_bytes = (B == 0) ? CptcTileBytesForBits(bits, k, n) : CptcTileBytes<B>(k, n);
  const uint8_t* g_suh = g_slab + tile_bytes;
  const uint8_t* u_suh = u_slab + tile_bytes;
  const int o0 = ch_blk * 128;
  const uint8_t* g_svh = g_suh + 2 * (k + o0);
  const uint8_t* u_svh = u_suh + 2 * (k + o0);
  const float gu_sc = p.gate_up_scales != nullptr ? __ldg(p.gate_up_scales + expert) : 1.0f;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_lane = lane >> 2;
  const int q = lane & 3;
  const int ntg = ch_blk * 8 + warp;

  float g_post[4], u_post[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = lane + 32 * j;
    g_post[j] = trellis::kCptcInvScale * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(g_svh + 2 * col));
    u_post[j] = trellis::kCptcInvScale * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(u_svh + 2 * col));
  }

  for (int c0 = 0; c0 < tile.count; c0 += kRoutes) {
    const int cnt = min(kRoutes, tile.count - c0);
    const int active_groups = (cnt + 7) >> 3;
    if (threadIdx.x < kRoutes) {
      const int r = static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
      s_route[threadIdx.x] = r;
      s_row[threadIdx.x] = r / p.k;
    }
    __syncthreads();

    const int num_proj = p.relu_squared ? 1 : 2;
    for (int proj = 0; proj < num_proj; ++proj) {
      const uint8_t* slab = (proj == 0) ? g_slab : u_slab;
      const uint8_t* suh = (proj == 0) ? g_suh : u_suh;
      float acc[kGroups][4];
#pragma unroll
      for (int r = 0; r < kGroups; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[r][e] = 0.f;

      for (int b = 0; b < nblk; ++b) {
        float ds[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ds[j] = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(suh + 2 * (b * 128 + lane + 32 * j)));
        }
#pragma unroll
        for (int m = warp; m < kRoutes; m += kCptcPrefillWarps) {
          if (m < cnt) {
            const CudaT* x = input + static_cast<int64_t>(s_row[m]) * k + b * 128;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = CptcToF32<CudaT>(x[lane + 32 * j]) * ds[j];
            CptcRotateAndPackBlock128Int8<kGroups>(v, m, sm.st.b, sm.st.inv);
          } else if (m < active_groups * 8) {
            CptcZeroBlock128Int8<kGroups>(m, sm.st.b, sm.st.inv);
          }
        }
        __syncthreads();
        CptcAccumBlockInt8MaybeVar<B, kGroups>(bits, slab, b, n_tiles, ntg, cptc_lut, sm.st.b, sm.st.inv,
                                               active_groups, acc);
        __syncthreads();
      }

      const int ol = warp * 16 + g_lane;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        if (sub * 32 >= cnt) break;
#pragma unroll
        for (int lr = 0; lr < 4; ++lr) {
          const int r = sub * 4 + lr;
          const int tl = lr * 8 + 2 * q;
          sm.red[tl * kCptcPrefillRedStride + ol] = acc[r][0];
          sm.red[(tl + 1) * kCptcPrefillRedStride + ol] = acc[r][1];
          sm.red[tl * kCptcPrefillRedStride + ol + 8] = acc[r][2];
          sm.red[(tl + 1) * kCptcPrefillRedStride + ol + 8] = acc[r][3];
        }
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
          const int lm = warp + pass * kCptcPrefillWarps;
          const int m = sub * 32 + lm;
          if (m < cnt) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = sm.red[lm * kCptcPrefillRedStride + lane + 32 * j];
            trellis::Hadamard128Warp(v, lane);
            CudaT* dst = fc1_out + static_cast<int64_t>(s_route[m]) * n + o0;
            if (p.relu_squared) {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                dst[lane + 32 * j] = CptcRelu2FromScaled<CudaT>((v[j] * g_post[j]) * gu_sc, p);
              }
            } else if (proj == 0) {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                dst[lane + 32 * j] = CptcFromF32<CudaT>((v[j] * g_post[j]) * gu_sc);
              }
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int col = lane + 32 * j;
                const float g_val = CptcToF32<CudaT>(dst[col]);
                dst[col] = CptcEvalGatedFromRoundedG<CudaT>(g_val, (v[j] * u_post[j]) * gu_sc, p);
              }
            }
          }
        }
        __syncthreads();
      }
    }
  }
}

template <typename CudaT, int B>
__global__ __launch_bounds__(kCptcPrefillThreads, 2) void MoEPackedCptcFc1PrefillKernel(
    const CudaT* __restrict__ input,
    const uint8_t* __restrict__ gate_bank,
    const uint8_t* __restrict__ up_bank,
    const uint8_t* const* __restrict__ gate_ptrs,
    const uint8_t* const* __restrict__ up_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc1_out) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_num_tiles) return;

  __shared__ __align__(16) union {
    struct {
      int8_t bg[kCptcPrefillRoutes * 128];
      int8_t bu[kCptcPrefillRoutes * 128];
      float inv_g[kCptcPrefillRoutes];
      float inv_u[kCptcPrefillRoutes];
    } st;
    struct {
      float g[16 * kCptcPrefillRedStride];
      float u[16 * kCptcPrefillRedStride];
    } red;
  } sm;
  __shared__ uint32_t cptc_lut[128];
  __shared__ int s_route[kCptcPrefillRoutes];
  __shared__ int s_row[kCptcPrefillRoutes];
  trellis::InitCptcInt8Lut(cptc_lut);

  const int k = p.hidden_size;
  const int n = p.inter_size;
  const int nblk = k >> 7;
  const int n_tiles = n >> 4;
  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const int64_t gate_stride =
      p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : static_cast<int64_t>(n) * p.gate_row_bytes;
  const int64_t up_stride =
      p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : static_cast<int64_t>(n) * p.up_row_bytes;
  const uint8_t* g_slab = CptcSlab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, gate_stride);
  const uint8_t* u_slab = CptcSlab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, up_stride);
  const int bits = (B == 0) ? static_cast<int>(__ldg(p.var_gate_bits + expert)) : B;
  const int64_t tile_bytes = (B == 0) ? CptcTileBytesForBits(bits, k, n) : CptcTileBytes<B>(k, n);
  const uint8_t* g_suh = g_slab + tile_bytes;
  const uint8_t* u_suh = u_slab + tile_bytes;
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const uint8_t* g_svh = g_suh + 2 * (k + o0);
  const uint8_t* u_svh = u_suh + 2 * (k + o0);

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_lane = lane >> 2;
  const int q = lane & 3;
  const int ntg = static_cast<int>(blockIdx.x) * 8 + warp;

  for (int c0 = 0; c0 < tile.count; c0 += kCptcPrefillRoutes) {
    const int cnt = min(kCptcPrefillRoutes, tile.count - c0);
    const int active_groups = (cnt + 7) >> 3;
    if (threadIdx.x < kCptcPrefillRoutes) {
      const int r = static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
      s_route[threadIdx.x] = r;
      s_row[threadIdx.x] = r / p.k;
    }
    __syncthreads();

    float acc_g[kCptcPrefillGroups][4];
    float acc_u[kCptcPrefillGroups][4];
#pragma unroll
    for (int r = 0; r < kCptcPrefillGroups; ++r)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc_g[r][e] = 0.f;
        acc_u[r][e] = 0.f;
      }

    for (int b = 0; b < nblk; ++b) {
      float gs[4], us[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = b * 128 + lane + 32 * j;
        gs[j] = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(g_suh + 2 * idx));
        us[j] = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(u_suh + 2 * idx));
      }
#pragma unroll
      for (int m = warp; m < kCptcPrefillRoutes; m += kCptcPrefillWarps) {
        if (m < cnt) {
          const CudaT* x = input + static_cast<int64_t>(s_row[m]) * k + b * 128;
          float vg[4], vu[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float xv = CptcToF32<CudaT>(x[lane + 32 * j]);
            vg[j] = xv * gs[j];
            vu[j] = xv * us[j];
          }
          CptcRotateAndPackBlock128Int8<kCptcPrefillGroups>(vg, m, sm.st.bg, sm.st.inv_g);
          if (!p.relu_squared) CptcRotateAndPackBlock128Int8<kCptcPrefillGroups>(vu, m, sm.st.bu, sm.st.inv_u);
        } else if (m < active_groups * 8) {
          CptcZeroBlock128Int8<kCptcPrefillGroups>(m, sm.st.bg, sm.st.inv_g);
          if (!p.relu_squared) CptcZeroBlock128Int8<kCptcPrefillGroups>(m, sm.st.bu, sm.st.inv_u);
        }
      }
      __syncthreads();
      CptcAccumBlockInt8MaybeVar<B, kCptcPrefillGroups>(bits, g_slab, b, n_tiles, ntg, cptc_lut, sm.st.bg, sm.st.inv_g,
                                                        active_groups, acc_g);
      if (!p.relu_squared) {
        CptcAccumBlockInt8MaybeVar<B, kCptcPrefillGroups>(bits, u_slab, b, n_tiles, ntg, cptc_lut, sm.st.bu,
                                                          sm.st.inv_u, active_groups, acc_u);
      }
      __syncthreads();
    }

    float g_post[4], u_post[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = lane + 32 * j;
      g_post[j] = trellis::kCptcInvScale * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(g_svh + 2 * col));
      u_post[j] = trellis::kCptcInvScale * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(u_svh + 2 * col));
    }
#pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
      if (half_idx * 16 >= cnt) break;
      const int ol = warp * 16 + g_lane;
#pragma unroll
      for (int lr = 0; lr < 2; ++lr) {
        const int r = half_idx * 2 + lr;
        const int tl = lr * 8 + 2 * q;
        sm.red.g[tl * kCptcPrefillRedStride + ol] = acc_g[r][0];
        sm.red.g[(tl + 1) * kCptcPrefillRedStride + ol] = acc_g[r][1];
        sm.red.g[tl * kCptcPrefillRedStride + ol + 8] = acc_g[r][2];
        sm.red.g[(tl + 1) * kCptcPrefillRedStride + ol + 8] = acc_g[r][3];
        sm.red.u[tl * kCptcPrefillRedStride + ol] = acc_u[r][0];
        sm.red.u[(tl + 1) * kCptcPrefillRedStride + ol] = acc_u[r][1];
        sm.red.u[tl * kCptcPrefillRedStride + ol + 8] = acc_u[r][2];
        sm.red.u[(tl + 1) * kCptcPrefillRedStride + ol + 8] = acc_u[r][3];
      }
      __syncthreads();
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int lm = warp + pass * kCptcPrefillWarps;
        const int m = half_idx * 16 + lm;
        if (m < cnt) {
          float gv[4], uv[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            gv[j] = sm.red.g[lm * kCptcPrefillRedStride + lane + 32 * j];
            uv[j] = sm.red.u[lm * kCptcPrefillRedStride + lane + 32 * j];
          }
          trellis::Hadamard128Warp(gv, lane);
          trellis::Hadamard128Warp(uv, lane);
          CudaT* dst = fc1_out + static_cast<int64_t>(s_route[m]) * n + o0;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dst[lane + 32 * j] = CptcFc1Activation<CudaT>(gv[j] * g_post[j], uv[j] * u_post[j], expert, p);
          }
        }
      }
      __syncthreads();
    }
  }
}

template <typename CudaT, int B, int kRoutes = kCptcPrefillRoutes>
__global__ __launch_bounds__(kCptcPrefillThreads, 2) void MoEPackedCptcFc2PrefillKernel(
    const CudaT* __restrict__ fc1_out,
    const uint8_t* __restrict__ down_bank,
    const uint8_t* const* __restrict__ down_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc2_out) {
  int ch_blk = static_cast<int>(blockIdx.x);
  int tile_idx = static_cast<int>(blockIdx.y);
  if ((gridDim.y & 3u) == 0u && gridDim.y >= 16u) {
    const uint32_t cta_lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t span = gridDim.x * 4u;
    const uint32_t tgrp = cta_lin / span;
    const uint32_t rem = cta_lin - tgrp * span;
    ch_blk = static_cast<int>(rem >> 2);
    tile_idx = static_cast<int>((tgrp << 2) + (rem & 3u));
  }
  if (tile_idx >= *d_num_tiles) return;

  constexpr int kGroups = kRoutes / 8;
  __shared__ __align__(16) union {
    struct {
      int8_t b[kRoutes * 128];
      float inv[kRoutes];
    } st;
    float red[32 * kCptcPrefillRedStride];
  } sm;
  __shared__ uint32_t cptc_lut[128];
  __shared__ int s_route[kRoutes];
  trellis::InitCptcInt8Lut(cptc_lut);

  const int k = p.inter_size;
  const int n = p.hidden_size;
  const int nblk = k >> 7;
  const int n_tiles = n >> 4;
  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const uint8_t* d_slab = CptcSlab<&MoEPackedSlotWeights::down>(
      p, down_bank, down_ptrs, expert, static_cast<int64_t>(n) * p.down_row_bytes);
  const int bits = (B == 0) ? static_cast<int>(__ldg(p.var_down_bits + expert)) : B;
  const uint8_t* d_suh = d_slab + ((B == 0) ? CptcTileBytesForBits(bits, k, n) : CptcTileBytes<B>(k, n));
  const int o0 = ch_blk * 128;
  const uint8_t* d_svh = d_suh + 2 * (k + o0);
  const float down_sc = p.down_scales != nullptr ? __ldg(p.down_scales + expert) : 1.0f;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_lane = lane >> 2;
  const int q = lane & 3;
  const int ntg = ch_blk * 8 + warp;

  float d_post[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = lane + 32 * j;
    d_post[j] = trellis::kCptcInvScale * kInvSqrt128 * down_sc *
                gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(d_svh + 2 * col));
  }

  for (int c0 = 0; c0 < tile.count; c0 += kRoutes) {
    const int cnt = min(kRoutes, tile.count - c0);
    const int active_groups = (cnt + 7) >> 3;
    if (threadIdx.x < kRoutes) {
      s_route[threadIdx.x] =
          static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
    }
    __syncthreads();

    float acc[kGroups][4];
#pragma unroll
    for (int r = 0; r < kGroups; ++r)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][e] = 0.f;

    for (int b = 0; b < nblk; ++b) {
      float ds[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ds[j] = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(d_suh + 2 * (b * 128 + lane + 32 * j)));
      }
#pragma unroll
      for (int m = warp; m < kRoutes; m += kCptcPrefillWarps) {
        if (m < cnt) {
          const CudaT* x = fc1_out + static_cast<int64_t>(s_route[m]) * k + b * 128;
          float v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) v[j] = CptcToF32<CudaT>(x[lane + 32 * j]) * ds[j];
          CptcRotateAndPackBlock128Int8<kGroups>(v, m, sm.st.b, sm.st.inv);
        } else if (m < active_groups * 8) {
          CptcZeroBlock128Int8<kGroups>(m, sm.st.b, sm.st.inv);
        }
      }
      __syncthreads();
      CptcAccumBlockInt8MaybeVar<B, kGroups>(bits, d_slab, b, n_tiles, ntg, cptc_lut, sm.st.b, sm.st.inv,
                                             active_groups, acc);
      __syncthreads();
    }

    const int ol = warp * 16 + g_lane;
#pragma unroll
    for (int sub = 0; sub < (kRoutes / 32); ++sub) {
      if (sub * 32 >= cnt) break;
#pragma unroll
      for (int lr = 0; lr < 4; ++lr) {
        const int r = sub * 4 + lr;
        const int tl = lr * 8 + 2 * q;
        sm.red[tl * kCptcPrefillRedStride + ol] = acc[r][0];
        sm.red[(tl + 1) * kCptcPrefillRedStride + ol] = acc[r][1];
        sm.red[tl * kCptcPrefillRedStride + ol + 8] = acc[r][2];
        sm.red[(tl + 1) * kCptcPrefillRedStride + ol + 8] = acc[r][3];
      }
      __syncthreads();
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const int lm = warp + pass * kCptcPrefillWarps;
        const int m = sub * 32 + lm;
        if (m < cnt) {
          float v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) v[j] = sm.red[lm * kCptcPrefillRedStride + lane + 32 * j];
          trellis::Hadamard128Warp(v, lane);
          CudaT* dst = fc2_out + static_cast<int64_t>(s_route[m]) * n + o0;
#pragma unroll
          for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = CptcFromF32<CudaT>(v[j] * d_post[j]);
        }
      }
      __syncthreads();
    }
  }
}

template <auto kernel>
Status CptcPrepareKernel(size_t smem) {
  static std::atomic<int> configured_smem[64] = {};
  int dev = 0;
  const int req = static_cast<int>(smem);
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
    if (configured_smem[dev].load(std::memory_order_acquire) > req) return Status::OK();
    // Serialize the attribute update with the cache update: otherwise a concurrent smaller request can
    // lower the driver limit after a larger one has been recorded, and later large launches would fail.
    static std::mutex configure_mutex;
    std::lock_guard<std::mutex> lock(configure_mutex);
    if (configured_smem[dev].load(std::memory_order_acquire) > req) return Status::OK();
    if (req > 0) {
      CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, req));
    }
    CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    configured_smem[dev].store(req + 1, std::memory_order_release);
    return Status::OK();
  }
  static_cast<void>(cudaGetLastError());
  if (req > 0) {
    CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, req));
  }
  return CUDA_CALL(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
}

// Cluster size of the split-K decode kernels: the largest divisor of K / 128 in [2, max_size], or the
// ORT_MOE_CPTC_FC{1,2}_DECODE_CLUSTER override (0 disables them). Returns 0 when there is no valid size.
int CptcDecodeClusterSize(int k, int requested, int max_size) {
  const int nblk = k >> 7;
  if (requested >= 0) return (requested >= 1 && requested <= 8 && nblk % requested == 0) ? requested : 0;
  for (int c = std::min(max_size, 8); c >= 2; --c) {
    if (nblk % c == 0) return c;
  }
  return 0;
}

template <auto kernel, typename... Args>
Status LaunchCptcDecodeCluster(cudaStream_t stream, int n_cols, int k, int csize, int launch_tiles, bool& launched,
                               Args... args) {
  launched = false;
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_ok;
  if (!sm90_ok.Get([](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, kernel); })) {
    return Status::OK();
  }
  const int nblk_slice = (k >> 7) / csize;
  const size_t smem = static_cast<size_t>(nblk_slice) * 128 * kCptcDecodeRoutes +
                      static_cast<size_t>(kCptcDecodeRoutes) * static_cast<size_t>(nblk_slice) * sizeof(float);
  ORT_RETURN_IF_ERROR((CptcPrepareKernel<kernel>(smem)));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned int>((n_cols / 128) * csize), static_cast<unsigned int>(launch_tiles));
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned int>(csize);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  if (cudaLaunchKernelEx(&cfg, kernel, args...) == cudaSuccess) {
    launched = true;
  } else {
    static_cast<void>(cudaGetLastError());
  }
  return Status::OK();
}

template <typename CudaT, int B>
Status LaunchCptcFc1(cudaStream_t stream, const CudaT* input, const uint8_t* gate_bank, const uint8_t* up_bank,
                     const uint8_t* const* gate_ptrs, const uint8_t* const* up_ptrs, const int* sorted_routes,
                     const MoEPackedTile* tiles, const int* d_num_tiles, int launch_tiles,
                     const MoEPackedParams& p, CudaT* fc1_out, bool use_prefill_tiles, bool use_prefill_64) {
  if (use_prefill_tiles) {
    if (use_prefill_64) {
      const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
      const dim3 pf_grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles_aligned));
      const auto pf64_kernel = MoEPackedCptcFc1Prefill64Kernel<CudaT, B>;
      ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc1Prefill64Kernel<CudaT, B>>(0)));
      pf64_kernel<<<pf_grid, kCptcPrefillThreads, 0, stream>>>(
          input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles, d_num_tiles, p, fc1_out);
      return CUDA_CALL(cudaGetLastError());
    }
    const dim3 pf_grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles));
    const auto pf_kernel = MoEPackedCptcFc1PrefillKernel<CudaT, B>;
    ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc1PrefillKernel<CudaT, B>>(0)));
    pf_kernel<<<pf_grid, kCptcPrefillThreads, 0, stream>>>(
        input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles, d_num_tiles, p, fc1_out);
    return CUDA_CALL(cudaGetLastError());
  }
  // SM90 split-K cluster decode (any rate, including CPTC_INT8_VAR) with 4 CTAs per cluster when hidden_size % 512 == 0.
  // Narrower inputs (e.g. hidden_size 768: 6 blocks of 128) leave too little work per CTA; the generic kernel wins.
  static const bool use_sm90_cluster =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_TRELLIS_SM90_CLUSTER_DECODE", 1) != 0;
  static const int fc1_cluster_env = ParseEnvironmentVariableWithDefault<int>("ORT_MOE_CPTC_FC1_DECODE_CLUSTER", -1);
  const int fc1_csize = !use_sm90_cluster            ? 0
                        : fc1_cluster_env >= 0       ? CptcDecodeClusterSize(p.hidden_size, fc1_cluster_env, 8)
                        : (p.hidden_size % 512) == 0 ? 4
                                                     : 0;
  if (fc1_csize > 0) {
    bool launched = false;
    ORT_RETURN_IF_ERROR((LaunchCptcDecodeCluster<&MoEPackedCptcFc1ClusterKernel<CudaT, B>>(
        stream, p.inter_size, p.hidden_size, fc1_csize, launch_tiles, launched, input, gate_bank, up_bank, gate_ptrs,
        up_ptrs, sorted_routes, tiles, d_num_tiles, p, fc1_out)));
    if (launched) return Status::OK();
  }
  const dim3 grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles));
  const size_t smem = CptcDecodeStageBytes(p.hidden_size);
  const auto kernel = MoEPackedCptcFc1Kernel<CudaT, B>;
  ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc1Kernel<CudaT, B>>(smem)));
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_pdl;
  if (sm90_pdl.Get([kernel](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, kernel); })) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(kCptcDecodeThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, kernel, input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles,
                           d_num_tiles, p, fc1_out) == cudaSuccess) {
      return Status::OK();
    }
    static_cast<void>(cudaGetLastError());
  }
  kernel<<<grid, kCptcDecodeThreads, smem, stream>>>(input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes,
                                                     tiles, d_num_tiles, p, fc1_out);
  return CUDA_CALL(cudaGetLastError());
}

template <typename CudaT, int B>
Status LaunchCptcFc2(cudaStream_t stream, const CudaT* fc1_out, const uint8_t* down_bank,
                     const uint8_t* const* down_ptrs, const int* sorted_routes, const MoEPackedTile* tiles,
                     const int* d_num_tiles, int launch_tiles, const MoEPackedParams& p, CudaT* fc2_out,
                     bool use_prefill_tiles, bool use_prefill_64) {
  if (use_prefill_tiles) {
    if (use_prefill_64) {
      const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
      const dim3 pf_grid(static_cast<unsigned int>(p.hidden_size / 128), static_cast<unsigned int>(launch_tiles_aligned));
      const auto pf64_kernel = MoEPackedCptcFc2PrefillKernel<CudaT, B, 64>;
      ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc2PrefillKernel<CudaT, B, 64>>(0)));
      pf64_kernel<<<pf_grid, kCptcPrefillThreads, 0, stream>>>(
          fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, p, fc2_out);
      return CUDA_CALL(cudaGetLastError());
    }
    const dim3 pf_grid(static_cast<unsigned int>(p.hidden_size / 128), static_cast<unsigned int>(launch_tiles));
    const auto pf_kernel = MoEPackedCptcFc2PrefillKernel<CudaT, B, 32>;
    ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc2PrefillKernel<CudaT, B, 32>>(0)));
    pf_kernel<<<pf_grid, kCptcPrefillThreads, 0, stream>>>(
        fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, p, fc2_out);
    return CUDA_CALL(cudaGetLastError());
  }
  const dim3 grid(static_cast<unsigned int>(p.hidden_size / 128), static_cast<unsigned int>(launch_tiles));
  // The fast decode kernel decodes one fixed rate; CPTC_INT8_VAR (B == 0) uses the generic decode kernel.
  if constexpr (B != 0) {
    static const bool use_sm90_fast_fc2 =
        ParseEnvironmentVariableWithDefault<int>("ORT_MOE_TRELLIS_SM90_CLUSTER_DECODE", 1) != 0;
    static onnxruntime::cuda::CudaPerDeviceFlag sm90_fc2_ok;
    if (use_sm90_fast_fc2 && p.inter_size <= 1024 &&
        sm90_fc2_ok.Get([](int device) {
          return onnxruntime::cuda::DeviceRunsSm90Kernels(device, MoEPackedCptcFc2FastKernel<CudaT, B>);
        })) {
      const size_t st_b = static_cast<size_t>(p.inter_size) * kCptcDecodeRoutes +
                          static_cast<size_t>(kCptcDecodeRoutes) * (p.inter_size / 128) * sizeof(float);
      const size_t rd_b = static_cast<size_t>(kCptcDecodeRoutes) * 128 * sizeof(float);
      const size_t fsmem = st_b > rd_b ? st_b : rd_b;
      const auto fkernel = MoEPackedCptcFc2FastKernel<CudaT, B>;
      ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc2FastKernel<CudaT, B>>(fsmem)));
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = grid;
      cfg.blockDim = dim3(256);
      cfg.dynamicSmemBytes = fsmem;
      cfg.stream = stream;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attr;
      cfg.numAttrs = 1;
      if (cudaLaunchKernelEx(&cfg, fkernel, fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, p,
                             fc2_out) == cudaSuccess) {
        return Status::OK();
      }
      static_cast<void>(cudaGetLastError());
    }
  }
  // SM90 split-K cluster decode (any rate, including CPTC_INT8_VAR) for FC2 inputs wider than the fast kernel stages.
  static const bool use_sm90_cluster_fc2 =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_TRELLIS_SM90_CLUSTER_DECODE", 1) != 0;
  static const int fc2_cluster_env = ParseEnvironmentVariableWithDefault<int>("ORT_MOE_CPTC_FC2_DECODE_CLUSTER", -1);
  const int fc2_csize = (use_sm90_cluster_fc2 && (p.inter_size > 1024 || fc2_cluster_env > 0))
                            ? CptcDecodeClusterSize(p.inter_size, fc2_cluster_env, 8)
                            : 0;
  if (fc2_csize > 0) {
    bool launched = false;
    ORT_RETURN_IF_ERROR((LaunchCptcDecodeCluster<&MoEPackedCptcFc2ClusterKernel<CudaT, B>>(
        stream, p.hidden_size, p.inter_size, fc2_csize, launch_tiles, launched, fc1_out, down_bank, down_ptrs,
        sorted_routes, tiles, d_num_tiles, p, fc2_out)));
    if (launched) return Status::OK();
  }
  const size_t smem = CptcDecodeStageBytes(p.inter_size);
  const auto kernel = MoEPackedCptcFc2Kernel<CudaT, B>;
  ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc2Kernel<CudaT, B>>(smem)));
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_pdl;
  if (sm90_pdl.Get([kernel](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, kernel); })) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(kCptcDecodeThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, kernel, fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, p,
                           fc2_out) == cudaSuccess) {
      return Status::OK();
    }
    static_cast<void>(cudaGetLastError());
  }
  kernel<<<grid, kCptcDecodeThreads, smem, stream>>>(fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles,
                                                     p, fc2_out);
  return CUDA_CALL(cudaGetLastError());
}

template <typename F>
Status CptcDispatchBits(int type, F&& f) {
  if (gguf_quant::IsCptcVarType(type)) {
    return f(std::integral_constant<int, 0>{});
  }
  switch (gguf_quant::TrellisBits(type)) {
    case 1:
      return f(std::integral_constant<int, 1>{});
    case 2:
      return f(std::integral_constant<int, 2>{});
    case 3:
      return f(std::integral_constant<int, 3>{});
    case 4:
      return f(std::integral_constant<int, 4>{});
    case 5:
      return f(std::integral_constant<int, 5>{});
    case 6:
      return f(std::integral_constant<int, 6>{});
    case 9:
      return f(std::integral_constant<int, 9>{});
    case 10:
      return f(std::integral_constant<int, 10>{});
    default:
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "MoEPacked: unsupported CPTC type ", type);
  }
}

}  // namespace

Status GetMoEPackedCptcKernelSupport(int device_id, bool& supported) {
  int previous_device = -1;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&previous_device));
  auto restore_device = gsl::finally([previous_device, device_id]() {
    if (previous_device != device_id) {
      ORT_IGNORE_RETURN_VALUE(CUDA_CALL(cudaSetDevice(previous_device)));
    }
  });
  if (previous_device != device_id) CUDA_RETURN_IF_ERROR(cudaSetDevice(device_id));
  cudaFuncAttributes f16_fc1{}, f16_fc2{}, bf16_fc1{}, bf16_fc2{};
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&f16_fc1, MoEPackedCptcFc1Kernel<half, 4>));
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&f16_fc2, MoEPackedCptcFc2Kernel<half, 4>));
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&bf16_fc1, MoEPackedCptcFc1Kernel<__nv_bfloat16, 4>));
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&bf16_fc2, MoEPackedCptcFc2Kernel<__nv_bfloat16, 4>));
  supported = f16_fc1.ptxVersion >= 80 && f16_fc2.ptxVersion >= 80 &&
              bf16_fc1.ptxVersion >= 80 && bf16_fc2.ptxVersion >= 80;
  return Status::OK();
}

bool MoEPackedCptcSupported(const MoEPackedParams& params) {
  const bool fixed_ok = gguf_quant::IsCptcMoEType(params.gate_type) && params.up_type == params.gate_type &&
                        gguf_quant::IsCptcMoEType(params.down_type);
  const bool var_ok = gguf_quant::IsCptcVarType(params.gate_type) && gguf_quant::IsCptcVarType(params.up_type) &&
                      gguf_quant::IsCptcVarType(params.down_type) && params.var_gate_bits != nullptr &&
                      params.var_down_bits != nullptr;
  return (fixed_ok || var_ok) &&
         params.hidden_size % 128 == 0 && params.inter_size % 128 == 0 &&
         params.hidden_size <= kMoEPackedMaxHiddenSize && params.inter_size <= kMoEPackedMaxHiddenSize;
}

template <typename CudaT>
Status LaunchMoEPackedCptcTiles(
    cudaStream_t stream,
    const CudaT* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank,
    const uint8_t* down_bank,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    int launch_tiles,
    const MoEPackedParams& params,
    CudaT* fc1_out,
    CudaT* fc2_out,
    const uint8_t* const* gate_ptrs,
    const uint8_t* const* up_ptrs,
    const uint8_t* const* down_ptrs,
    bool use_prefill_tiles,
    bool use_prefill_64) {
  ORT_RETURN_IF_NOT(MoEPackedCptcSupported(params), "MoEPacked: unsupported CPTC expert configuration");
  if (launch_tiles <= 0) return Status::OK();
  const uint8_t* const* eff_gate_ptrs = gate_ptrs != nullptr ? gate_ptrs : params.var_gate_ptrs;
  const uint8_t* const* eff_up_ptrs = up_ptrs != nullptr ? up_ptrs : params.var_up_ptrs;
  const uint8_t* const* eff_down_ptrs = down_ptrs != nullptr ? down_ptrs : params.var_down_ptrs;
  if (gguf_quant::IsCptcVarType(params.gate_type)) {
    ORT_RETURN_IF_NOT(eff_gate_ptrs != nullptr && eff_up_ptrs != nullptr && eff_down_ptrs != nullptr,
                      "MoEPacked: CPTC_INT8_VAR requires per-slot pointer tables");
  } else if (use_prefill_tiles && use_prefill_64 && gate_ptrs == nullptr && up_ptrs == nullptr &&
             down_ptrs == nullptr && params.borrowed_weights == nullptr) {
    bool handled = false;
    ORT_RETURN_IF_ERROR((moe_trellis_sm90::TryLaunchMoEPackedTrellisSm90GroupedPrefill<CudaT, true>(
        stream, input, gate_bank, up_bank, down_bank, sorted_routes, tiles, d_num_tiles, params, fc2_out, handled)));
    if (handled) return Status::OK();
  }
  ORT_RETURN_IF_ERROR(CptcDispatchBits(params.gate_type, [&](auto bits) {
    return LaunchCptcFc1<CudaT, decltype(bits)::value>(stream, input, gate_bank, up_bank, eff_gate_ptrs, eff_up_ptrs,
                                                       sorted_routes, tiles, d_num_tiles, launch_tiles, params,
                                                       fc1_out, use_prefill_tiles, use_prefill_64);
  }));
  return CptcDispatchBits(params.down_type, [&](auto bits) {
    return LaunchCptcFc2<CudaT, decltype(bits)::value>(stream, fc1_out, down_bank, eff_down_ptrs, sorted_routes, tiles,
                                                       d_num_tiles, launch_tiles, params, fc2_out, use_prefill_tiles,
                                                       use_prefill_64);
  });
}

template Status LaunchMoEPackedCptcTiles<half>(
    cudaStream_t, const half*, const uint8_t*, const uint8_t*, const uint8_t*, const int*, const MoEPackedTile*,
    const int*, int, const MoEPackedParams&, half*, half*, const uint8_t* const*, const uint8_t* const*,
    const uint8_t* const*, bool, bool);
template Status LaunchMoEPackedCptcTiles<__nv_bfloat16>(
    cudaStream_t, const __nv_bfloat16*, const uint8_t*, const uint8_t*, const uint8_t*, const int*,
    const MoEPackedTile*, const int*, int, const MoEPackedParams&, __nv_bfloat16*, __nv_bfloat16*,
    const uint8_t* const*, const uint8_t* const*, const uint8_t* const*, bool, bool);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
