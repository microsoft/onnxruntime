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
__device__ __forceinline__ CudaT CptcFc1Activation(float g_raw, float u_raw, const MoEPackedParams& p) {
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

// Parallel gate (blockIdx.z == 0) + up (blockIdx.z == 1) decode FC1 kernel: doubles active CTAs to saturate high-SM
// GPUs (e.g. RTX 5090 170 SMs when inter_size/128 = 4), halves work per CTA, and halves SASS icache footprint.
// Writes gate into fc1_out and up into up_scratch (which safely reuses fc2_out while hidden_size >= inter_size).
template <typename CudaT, int B>
__global__ __launch_bounds__(kCptcDecodeThreads, 2) void MoEPackedCptcFc1SplitKernel(
    const CudaT* __restrict__ input,
    const uint8_t* __restrict__ gate_bank,
    const uint8_t* __restrict__ up_bank,
    const uint8_t* const* __restrict__ gate_ptrs,
    const uint8_t* const* __restrict__ up_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc1_out,
    CudaT* __restrict__ up_scratch) {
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

  const int proj = static_cast<int>(blockIdx.z);
  const int k = p.hidden_size;
  const int n = p.inter_size;
  int8_t* s_b = reinterpret_cast<int8_t*>(cptc_smem);
  float* s_inv = reinterpret_cast<float*>(cptc_smem + static_cast<size_t>(k) * kCptcDecodeRoutes * sizeof(int8_t));
  float* s_red = reinterpret_cast<float*>(cptc_smem);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const int64_t stride =
      proj == 0 ? (p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : static_cast<int64_t>(n) * p.gate_row_bytes)
                : (p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : static_cast<int64_t>(n) * p.up_row_bytes);
  const uint8_t* slab = proj == 0 ? CptcSlab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, stride)
                                  : CptcSlab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, stride);
  const int bits = (B == 0) ? static_cast<int>(__ldg(p.var_gate_bits + expert)) : B;
  const int64_t tile_bytes = (B == 0) ? CptcTileBytesForBits(bits, k, n) : CptcTileBytes<B>(k, n);
  const uint8_t* suh = slab + tile_bytes;
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const uint8_t* svh = suh + 2 * (k + o0);
  const float gu_sc = p.gate_up_scales != nullptr ? __ldg(p.gate_up_scales + expert) : 1.0f;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = static_cast<int>(blockIdx.x) * 8 + (warp & 7);
  CudaT* out_base = (proj == 0) ? fc1_out : up_scratch;

  for (int c0 = 0; c0 < tile.count; c0 += kCptcDecodeRoutes) {
    const int cnt = min(kCptcDecodeRoutes, tile.count - c0);
    if (threadIdx.x < kCptcDecodeRoutes) {
      const int r = static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
      s_route[threadIdx.x] = r;
      s_row[threadIdx.x] = r / p.k;
    }
    __syncthreads();
    float acc[4];
    CptcDecodeStageInt8<CudaT>(input, s_row, cnt, k, suh, s_b, s_inv);
    __syncthreads();
    CptcDecodeAccumulateInt8MaybeVar<B>(bits, slab, k, n, ntg, cptc_lut, s_b, s_inv, acc);
    __syncthreads();
    CptcDecodeStorePartial(s_red, acc);
    __syncthreads();
    if (warp < cnt) {
      float v[4];
      CptcDecodeFinish(s_red, warp, svh, v);
      const int64_t out_stride = (proj == 0) ? static_cast<int64_t>(n) : static_cast<int64_t>(p.hidden_size);
      CudaT* dst = out_base + static_cast<int64_t>(s_route[warp]) * out_stride + o0;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = CptcFromF32<CudaT>(v[j] * gu_sc);
    }
    __syncthreads();
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedCptcSwiGLUKernel(
    CudaT* __restrict__ fc1_out,
    const CudaT* __restrict__ up_scratch,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_num_tiles) return;
  const MoEPackedTile tile = tiles[tile_idx];
  const int n = p.inter_size;
  const int hidden = p.hidden_size;
  const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (col < n) {
    for (int c = 0; c < tile.count; ++c) {
      const int64_t route = static_cast<int64_t>(sorted_routes[tile.start_route + c]);
      const int64_t g_idx = route * n + col;
      const int64_t u_idx = route * hidden + col;
      const float g_val = CptcToF32<CudaT>(fc1_out[g_idx]);
      const float u_val = CptcToF32<CudaT>(up_scratch[u_idx]);
      fc1_out[g_idx] = CptcEvalGatedFromRoundedG<CudaT>(g_val, u_val, p);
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
// Empty pre-SM90 bodies. The parameter lists must match the SM90 definitions exactly, including __restrict__: nvcc
// emits host stubs for every target architecture, and MSVC rejects stubs whose parameter types differ (C2912).
template <typename CudaT, int B>
__global__ void MoEPackedCptcFc1ClusterKernel(const CudaT* __restrict__, const uint8_t* __restrict__,
                                              const uint8_t* __restrict__, const uint8_t* const* __restrict__,
                                              const uint8_t* const* __restrict__, const int* __restrict__,
                                              const MoEPackedTile* __restrict__, const int* __restrict__,
                                              MoEPackedParams, CudaT* __restrict__) {}
template <typename CudaT, int B>
__global__ void MoEPackedCptcFc2ClusterKernel(const CudaT* __restrict__, const uint8_t* __restrict__,
                                              const uint8_t* const* __restrict__, const int* __restrict__,
                                              const MoEPackedTile* __restrict__, const int* __restrict__,
                                              MoEPackedParams, CudaT* __restrict__) {}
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

__device__ __forceinline__ float CptcFastIntToFloat(int32_t c) {
  // Exact for |c| < 2^22; 128 * 127 * 124 = 2,015,744 < 4,194,304.
  return __uint_as_float(static_cast<uint32_t>(c) + 0x4B400000u) - 12582912.0f;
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

  if constexpr (kGroups > 8) {
    // 128-route (16-group) paired 2-IMMA loop: keeps live int32 accumulators to 4 regs so acc[16][4] stays
    // zero-spill at 2 CTAs/SM while halving trellis weight loads and LUT decodes vs 64-route tiles.
    auto run_paired = [&](auto full_tag) {
      constexpr bool kFull = decltype(full_tag)::value;
#pragma unroll 1
      for (int half_blk = 0; half_blk < 2; ++half_blk) {
        const int p0 = half_blk * 2;
        uint32_t af0[4], af1[4];
        {
          const uint8_t* t0 = codes + (static_cast<int64_t>(b * 8 + 2 * p0 + 0) * n_tiles + ntg) * kTileBytes;
          const uint8_t* t1 = codes + (static_cast<int64_t>(b * 8 + 2 * p0 + 1) * n_tiles + ntg) * kTileBytes;
          trellis::DecodeCptcInt8PairUnaligned<B>(t0, t1, plan, cptc_lut, af0);
        }
        {
          const uint8_t* t2 = codes + (static_cast<int64_t>(b * 8 + 2 * p0 + 2) * n_tiles + ntg) * kTileBytes;
          const uint8_t* t3 = codes + (static_cast<int64_t>(b * 8 + 2 * p0 + 3) * n_tiles + ntg) * kTileBytes;
          trellis::DecodeCptcInt8PairUnaligned<B>(t2, t3, plan, cptc_lut, af1);
        }
#pragma unroll
        for (int r = 0; r < kGroups; ++r) {
          if (kFull || r < active_groups) {
            int32_t gacc[4] = {0, 0, 0, 0};
            const uint2 bb0 = xb[(p0 * kGroups + r) * 32 + lane];
            const uint2 bb1 = xb[((p0 + 1) * kGroups + r) * 32 + lane];
            trellis::MmaM16N8K32S8(gacc, af0, bb0.x, bb0.y);
            trellis::MmaM16N8K32S8(gacc, af1, bb1.x, bb1.y);
            const float s0 = s_inv[r * 8 + 2 * q];
            const float s1 = s_inv[r * 8 + 2 * q + 1];
            acc[r][0] = fmaf(CptcFastIntToFloat(gacc[0]), s0, acc[r][0]);
            acc[r][1] = fmaf(CptcFastIntToFloat(gacc[1]), s1, acc[r][1]);
            acc[r][2] = fmaf(CptcFastIntToFloat(gacc[2]), s0, acc[r][2]);
            acc[r][3] = fmaf(CptcFastIntToFloat(gacc[3]), s1, acc[r][3]);
          }
        }
      }
    };
    if (active_groups == kGroups) {
      run_paired(std::true_type{});
    } else {
      run_paired(std::false_type{});
    }
  } else {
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
        acc[r][0] = fmaf(CptcFastIntToFloat(g[r][0]), s0, acc[r][0]);
        acc[r][1] = fmaf(CptcFastIntToFloat(g[r][1]), s1, acc[r][1]);
        acc[r][2] = fmaf(CptcFastIntToFloat(g[r][2]), s0, acc[r][2]);
        acc[r][3] = fmaf(CptcFastIntToFloat(g[r][3]), s1, acc[r][3]);
      }
    }
  }
}

// ---- Pipelined cp.async prefill engine (matches CptcGemmKernel's ~300 TFLOPS pipeline) ----
// Separates Hadamard128 + INT8 quantization into a single-pass prologue per (tile, 128-K block) (eliminating 4x
// redundant staging in FC1 and 16x in FC2), then streams both codes and pre-packed INT8 activations into SMEM via
// multi-stage cp.async so the GEMM mainloop runs pure SMEM LUT decode + m16n8k32 IMMA at 2 CTAs/SM.

template <int B>
struct CptcPrefillPipePlan {
  static constexpr int kTileWords = trellis::RateTraits<B>::kTileWords;
  static constexpr int kCodeWords = 8 * 8 * kTileWords;
  static constexpr int kActWords = 8 * 256;  // 64 routes x 128 B = 8192 B = 2048 u32
  static constexpr int kScaleWords = 64;     // 64 floats
  static constexpr int kStageWords = kCodeWords + kActWords + kScaleWords;
  static constexpr int kStageBytes = kStageWords * 4;
  static constexpr int kStaticReserve = 1024;  // lut[128] + s_route[64] + overhead

  static constexpr int FitStages() {
    for (int s = 3; s >= 2; --s) {
      const int total = s * kStageBytes + kStaticReserve;
      const int padded = ((total + 255) / 256) * 256 + 1024;
      if (2 * padded <= 101376 && total <= 100352) {
        return s;
      }
    }
    return 2;
  }
  static constexpr int kStages = FitStages();
  static constexpr int kEpilogueBytes = 32 * kCptcPrefillRedStride * static_cast<int>(sizeof(float));
  static constexpr int kSmemBytes =
      (kStages * kStageBytes > kEpilogueBytes) ? (kStages * kStageBytes) : kEpilogueBytes;
};

// kMode: 0 = fc1 gate, 1 = fc1 up, 2 = fc2 down
template <typename CudaT, int B, int kMode>
__global__ __launch_bounds__(kCptcPrefillThreads, 2) void PrepareMoEPackedCptcPrefillActsKernel(
    const CudaT* __restrict__ src,
    const uint8_t* __restrict__ weight_bank,
    const uint8_t* const* __restrict__ weight_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    int tile_offset,
    MoEPackedParams p,
    int8_t* __restrict__ packed_acts,
    float* __restrict__ act_scales) {
  const int local_tile = static_cast<int>(blockIdx.y);
  const int tile_idx = tile_offset + local_tile;
  if (tile_idx >= *d_num_tiles) return;
  const int b = static_cast<int>(blockIdx.x);

  constexpr int kRoutes = 64;
  constexpr int kGroups = 8;
  __shared__ __align__(16) int8_t sm_b[kRoutes * 128];
  __shared__ __align__(16) float sm_s[kRoutes];
  __shared__ int s_row[kRoutes];

  const MoEPackedTile tile = tiles[tile_idx];
  const int cnt = min(kRoutes, tile.count);
  const int active_groups = (cnt + 7) >> 3;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kRoutes) {
    const int r = (tid < cnt) ? sorted_routes[tile.start_route + tid] : 0;
    s_row[tid] = (kMode < 2) ? (r / p.k) : r;
  }
  __syncthreads();

  const int k = (kMode < 2) ? p.hidden_size : p.inter_size;
  const int n = (kMode < 2) ? p.inter_size : p.hidden_size;
  const int nblk = k >> 7;
  const int expert = tile.expert;
  const int64_t stride = (kMode == 0)
                             ? (p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes
                                                            : static_cast<int64_t>(n) * p.gate_row_bytes)
                             : ((kMode == 1) ? (p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes
                                                                          : static_cast<int64_t>(n) * p.up_row_bytes)
                                             : static_cast<int64_t>(n) * p.down_row_bytes);
  const uint8_t* slab = (kMode == 0) ? CptcSlab<&MoEPackedSlotWeights::gate>(p, weight_bank, weight_ptrs, expert, stride)
                                     : ((kMode == 1) ? CptcSlab<&MoEPackedSlotWeights::up>(p, weight_bank, weight_ptrs, expert, stride)
                                                     : CptcSlab<&MoEPackedSlotWeights::down>(p, weight_bank, weight_ptrs, expert, stride));
  const uint8_t* suh = slab + CptcTileBytes<B>(k, n);

  const int warp = tid >> 5;
  const int lane = tid & 31;
  float ds[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ds[j] = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(suh + 2 * (b * 128 + lane + 32 * j)));
  }

#pragma unroll
  for (int m = warp; m < kRoutes; m += kCptcPrefillWarps) {
    if (m < cnt) {
      const CudaT* x = src + static_cast<int64_t>(s_row[m]) * k + b * 128;
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = CptcToF32<CudaT>(x[lane + 32 * j]) * ds[j];
      CptcRotateAndPackBlock128Int8<kGroups>(v, m, sm_b, sm_s);
    } else if (m < active_groups * 8) {
      CptcZeroBlock128Int8<kGroups>(m, sm_b, sm_s);
    }
  }
  __syncthreads();

  const size_t blk_idx = static_cast<size_t>(local_tile) * nblk + b;
  uint4* dst_b = reinterpret_cast<uint4*>(packed_acts + blk_idx * (kRoutes * 128));
  const uint4* src_b = reinterpret_cast<const uint4*>(sm_b);
  dst_b[tid] = src_b[tid];
  dst_b[tid + 256] = src_b[tid + 256];
  if (tid < kRoutes) {
    act_scales[blk_idx * kRoutes + tid] = sm_s[tid];
  }
}

// kMode: 0 = fc1 gate -> fc1_out, 1 = fc1 up + SwiGLU -> fc1_out, 2 = fc2 down -> fc2_out
template <typename CudaT, int B, int kMode>
__global__ __launch_bounds__(kCptcPrefillThreads, 2) void MoEPackedCptcPrefillPipeKernel(
    const int8_t* __restrict__ packed_acts,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ weight_bank,
    const uint8_t* const* __restrict__ weight_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    int tile_offset,
    int batch_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ out) {
  int ch_blk = static_cast<int>(blockIdx.x);
  int local_tile = static_cast<int>(blockIdx.y);
  if ((gridDim.y & 3u) == 0u && gridDim.y >= 16u) {
    const uint32_t cta_lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t span = gridDim.x * 4u;
    const uint32_t tgrp = cta_lin / span;
    const uint32_t rem = cta_lin - tgrp * span;
    ch_blk = static_cast<int>(rem >> 2);
    local_tile = static_cast<int>((tgrp << 2) + (rem & 3u));
  }
  const int tile_idx = tile_offset + local_tile;
  if (local_tile >= batch_tiles || tile_idx >= *d_num_tiles) return;

  using Plan = CptcPrefillPipePlan<B>;
  constexpr int kRoutes = 64;
  constexpr int kGroups = 8;
  constexpr int kTileWords = Plan::kTileWords;
  constexpr int kCodeWords = Plan::kCodeWords;
  constexpr int kActWords = Plan::kActWords;
  constexpr int kStageWords = Plan::kStageWords;
  constexpr int kStages = Plan::kStages;
  constexpr int kTileUnits = 8 * (kTileWords / 4);
  constexpr int kCodeUnits = 8 * kTileUnits;
  constexpr int kCodeCopies = (kCodeUnits + kCptcPrefillThreads - 1) / kCptcPrefillThreads;

  extern __shared__ __align__(16) uint32_t smem[];
  __shared__ uint32_t cptc_lut[128];
  __shared__ int s_route[kRoutes];
  trellis::InitCptcInt8Lut(cptc_lut);

  const MoEPackedTile tile = tiles[tile_idx];
  const int cnt = min(kRoutes, tile.count);
  const int active_groups = (cnt + 7) >> 3;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kRoutes) {
    s_route[tid] = (tid < cnt) ? sorted_routes[tile.start_route + tid] : 0;
  }

  const int k = (kMode < 2) ? p.hidden_size : p.inter_size;
  const int n = (kMode < 2) ? p.inter_size : p.hidden_size;
  const int nblk = k >> 7;
  const int n_tiles = n >> 4;
  const int expert = tile.expert;
  const int64_t stride = (kMode == 0)
                             ? (p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes
                                                            : static_cast<int64_t>(n) * p.gate_row_bytes)
                             : ((kMode == 1) ? (p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes
                                                                          : static_cast<int64_t>(n) * p.up_row_bytes)
                                             : static_cast<int64_t>(n) * p.down_row_bytes);
  const uint8_t* slab = (kMode == 0) ? CptcSlab<&MoEPackedSlotWeights::gate>(p, weight_bank, weight_ptrs, expert, stride)
                                     : ((kMode == 1) ? CptcSlab<&MoEPackedSlotWeights::up>(p, weight_bank, weight_ptrs, expert, stride)
                                                     : CptcSlab<&MoEPackedSlotWeights::down>(p, weight_bank, weight_ptrs, expert, stride));
  const uint32_t* slab_u32 = reinterpret_cast<const uint32_t*>(slab);
  const int o0 = ch_blk * 128;
  const uint8_t* svh = slab + CptcTileBytes<B>(k, n) + 2 * (k + o0);
  const float out_sc = (kMode < 2) ? (p.gate_up_scales != nullptr ? __ldg(p.gate_up_scales + expert) : 1.0f)
                                   : (p.down_scales != nullptr ? __ldg(p.down_scales + expert) : 1.0f);

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int q = lane & 3;
  const int n_tile0 = ch_blk * 8;

  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int64_t stage_code_step = static_cast<int64_t>(8) * n_tiles * kTileWords;
  const uint32_t* act_base =
      reinterpret_cast<const uint32_t*>(packed_acts + static_cast<size_t>(local_tile) * nblk * (kRoutes * 128));
  const float* sc_base = act_scales + static_cast<size_t>(local_tile) * nblk * kRoutes;

  const uint32_t* code_src[kCodeCopies];
  uint32_t code_dst[kCodeCopies];
  bool code_ok[kCodeCopies];
#pragma unroll
  for (int i = 0; i < kCodeCopies; ++i) {
    const int u = tid + kCptcPrefillThreads * i;
    const int w = u / kTileUnits;
    const int uu = u % kTileUnits;
    const int d = uu / (kTileWords / 4);
    const int word = 4 * (uu % (kTileWords / 4));
    code_ok[i] = (u < kCodeUnits);
    const int64_t t_idx = static_cast<int64_t>(d) * n_tiles + (n_tile0 + w);
    code_src[i] = slab_u32 + t_idx * kTileWords + word;
    code_dst[i] = smem_base + 4u * static_cast<uint32_t>(w * 8 * kTileWords + 4 * uu);
  }
  const uint32_t act_dst0 = smem_base + 4u * static_cast<uint32_t>(kCodeWords + 4 * tid);
  const uint32_t act_dst1 = smem_base + 4u * static_cast<uint32_t>(kCodeWords + 4 * (tid + 256));
  const uint32_t sc_dst0 = smem_base + 4u * static_cast<uint32_t>(kCodeWords + kActWords + 4 * tid);

  auto issue_stage = [&](int b, int buf_idx) {
    const uint32_t byte_off = 4u * static_cast<uint32_t>(kStageWords * buf_idx);
#pragma unroll
    for (int i = 0; i < kCodeCopies; ++i) {
      if (code_ok[i]) {
        trellis::CpAsync16(code_dst[i] + byte_off, code_src[i] + static_cast<int64_t>(b) * stage_code_step);
      }
    }
    const uint32_t* a_ptr = act_base + static_cast<size_t>(b) * kActWords;
    trellis::CpAsync16(act_dst0 + byte_off, a_ptr + 4 * tid);
    trellis::CpAsync16(act_dst1 + byte_off, a_ptr + 4 * (tid + 256));
    if (tid < 16) {
      trellis::CpAsync16(sc_dst0 + byte_off, sc_base + static_cast<size_t>(b) * kRoutes + 4 * tid);
    }
  };

#pragma unroll 1
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < nblk) issue_stage(s, s);
    trellis::CpAsyncCommit();
  }

  const trellis::LaneBitMeta<B> plan(lane);
  float acc[kGroups][4];
#pragma unroll
  for (int r = 0; r < kGroups; ++r)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[r][e] = 0.f;

  auto run_k_loop = [&](auto full_tag) {
    constexpr bool kFull = decltype(full_tag)::value;
#pragma unroll 1
    for (int b = 0, cur = 0, next = kStages - 1; b < nblk; ++b) {
      trellis::CpAsyncWait<kStages - 2>();
      __syncthreads();
      if (b + kStages - 1 < nblk) issue_stage(b + kStages - 1, next);
      trellis::CpAsyncCommit();

      const uint32_t* stage_ptr = smem + cur * kStageWords;
      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
      next = (next + 1 == kStages) ? 0 : (next + 1);

      const uint32_t* tile_base = stage_ptr + warp * 8 * kTileWords;
      const uint2* xb = reinterpret_cast<const uint2*>(stage_ptr + kCodeWords);
      const float* s_inv = reinterpret_cast<const float*>(stage_ptr + kCodeWords + kActWords);

      int32_t gacc[kGroups][4];
#pragma unroll
      for (int r = 0; r < kGroups; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) gacc[r][e] = 0;

      uint32_t af[4];
      trellis::DecodeCptcInt8PairAligned<B>(tile_base, tile_base + kTileWords, plan, cptc_lut, af);
#pragma unroll
      for (int p_idx = 0; p_idx < 4; ++p_idx) {
        uint32_t an[4];
        if (p_idx + 1 < 4) {
          trellis::DecodeCptcInt8PairAligned<B>(tile_base + (2 * (p_idx + 1)) * kTileWords,
                                                tile_base + (2 * (p_idx + 1) + 1) * kTileWords, plan, cptc_lut, an);
        }
#pragma unroll
        for (int r = 0; r < kGroups; ++r) {
          if (kFull || r < active_groups) {
            const uint2 bb = xb[(p_idx * kGroups + r) * 32 + lane];
            trellis::MmaM16N8K32S8(gacc[r], af, bb.x, bb.y);
          }
        }
        if (p_idx + 1 < 4) {
#pragma unroll
          for (int e = 0; e < 4; ++e) af[e] = an[e];
        }
      }
#pragma unroll
      for (int r = 0; r < kGroups; ++r) {
        if (kFull || r < active_groups) {
          const float s0 = s_inv[r * 8 + 2 * q];
          const float s1 = s_inv[r * 8 + 2 * q + 1];
          acc[r][0] = fmaf(CptcFastIntToFloat(gacc[r][0]), s0, acc[r][0]);
          acc[r][1] = fmaf(CptcFastIntToFloat(gacc[r][1]), s1, acc[r][1]);
          acc[r][2] = fmaf(CptcFastIntToFloat(gacc[r][2]), s0, acc[r][2]);
          acc[r][3] = fmaf(CptcFastIntToFloat(gacc[r][3]), s1, acc[r][3]);
        }
      }
    }
  };

  if (active_groups == kGroups) {
    run_k_loop(std::true_type{});
  } else {
    run_k_loop(std::false_type{});
  }
  trellis::CpAsyncWait<0>();
  __syncthreads();

  float post[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = lane + 32 * j;
    post[j] = trellis::kCptcInvScale * kInvSqrt128 *
              gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(svh + 2 * col));
  }

  float* red = reinterpret_cast<float*>(smem);
  const int ol = warp * 16 + g_lane;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    if (sub * 32 >= cnt) break;
#pragma unroll
    for (int lr = 0; lr < 4; ++lr) {
      const int r = sub * 4 + lr;
      const int tl = lr * 8 + 2 * q;
      red[tl * kCptcPrefillRedStride + ol] = acc[r][0];
      red[(tl + 1) * kCptcPrefillRedStride + ol] = acc[r][1];
      red[tl * kCptcPrefillRedStride + ol + 8] = acc[r][2];
      red[(tl + 1) * kCptcPrefillRedStride + ol + 8] = acc[r][3];
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int lm = warp + pass * kCptcPrefillWarps;
      const int m = sub * 32 + lm;
      if (m < cnt) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = red[lm * kCptcPrefillRedStride + lane + 32 * j];
        trellis::Hadamard128Warp(v, lane);
        CudaT* dst = out + static_cast<int64_t>(s_route[m]) * n + o0;
        if constexpr (kMode == 1) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int col = lane + 32 * j;
            const float g_val = CptcToF32<CudaT>(dst[col]);
            dst[col] = CptcEvalGatedFromRoundedG<CudaT>(g_val, ScaleMoEPackedTrellisOutput(v[j], post[j], out_sc), p);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dst[lane + 32 * j] = CptcFromF32<CudaT>(ScaleMoEPackedTrellisOutput(v[j], post[j], out_sc));
          }
        }
      }
    }
    __syncthreads();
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

template <typename CudaT, int B, int kRoutes = 64>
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
            CudaT* dst = fc1_out + static_cast<int64_t>(s_route[m]) * n + o0;
            if (p.relu_squared) {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                dst[lane + 32 * j] = CptcRelu2FromScaled<CudaT>((v[j] * g_post[j]) * gu_sc, p);
              }
            } else if (proj == 0) {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                dst[lane + 32 * j] = CptcFromF32<CudaT>(ScaleMoEPackedTrellisOutput(v[j], g_post[j], gu_sc));
              }
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int col = lane + 32 * j;
                const float g_val = CptcToF32<CudaT>(dst[col]);
                dst[col] = CptcEvalGatedFromRoundedG<CudaT>(
                    g_val, ScaleMoEPackedTrellisOutput(v[j], u_post[j], gu_sc), p);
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
  const float gu_sc = p.gate_up_scales != nullptr ? __ldg(p.gate_up_scales + expert) : 1.0f;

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
            dst[lane + 32 * j] = CptcFc1Activation<CudaT>(ScaleMoEPackedTrellisOutput(gv[j], g_post[j], gu_sc),
                                                          ScaleMoEPackedTrellisOutput(uv[j], u_post[j], gu_sc), p);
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
    d_post[j] = trellis::kCptcInvScale * kInvSqrt128 *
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
          for (int j = 0; j < 4; ++j) {
            dst[lane + 32 * j] = CptcFromF32<CudaT>(ScaleMoEPackedTrellisOutput(v[j], d_post[j], down_sc));
          }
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
                     const MoEPackedParams& p, CudaT* fc1_out, CudaT* up_scratch,
                     bool use_prefill_tiles, bool use_prefill_64, bool use_prefill_128,
                     size_t fc2_out_bytes) {
  if (use_prefill_tiles) {
    if constexpr (B != 0) {
      const int64_t g_stride = p.gate_exp_stride_bytes > 0
                                   ? p.gate_exp_stride_bytes
                                   : static_cast<int64_t>(p.inter_size) * p.gate_row_bytes;
      const int64_t u_stride = p.up_exp_stride_bytes > 0
                                   ? p.up_exp_stride_bytes
                                   : static_cast<int64_t>(p.inter_size) * p.up_row_bytes;
      const size_t nblk = static_cast<size_t>(p.hidden_size >> 7);
      // INT8 activations plus one FP32 scale per route and 128-wide block; 512 bytes cover both 256-byte roundings.
      const size_t per_tile_bytes =
          static_cast<size_t>(64) * static_cast<size_t>(p.hidden_size) + nblk * 64 * sizeof(float);
      const bool aligned = gate_ptrs == nullptr && up_ptrs == nullptr && p.borrowed_weights == nullptr &&
                           (reinterpret_cast<uintptr_t>(gate_bank) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(up_bank) & 15u) == 0 &&
                           (g_stride & 15) == 0 && (u_stride & 15) == 0;
      // The FC1 pipe evaluates SwiGLU only.
      if (use_prefill_64 && !use_prefill_128 && !p.relu_squared && MoEPackedCptcPrefillPipeEnabled() && aligned &&
          up_scratch != nullptr && fc2_out_bytes >= per_tile_bytes + 512) {
        const int max_batch_tiles = std::max(1, static_cast<int>((fc2_out_bytes - 512) / per_tile_bytes));
        constexpr size_t kSmem = static_cast<size_t>(CptcPrefillPipePlan<B>::kSmemBytes);
        ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcPrefillPipeKernel<CudaT, B, 0>>(kSmem)));
        ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcPrefillPipeKernel<CudaT, B, 1>>(kSmem)));
        for (int t0 = 0; t0 < launch_tiles; t0 += max_batch_tiles) {
          const int cur_tiles = std::min(max_batch_tiles, launch_tiles - t0);
          const size_t acts_bytes = ((static_cast<size_t>(cur_tiles) * 64 * p.hidden_size) + 255u) & ~size_t{255u};
          int8_t* packed_acts = reinterpret_cast<int8_t*>(up_scratch);
          float* act_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(up_scratch) + acts_bytes);
          const dim3 prep_grid(static_cast<unsigned int>(nblk), static_cast<unsigned int>(cur_tiles));
          const int cur_tiles_aligned = (cur_tiles >= 16) ? ((cur_tiles + 3) & ~3) : cur_tiles;
          const dim3 gemm_grid(static_cast<unsigned int>(p.inter_size / 128),
                               static_cast<unsigned int>(cur_tiles_aligned));
          PrepareMoEPackedCptcPrefillActsKernel<CudaT, B, 0><<<prep_grid, kCptcPrefillThreads, 0, stream>>>(
              input, gate_bank, gate_ptrs, sorted_routes, tiles, d_num_tiles, t0, p, packed_acts, act_scales);
          MoEPackedCptcPrefillPipeKernel<CudaT, B, 0><<<gemm_grid, kCptcPrefillThreads, kSmem, stream>>>(
              packed_acts, act_scales, gate_bank, gate_ptrs, sorted_routes, tiles, d_num_tiles, t0, cur_tiles, p,
              fc1_out);
          PrepareMoEPackedCptcPrefillActsKernel<CudaT, B, 1><<<prep_grid, kCptcPrefillThreads, 0, stream>>>(
              input, up_bank, up_ptrs, sorted_routes, tiles, d_num_tiles, t0, p, packed_acts, act_scales);
          MoEPackedCptcPrefillPipeKernel<CudaT, B, 1><<<gemm_grid, kCptcPrefillThreads, kSmem, stream>>>(
              packed_acts, act_scales, up_bank, up_ptrs, sorted_routes, tiles, d_num_tiles, t0, cur_tiles, p,
              fc1_out);
        }
        return CUDA_CALL(cudaGetLastError());
      }
    }
    if (use_prefill_128) {
      const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
      const dim3 pf_grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles_aligned));
      const auto pf128_kernel = MoEPackedCptcFc1Prefill64Kernel<CudaT, B, 128>;
      ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc1Prefill64Kernel<CudaT, B, 128>>(0)));
      pf128_kernel<<<pf_grid, kCptcPrefillThreads, 0, stream>>>(
          input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles, d_num_tiles, p, fc1_out);
      return CUDA_CALL(cudaGetLastError());
    }
    if (use_prefill_64) {
      const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
      const dim3 pf_grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles_aligned));
      const auto pf64_kernel = MoEPackedCptcFc1Prefill64Kernel<CudaT, B, 64>;
      ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc1Prefill64Kernel<CudaT, B, 64>>(0)));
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
  static const bool split_fc1_enabled = []() {
    const char* v = std::getenv("ORT_MOE_TRELLIS_SPLIT_FC1");
    return v == nullptr || std::atoi(v) != 0;
  }();
  if (split_fc1_enabled && up_scratch != nullptr && p.hidden_size >= p.inter_size && !p.relu_squared) {
    const dim3 grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles), 2u);
    const size_t smem = CptcDecodeStageBytes(p.hidden_size);
    const auto split_kernel = MoEPackedCptcFc1SplitKernel<CudaT, B>;
    ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc1SplitKernel<CudaT, B>>(smem)));
    const dim3 act_grid(static_cast<unsigned int>((p.inter_size + 255) / 256), static_cast<unsigned int>(launch_tiles));
    const auto act_kernel = MoEPackedCptcSwiGLUKernel<CudaT>;
    static onnxruntime::cuda::CudaPerDeviceFlag sm90_pdl_split;
    if (sm90_pdl_split.Get(
            [split_kernel](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, split_kernel); })) {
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
      if (cudaLaunchKernelEx(&cfg, split_kernel, input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles,
                             d_num_tiles, p, fc1_out, up_scratch) == cudaSuccess) {
        cudaLaunchConfig_t act_cfg = {};
        act_cfg.gridDim = act_grid;
        act_cfg.blockDim = dim3(256);
        act_cfg.stream = stream;
        act_cfg.attrs = attr;
        act_cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(&act_cfg, act_kernel, fc1_out, up_scratch, sorted_routes, tiles, d_num_tiles, p) ==
            cudaSuccess) {
          return Status::OK();
        }
        static_cast<void>(cudaGetLastError());
        act_kernel<<<act_grid, 256, 0, stream>>>(fc1_out, up_scratch, sorted_routes, tiles, d_num_tiles, p);
        return CUDA_CALL(cudaGetLastError());
      }
      static_cast<void>(cudaGetLastError());
    }
    split_kernel<<<grid, kCptcDecodeThreads, smem, stream>>>(input, gate_bank, up_bank, gate_ptrs, up_ptrs,
                                                             sorted_routes, tiles, d_num_tiles, p, fc1_out, up_scratch);
    act_kernel<<<act_grid, 256, 0, stream>>>(fc1_out, up_scratch, sorted_routes, tiles, d_num_tiles, p);
    return CUDA_CALL(cudaGetLastError());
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
                     bool use_prefill_tiles, bool use_prefill_64, bool use_prefill_128,
                     void* prefill_act_ws, size_t prefill_act_ws_bytes) {
  if (use_prefill_tiles) {
    if constexpr (B != 0) {
      const int64_t d_stride = static_cast<int64_t>(p.hidden_size) * p.down_row_bytes;
      const size_t nblk = static_cast<size_t>(p.inter_size >> 7);
      const size_t per_tile_bytes =
          static_cast<size_t>(64) * static_cast<size_t>(p.inter_size) + nblk * 64 * sizeof(float);
      const bool aligned = down_ptrs == nullptr && p.borrowed_weights == nullptr &&
                           (reinterpret_cast<uintptr_t>(down_bank) & 15u) == 0 && (d_stride & 15) == 0;
      if (use_prefill_64 && !use_prefill_128 && aligned && prefill_act_ws != nullptr &&
          prefill_act_ws_bytes >= per_tile_bytes + 512) {
        const int max_batch_tiles = std::max(1, static_cast<int>((prefill_act_ws_bytes - 512) / per_tile_bytes));
        constexpr size_t kSmem = static_cast<size_t>(CptcPrefillPipePlan<B>::kSmemBytes);
        ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcPrefillPipeKernel<CudaT, B, 2>>(kSmem)));
        for (int t0 = 0; t0 < launch_tiles; t0 += max_batch_tiles) {
          const int cur_tiles = std::min(max_batch_tiles, launch_tiles - t0);
          const size_t acts_bytes = ((static_cast<size_t>(cur_tiles) * 64 * p.inter_size) + 255u) & ~size_t{255u};
          int8_t* packed_acts = static_cast<int8_t*>(prefill_act_ws);
          float* act_scales = reinterpret_cast<float*>(static_cast<uint8_t*>(prefill_act_ws) + acts_bytes);
          const dim3 prep_grid(static_cast<unsigned int>(nblk), static_cast<unsigned int>(cur_tiles));
          const int cur_tiles_aligned = (cur_tiles >= 16) ? ((cur_tiles + 3) & ~3) : cur_tiles;
          const dim3 gemm_grid(static_cast<unsigned int>(p.hidden_size / 128),
                               static_cast<unsigned int>(cur_tiles_aligned));
          PrepareMoEPackedCptcPrefillActsKernel<CudaT, B, 2><<<prep_grid, kCptcPrefillThreads, 0, stream>>>(
              fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, t0, p, packed_acts, act_scales);
          MoEPackedCptcPrefillPipeKernel<CudaT, B, 2><<<gemm_grid, kCptcPrefillThreads, kSmem, stream>>>(
              packed_acts, act_scales, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, t0, cur_tiles, p,
              fc2_out);
        }
        return CUDA_CALL(cudaGetLastError());
      }
    }
    if (use_prefill_128) {
      const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
      const dim3 pf_grid(static_cast<unsigned int>(p.hidden_size / 128), static_cast<unsigned int>(launch_tiles_aligned));
      const auto pf128_kernel = MoEPackedCptcFc2PrefillKernel<CudaT, B, 128>;
      ORT_RETURN_IF_ERROR((CptcPrepareKernel<&MoEPackedCptcFc2PrefillKernel<CudaT, B, 128>>(0)));
      pf128_kernel<<<pf_grid, kCptcPrefillThreads, 0, stream>>>(
          fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, p, fc2_out);
      return CUDA_CALL(cudaGetLastError());
    }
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
    bool use_prefill_64,
    bool use_prefill_128,
    void* prefill_act_ws,
    size_t prefill_act_ws_bytes,
    bool fc2_out_scratch) {
  ORT_RETURN_IF_NOT(MoEPackedCptcSupported(params), "MoEPacked: unsupported CPTC expert configuration");
  if (launch_tiles <= 0) return Status::OK();
  // The FC1 prefill pipe packs activations into fc2_out, so it is disabled when fc2_out holds earlier results.
  const size_t fc2_out_bytes =
      fc2_out_scratch ? static_cast<size_t>(params.num_rows) * static_cast<size_t>(params.k) *
                            static_cast<size_t>(params.hidden_size) * sizeof(CudaT)
                      : 0;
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
                                                       fc1_out, fc2_out, use_prefill_tiles, use_prefill_64,
                                                       use_prefill_128, fc2_out_bytes);
  }));
  return CptcDispatchBits(params.down_type, [&](auto bits) {
    return LaunchCptcFc2<CudaT, decltype(bits)::value>(stream, fc1_out, down_bank, eff_down_ptrs, sorted_routes, tiles,
                                                       d_num_tiles, launch_tiles, params, fc2_out, use_prefill_tiles,
                                                       use_prefill_64, use_prefill_128, prefill_act_ws,
                                                       prefill_act_ws_bytes);
  });
}

template Status LaunchMoEPackedCptcTiles<half>(
    cudaStream_t, const half*, const uint8_t*, const uint8_t*, const uint8_t*, const int*, const MoEPackedTile*,
    const int*, int, const MoEPackedParams&, half*, half*, const uint8_t* const*, const uint8_t* const*,
    const uint8_t* const*, bool, bool, bool, void*, size_t, bool);
template Status LaunchMoEPackedCptcTiles<__nv_bfloat16>(
    cudaStream_t, const __nv_bfloat16*, const uint8_t*, const uint8_t*, const uint8_t*, const int*,
    const MoEPackedTile*, const int*, int, const MoEPackedParams&, __nv_bfloat16*, __nv_bfloat16*,
    const uint8_t* const*, const uint8_t* const*, const uint8_t* const*, bool, bool, bool, void*, size_t, bool);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
