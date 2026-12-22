// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Hopper SM90 prefill acceleration for full-GPU resident CPTC and EXL3 MoEPacked layers:
//   1. Reconstructs exact per-expert route spans from MoEPacked tiles.
//   2. Streams trellis codes -> flat BF16 (CPTC, bit-exact) or FP16 (EXL3, bit-exact 4x) weights for active experts.
//   3. Fuses token gather + suh + 128-pt Hadamard on activations (5x fewer elements than weight Hadamard).
//   4. Runs cublasGemmGroupedBatchedEx (Hopper SM90a WGMMA) for gate, up, and down projections.
//   5. Fuses FC1 output Hadamard + svh + SwiGLU/SiTU + FC2 input suh + Hadamard into a single kernel between FC1 and FC2.

#pragma once

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <vector>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "contrib_ops/cuda/moe/moe_packed_trellis.h"
#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"
#include "contrib_ops/cuda/quantization/trellis/cptc_codebook.cuh"
#include "contrib_ops/cuda/quantization/trellis/exl3_codebook.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/platform/env_var_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_trellis_sm90 {

constexpr int kExl3GroupedExpTarget = 3;  // max |x_scaled| in [4, 8): zero FP16 output overflow for 4x Mul1 weights
constexpr int kMaxSm90Experts = 512;

inline bool IsSm90GroupedPrefillEnabled() {
  static const bool enabled =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_TRELLIS_SM90_GROUPED_PREFILL", 1) != 0;
  return enabled;
}

inline int TileWordsForRate(int rate_code) {
  if (rate_code >= 1 && rate_code <= 8) return rate_code * 8;
  if (rate_code == 9) return 20;
  if (rate_code == 10) return 28;
  return 0;
}

template <typename T>
__device__ __forceinline__ T FromF32(float v);
template <>
__device__ __forceinline__ half FromF32<half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 FromF32<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <typename T>
__device__ __forceinline__ float ToF32(T v) {
  return trellis::ToFloat32<T>(v);
}

template <typename CudaT>
__device__ __forceinline__ float RoundTrip(float v) {
  return ToF32<CudaT>(FromF32<CudaT>(v));
}

// value * 2^shift * channel_scale * expert_scale, with expert_scale = expert_mantissa * 2^expert_exp (frexpf). The
// powers of two are combined in one ldexpf, so no intermediate overflows or underflows unless the result does. Folding
// an extreme expert scale into svh first can overflow to inf (and 0 * inf turns zero activations into NaN), and the
// result must not change when a power of two moves between svh and the expert scale.
__device__ __forceinline__ float ScaleTrellisOutput(float value, int shift, float channel_scale, float expert_mantissa,
                                                    int expert_exp) {
  int channel_exp = 0;
  const float channel_mantissa = frexpf(channel_scale, &channel_exp);
  return ldexpf(value * channel_mantissa * expert_mantissa, shift + channel_exp + expert_exp);
}

template <typename CudaT>
__device__ __forceinline__ CudaT EvalGated(float g_raw, float u_raw, bool situ, float situ_beta,
                                           float situ_linear_beta) {
  const float g_val = RoundTrip<CudaT>(g_raw);
  const float u_val = RoundTrip<CudaT>(u_raw);
  if (situ) {
    const float sig = 1.0f / (1.0f + expf(-g_val));
    const float g_act = (situ_beta * tanhf(g_val / situ_beta)) * sig;
    const float u_act = (situ_linear_beta > 0.0f) ? (situ_linear_beta * tanhf(u_val / situ_linear_beta)) : u_val;
    return FromF32<CudaT>(g_act * u_act);
  }
  return FromF32<CudaT>(u_val * (g_val / (1.0f + expf(-g_val))));
}

template <int kRateCode>
__device__ __forceinline__ void ExtractStatesForRate(const uint8_t* tw_bytes, int lane, uint32_t& s0, uint32_t& s1,
                                                     uint32_t& s2, uint32_t& s3, uint32_t& s4, uint32_t& s5,
                                                     uint32_t& s6, uint32_t& s7) {
  const trellis::LaneBitMeta<kRateCode> meta(lane);
  uint32_t words[trellis::LaneBitMeta<kRateCode>::kLoadWords];
  if ((reinterpret_cast<uintptr_t>(tw_bytes) & 3u) == 0) {
    const uint32_t* tw = reinterpret_cast<const uint32_t*>(tw_bytes);
    constexpr int kTW = trellis::RateTraits<kRateCode>::kTileWords;
    if constexpr (kTW <= 32) {
      const uint32_t reg = (lane < kTW) ? __ldg(tw + lane) : 0u;
      trellis::LoadLaneWordsImpl<kRateCode>(
          meta, [reg](uint32_t idx) { return __shfl_sync(0xffffffffu, reg, static_cast<int>(idx)); }, words);
    } else {
      trellis::LoadLaneWordsAligned<kRateCode>(tw, meta, words);
    }
  } else {
    trellis::LoadLaneWordsUnaligned<kRateCode>(tw_bytes, meta, words);
  }
  trellis::ExtractTileStates<kRateCode>(words, meta, s0, s1, s2, s3, s4, s5, s6, s7);
}

// Reconstruct exact contiguous [start, start + count) per expert from MoEPackedTile list and populate route_to_expert.
template <int kTag = 0>
__global__ void __launch_bounds__(256) ExtractExpertRangesKernel(
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    int num_experts,
    int* __restrict__ exp_start,
    int* __restrict__ exp_count,
    int* __restrict__ route_to_expert) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < num_experts; e += 256) {
    exp_start[e] = INT_MAX;
    exp_count[e] = 0;
  }
  __syncthreads();

  const int num_tiles = *d_num_tiles;
  for (int t = tid; t < num_tiles; t += 256) {
    const MoEPackedTile tl = tiles[t];
    if (tl.expert >= 0 && tl.expert < num_experts && tl.count > 0) {
      atomicMin(&exp_start[tl.expert], tl.start_route);
      atomicAdd(&exp_count[tl.expert], tl.count);
    }
  }
  __syncthreads();

  for (int e = tid; e < num_experts; e += 256) {
    if (exp_count[e] == 0) {
      exp_start[e] = 0;
    }
  }
  __syncthreads();

  // Fill route_to_expert for all routes covered by tiles.
  for (int t = 0; t < num_tiles; ++t) {
    const MoEPackedTile tl = tiles[t];
    for (int c = tid; c < tl.count; c += 256) {
      route_to_expert[tl.start_route + c] = tl.expert;
    }
  }
}

// Pure streaming trellis -> flat [num_active, N, K] BF16 (CPTC, scaled by 1/32) or FP16 (EXL3, 4x Mul1); slot i holds
// expert active_experts[i].
template <typename GemmT, bool kIsCptc>
__global__ void __launch_bounds__(256, 4) DequantMoETrellisPureKernel(
    const uint8_t* __restrict__ bank,
    int64_t exp_stride_bytes,
    const int* __restrict__ active_experts,
    int rate_code,
    int tile_words,
    int n,
    int k,
    GemmT* __restrict__ w_out) {
  const int slot = static_cast<int>(blockIdx.y);
  const int e = active_experts[slot];

  __shared__ uint16_t cptc_lut16[kIsCptc ? 128 : 1];
  __shared__ GemmT tile_sm[8][16][16];  // 4 KB SMEM
  if constexpr (kIsCptc) {
    if (threadIdx.x < 128) {
      const float val = static_cast<float>(trellis::CptcTableValueDev(static_cast<int>(threadIdx.x))) *
                        trellis::kCptcInvScale;
      if constexpr (std::is_same_v<GemmT, __nv_bfloat16>) {
        cptc_lut16[threadIdx.x] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
      } else {
        cptc_lut16[threadIdx.x] = __half_as_ushort(__float2half_rn(val));
      }
    }
    __syncthreads();
  }

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n_tiles = n >> 4;
  const int k_tiles = k >> 4;
  const int total_tiles = n_tiles * k_tiles;
  const int tile_lin = static_cast<int>(blockIdx.x) * 8 + warp;
  if (tile_lin >= total_tiles) return;

  const int kt = tile_lin / n_tiles;
  const int nt = tile_lin - kt * n_tiles;
  const uint8_t* slab = bank + static_cast<int64_t>(e) * exp_stride_bytes;
  const uint8_t* tw = slab + static_cast<int64_t>(tile_lin) * tile_words * 4;

  uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
  switch (rate_code) {
    case 1:
      ExtractStatesForRate<1>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
      break;
    case 2:
      ExtractStatesForRate<2>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
      break;
    case 3:
      ExtractStatesForRate<3>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
      break;
    case 4:
      ExtractStatesForRate<4>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
      break;
    case 5:
      ExtractStatesForRate<5>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
      break;
    case 6:
      ExtractStatesForRate<6>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
      break;
    case 9:
      ExtractStatesForRate<9>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
      break;
    case 10:
      ExtractStatesForRate<10>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
      break;
    default:
      break;
  }

  const int g = lane >> 2;
  const int q = lane & 3;
  GemmT(*sm)[16] = tile_sm[warp];
  if constexpr (kIsCptc) {
    auto pair16 = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint32_t lo = cptc_lut16[trellis::CptcIndex(a)];
      const uint32_t hi = cptc_lut16[trellis::CptcIndex(b)];
      return lo | (hi << 16);
    };
    *reinterpret_cast<uint32_t*>(&sm[g][2 * q]) = pair16(s0, s1);
    *reinterpret_cast<uint32_t*>(&sm[g][2 * q + 8]) = pair16(s2, s3);
    *reinterpret_cast<uint32_t*>(&sm[g + 8][2 * q]) = pair16(s4, s5);
    *reinterpret_cast<uint32_t*>(&sm[g + 8][2 * q + 8]) = pair16(s6, s7);
  } else {
    // EXL3 DecodeMul1Pair yields exact 4x-scaled FP16 pair; epilogue folds 0.25f.
    *reinterpret_cast<uint32_t*>(&sm[g][2 * q]) = trellis::DecodeMul1Pair(s0, s1);
    *reinterpret_cast<uint32_t*>(&sm[g][2 * q + 8]) = trellis::DecodeMul1Pair(s2, s3);
    *reinterpret_cast<uint32_t*>(&sm[g + 8][2 * q]) = trellis::DecodeMul1Pair(s4, s5);
    *reinterpret_cast<uint32_t*>(&sm[g + 8][2 * q + 8]) = trellis::DecodeMul1Pair(s6, s7);
  }
  __syncwarp();

  const int r = lane >> 1;
  const int h8 = (lane & 1) * 8;
  GemmT* out_ptr = w_out + (static_cast<int64_t>(slot) * n + nt * 16 + r) * k + kt * 16 + h8;
  *reinterpret_cast<uint4*>(out_ptr) = *reinterpret_cast<const uint4*>(&sm[r][h8]);
}

// Gather input[sorted_routes[idx] / top_k], multiply by suh[e], apply normalized H128 -> X_rot[idx, K].
// For CPTC (BF16): 1 warp per (route, 128-block), zero SMEM.
template <typename CudaT>
__global__ void __launch_bounds__(256) GatherRotateMoEInputBf16Kernel(
    const CudaT* __restrict__ input,
    const uint8_t* __restrict__ bank,
    int64_t exp_stride_bytes,
    int64_t tile_bytes,
    const int* __restrict__ sorted_routes,
    const int* __restrict__ route_to_expert,
    int total_routes,
    int top_k,
    int k,
    __nv_bfloat16* __restrict__ x_rot) {
  const int nblk = k >> 7;
  const int item = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (item >= total_routes * nblk) return;
  const int idx = item / nblk;
  const int blk = item - idx * nblk;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  const int e = route_to_expert[idx];
  const int tok = sorted_routes[idx] / top_k;
  const uint8_t* suh = bank + static_cast<int64_t>(e) * exp_stride_bytes + tile_bytes + 2 * blk * 128;
  const CudaT* x = input + static_cast<int64_t>(tok) * k + blk * 128;

  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = lane + 32 * j;
    v[j] = ToF32<CudaT>(x[col]) * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(suh + 2 * col));
  }
  trellis::Hadamard128Warp(v, lane);
  __nv_bfloat16* dst = x_rot + static_cast<int64_t>(idx) * k + blk * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    dst[lane + 32 * j] = __float2bfloat16_rn(v[j] * trellis::kInvSqrt128);
  }
}

// Gather + suh + H128 + per-row power-of-two FP16 scaling for EXL3 (1 CTA of 256 threads per route).
template <typename CudaT>
__global__ void __launch_bounds__(256) GatherRotateMoEInputFp16Kernel(
    const CudaT* __restrict__ input,
    const uint8_t* __restrict__ bank,
    int64_t exp_stride_bytes,
    int64_t tile_bytes,
    const int* __restrict__ sorted_routes,
    const int* __restrict__ route_to_expert,
    int total_routes,
    int top_k,
    int k,
    half* __restrict__ x_rot,
    int* __restrict__ row_unshifts) {
  extern __shared__ float row_buf[];
  __shared__ float warp_max[8];

  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= total_routes) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nblk = k >> 7;
  const int e = route_to_expert[idx];
  const int tok = sorted_routes[idx] / top_k;
  const uint8_t* suh = bank + static_cast<int64_t>(e) * exp_stride_bytes + tile_bytes;
  const CudaT* x = input + static_cast<int64_t>(tok) * k;

  float mx = 0.0f;
  for (int blk = warp; blk < nblk; blk += 8) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = blk * 128 + lane + 32 * j;
      v[j] = ToF32<CudaT>(x[col]) * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(suh + 2 * col));
    }
    trellis::Hadamard128Warp(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float val = v[j] * trellis::kInvSqrt128;
      mx = fmaxf(mx, fabsf(val));
      row_buf[blk * 128 + lane + 32 * j] = val;
    }
  }
  mx = trellis::WarpMax(mx);
  if (lane == 0) warp_max[warp] = mx;
  __syncthreads();

  float total_mx = warp_max[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) total_mx = fmaxf(total_mx, warp_max[w]);
  int exp_val = 0;
  frexpf((total_mx > 0.0f && total_mx <= 3.0e38f) ? total_mx : 1.0f, &exp_val);
  const int shift = min(max(kExl3GroupedExpTarget - exp_val, -100), 100);
  if (threadIdx.x == 0) row_unshifts[idx] = -shift;

  half* dst = x_rot + static_cast<int64_t>(idx) * k;
  for (int blk = warp; blk < nblk; blk += 8) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = blk * 128 + lane + 32 * j;
      dst[col] = __float2half_rn(ldexpf(row_buf[col], shift));
    }
  }
}

// Fused between FC1 and FC2:
//   H128(Y_gate) * g_svh + H128(Y_up) * u_svh -> SwiGLU/SiTU -> * d_suh -> H128 -> X_fc2_rot.
// 1 CTA (256 threads = 8 warps) per route; supports arbitrary inter_size % 128 == 0.
template <typename CudaT, typename GemmT, bool kUseRowShift>
__global__ void __launch_bounds__(256) FusedSwiGluAndRotateFc2Kernel(
    const GemmT* y_gate_rot,
    const GemmT* __restrict__ y_up_rot,
    const uint8_t* __restrict__ gate_bank,
    const uint8_t* __restrict__ up_bank,
    const uint8_t* __restrict__ down_bank,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t down_stride,
    int64_t gate_tile_bytes,
    int64_t down_tile_bytes,
    const float* __restrict__ gate_up_scales,
    const int* __restrict__ route_to_expert,
    const int* __restrict__ gate_unshifts,
    const int* __restrict__ up_unshifts,
    int total_routes,
    int hidden,
    int inter,
    bool situ,
    float situ_beta,
    float situ_linear_beta,
    GemmT* x_fc2_rot,
    int* __restrict__ fc2_unshifts) {
  extern __shared__ float row_buf[];
  __shared__ float warp_max[8];

  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= total_routes) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nblk = inter >> 7;
  const int e = route_to_expert[idx];

  const uint8_t* g_svh = gate_bank + static_cast<int64_t>(e) * gate_stride + gate_tile_bytes + 2 * hidden;
  const uint8_t* u_svh = up_bank + static_cast<int64_t>(e) * up_stride + gate_tile_bytes + 2 * hidden;
  const uint8_t* d_suh = down_bank + static_cast<int64_t>(e) * down_stride + down_tile_bytes;
  int gu_exp = 0;
  const float gu_mant = frexpf((gate_up_scales != nullptr) ? __ldg(gate_up_scales + e) : 1.0f, &gu_exp);
  const float base_out = (kUseRowShift ? 0.25f : 1.0f) * trellis::kInvSqrt128;
  const int g_unsh = kUseRowShift ? gate_unshifts[idx] : 0;
  const int u_unsh = kUseRowShift ? up_unshifts[idx] : 0;

  const GemmT* yg_row = y_gate_rot + static_cast<int64_t>(idx) * inter;
  const GemmT* yu_row = y_up_rot + static_cast<int64_t>(idx) * inter;
  GemmT* dst = x_fc2_rot + static_cast<int64_t>(idx) * inter;

  float mx = 0.0f;
  for (int blk = warp; blk < nblk; blk += 8) {
    float gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = blk * 128 + lane + 32 * j;
      gv[j] = ToF32<GemmT>(yg_row[col]);
      uv[j] = ToF32<GemmT>(yu_row[col]);
    }
    trellis::Hadamard128Warp(gv, lane);
    trellis::Hadamard128Warp(uv, lane);
    float act[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = blk * 128 + lane + 32 * j;
      const float g_sc = base_out * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(g_svh + 2 * col));
      const float u_sc = base_out * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(u_svh + 2 * col));
      const float g_scaled = ScaleTrellisOutput(gv[j], g_unsh, g_sc, gu_mant, gu_exp);
      const float u_scaled = ScaleTrellisOutput(uv[j], u_unsh, u_sc, gu_mant, gu_exp);
      const CudaT a_q = EvalGated<CudaT>(g_scaled, u_scaled, situ, situ_beta, situ_linear_beta);
      act[j] = ToF32<CudaT>(a_q) * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(d_suh + 2 * col));
    }
    trellis::Hadamard128Warp(act, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = blk * 128 + lane + 32 * j;
      const float val = act[j] * trellis::kInvSqrt128;
      if constexpr (kUseRowShift) {
        mx = fmaxf(mx, fabsf(val));
        row_buf[col] = val;
      } else {
        dst[col] = FromF32<GemmT>(val);
      }
    }
  }

  if constexpr (kUseRowShift) {
    mx = trellis::WarpMax(mx);
    if (lane == 0) warp_max[warp] = mx;
    __syncthreads();
    float total_mx = warp_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) total_mx = fmaxf(total_mx, warp_max[w]);
    int exp_val = 0;
    frexpf((total_mx > 0.0f && total_mx <= 3.0e38f) ? total_mx : 1.0f, &exp_val);
    const int shift = min(max(kExl3GroupedExpTarget - exp_val, -100), 100);
    if (threadIdx.x == 0) fc2_unshifts[idx] = -shift;
    for (int blk = warp; blk < nblk; blk += 8) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = blk * 128 + lane + 32 * j;
        dst[col] = FromF32<GemmT>(ldexpf(row_buf[col], shift));
      }
    }
  }
}

// Post-Hadamard + d_svh + down_scales + scatter to fc2_out[sorted_routes[idx], H].
template <typename CudaT, typename GemmT, bool kUseRowShift>
__global__ void __launch_bounds__(256) PostHadamardFc2Kernel(
    const GemmT* __restrict__ y_fc2_rot,
    const uint8_t* __restrict__ down_bank,
    int64_t down_stride,
    int64_t down_tile_bytes,
    const float* __restrict__ down_scales,
    const int* __restrict__ sorted_routes,
    const int* __restrict__ route_to_expert,
    const int* __restrict__ fc2_unshifts,
    int total_routes,
    int hidden,
    int inter,
    CudaT* __restrict__ fc2_out) {
  const int nblk = hidden >> 7;
  const int item = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (item >= total_routes * nblk) return;
  const int idx = item / nblk;
  const int blk = item - idx * nblk;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  const int e = route_to_expert[idx];
  const int route_id = sorted_routes[idx];
  const uint8_t* d_svh = down_bank + static_cast<int64_t>(e) * down_stride + down_tile_bytes + 2 * (inter + blk * 128);
  int down_exp = 0;
  const float down_mant = frexpf((down_scales != nullptr) ? __ldg(down_scales + e) : 1.0f, &down_exp);
  const float base_out = (kUseRowShift ? 0.25f : 1.0f) * trellis::kInvSqrt128;
  const int unsh = kUseRowShift ? fc2_unshifts[idx] : 0;

  const GemmT* y_ptr = y_fc2_rot + static_cast<int64_t>(idx) * hidden + blk * 128;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = ToF32<GemmT>(y_ptr[lane + 32 * j]);
  trellis::Hadamard128Warp(v, lane);

  CudaT* dst = fc2_out + static_cast<int64_t>(route_id) * hidden + blk * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = lane + 32 * j;
    const float sc = base_out * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(d_svh + 2 * col));
    dst[col] = FromF32<CudaT>(ScaleTrellisOutput(v[j], unsh, sc, down_mant, down_exp));
  }
}

// cublasGemmGroupedBatchedEx is available from CUDA 12.5; older toolkits always fall back to the tile kernels.
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
#define ORT_MOE_TRELLIS_SM90_HAS_GROUPED_GEMM 1
#else
#define ORT_MOE_TRELLIS_SM90_HAS_GROUPED_GEMM 0
#endif

// Per-device state shared by all sessions. Only the cuBLAS handle and the small pinned staging arrays persist; the
// large scratch (dequantized weights of the active experts, activations, metadata) is allocated per call in stream
// order and released before returning, and every call drains its stream before releasing the mutex, so no buffer is
// reused while earlier work is still in flight.
struct Sm90GroupedState {
  std::mutex mu;
  cublasHandle_t cublas{nullptr};
  int* h_meta{nullptr};    // pinned [2 * kMaxSm90Experts]: exp_start, exp_count
  void** h_ptrs{nullptr};  // pinned [9 * kMaxSm90Experts]: A, B, C pointer arrays of the three GEMMs
  bool initialized{false};
  bool checked{false};
  bool supported{false};

  void Release() {
    if (h_meta) cudaFreeHost(h_meta);
    if (h_ptrs) cudaFreeHost(h_ptrs);
    if (cublas) cublasDestroy(cublas);
    h_meta = nullptr;
    h_ptrs = nullptr;
    cublas = nullptr;
    initialized = false;
  }

  // All-or-nothing: on any failure every partial allocation is released so the next call retries from scratch.
  bool Initialize() {
    if (initialized) return true;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) cublas = nullptr;
    if (cublas == nullptr ||
        cudaMallocHost(&h_meta, 2 * kMaxSm90Experts * sizeof(int)) != cudaSuccess ||
        cudaMallocHost(&h_ptrs, 9 * kMaxSm90Experts * sizeof(void*)) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      Release();
      return false;
    }
    initialized = true;
    return true;
  }

  ~Sm90GroupedState() { Release(); }
};

inline Sm90GroupedState& GetState(int dev) {
  static Sm90GroupedState states[16];
  return states[dev & 15];
}

inline size_t AlignUp256(size_t n) {
  return (n + size_t{255}) & ~size_t{255};
}

#if ORT_MOE_TRELLIS_SM90_HAS_GROUPED_GEMM
template <typename CudaT, bool kIsCptc>
Status TryLaunchMoEPackedTrellisSm90GroupedPrefill(
    cudaStream_t stream,
    const CudaT* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank,
    const uint8_t* down_bank,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& p,
    CudaT* fc2_out,
    bool& handled) {
  handled = false;
  if (!IsSm90GroupedPrefillEnabled()) return Status::OK();
  if (p.num_experts <= 0 || p.num_experts > kMaxSm90Experts || p.relu_squared) return Status::OK();
  if ((p.hidden_size % 128) != 0 || (p.inter_size % 128) != 0) return Status::OK();
  const int64_t total_routes_64 = static_cast<int64_t>(p.num_rows) * p.k;
  if (total_routes_64 < 2048 || total_routes_64 > INT_MAX) return Status::OK();
  const int total_routes = static_cast<int>(total_routes_64);

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
    return Status::OK();
  }

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return Status::OK();
  Sm90GroupedState& st = GetState(dev);
  std::lock_guard<std::mutex> lk(st.mu);

  if (!st.checked) {
    int major = 0, minor = 0, pools = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, dev) == cudaSuccess) {
      st.supported = (major == 9 && minor == 0) && pools != 0;
    }
    static_cast<void>(cudaGetLastError());
    st.checked = true;
  }
  if (!st.supported || !st.Initialize()) return Status::OK();

  const int gate_rate = gguf_quant::TrellisBits(p.gate_type);
  const int down_rate = gguf_quant::TrellisBits(p.down_type);
  const int gate_tw = TileWordsForRate(gate_rate);
  const int down_tw = TileWordsForRate(down_rate);
  if (gate_tw <= 0 || down_tw <= 0) return Status::OK();

  using GemmT = std::conditional_t<kIsCptc, __nv_bfloat16, half>;
  constexpr cudaDataType_t kGemmDtype = kIsCptc ? CUDA_R_16BF : CUDA_R_16F;
  constexpr bool kUseRowShift = !kIsCptc;

  const int E = p.num_experts;
  const int H = p.hidden_size;
  const int I = p.inter_size;

  // Every exit after work is enqueued drains the stream (so the shared handle and pinned arrays can be reused by the
  // next caller) and returns the per-call scratch to the stream-ordered pool.
  void* d_buf = nullptr;
  auto cleanup = gsl::finally([&]() {
    if (d_buf != nullptr) {
      static_cast<void>(cudaFreeAsync(d_buf, stream));
      static_cast<void>(cudaStreamSynchronize(stream));
    }
  });

  // Phase 1: route metadata. [exp_start | exp_count | active_experts] ints, then the route->expert map.
  const size_t meta_bytes = AlignUp256(3 * kMaxSm90Experts * sizeof(int));
  const size_t r2e_bytes = AlignUp256(static_cast<size_t>(total_routes) * sizeof(int));
  const size_t ptr_bytes = AlignUp256(9 * kMaxSm90Experts * sizeof(void*));
  const size_t unsh_bytes = kUseRowShift ? AlignUp256(static_cast<size_t>(total_routes) * 3 * sizeof(int)) : size_t{0};
  const size_t x_bytes =
      AlignUp256(static_cast<size_t>(total_routes) * static_cast<size_t>(std::max(H, I)) * sizeof(GemmT));
  const size_t yg_bytes = AlignUp256(static_cast<size_t>(total_routes) * static_cast<size_t>(I) * sizeof(GemmT));
  const size_t yu_bytes = yg_bytes;
  const size_t fixed_bytes = meta_bytes + r2e_bytes + ptr_bytes + unsh_bytes + x_bytes + yg_bytes + yu_bytes;

  // Weights are only materialized for the active experts, which are not known yet; bail out before enqueuing any work
  // when even the weight-free scratch would leave less than 2 GiB of headroom.
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < fixed_bytes + (2ULL << 30)) {
    static_cast<void>(cudaGetLastError());
    return Status::OK();
  }

  void* d_meta_buf = nullptr;
  if (cudaMallocAsync(&d_meta_buf, meta_bytes + r2e_bytes, stream) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return Status::OK();
  }
  d_buf = d_meta_buf;
  int* d_exp_start = static_cast<int*>(d_meta_buf);
  int* d_exp_count = d_exp_start + kMaxSm90Experts;
  int* d_active = d_exp_start + 2 * kMaxSm90Experts;
  int* d_r2e = reinterpret_cast<int*>(static_cast<uint8_t*>(d_meta_buf) + meta_bytes);

  // 1. Extract per-expert route ranges and route->expert map, copy 2*E ints to pinned host.
  ExtractExpertRangesKernel<0><<<1, 256, 0, stream>>>(tiles, d_num_tiles, E, d_exp_start, d_exp_count, d_r2e);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(st.h_meta, d_exp_start, static_cast<size_t>(E) * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
  CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(st.h_meta + kMaxSm90Experts, d_exp_count,
                                       static_cast<size_t>(E) * sizeof(int), cudaMemcpyDeviceToHost, stream));
  CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

  const int* h_start = st.h_meta;
  const int* h_count = st.h_meta + kMaxSm90Experts;

  int num_active = 0;
  int64_t covered_routes = 0;
  int active_e[kMaxSm90Experts];
  int active_start[kMaxSm90Experts];
  int active_count[kMaxSm90Experts];
  for (int e = 0; e < E; ++e) {
    if (h_count[e] > 0) {
      if (h_start[e] < 0 || static_cast<int64_t>(h_start[e]) + h_count[e] > total_routes) return Status::OK();
      active_e[num_active] = e;
      active_start[num_active] = h_start[e];
      active_count[num_active] = h_count[e];
      covered_routes += h_count[e];
      ++num_active;
    }
  }
  // The gather/scatter kernels below process all num_rows * k routes, so partial tile sets (e.g. offload waves that
  // cover only some routes) must use the tile kernels instead.
  if (num_active == 0 || covered_routes != total_routes) return Status::OK();

  // Phase 2: per-call scratch sized for the active experts only.
  const size_t w_bytes =
      AlignUp256(static_cast<size_t>(num_active) * static_cast<size_t>(H) * static_cast<size_t>(I) * sizeof(GemmT));
  const size_t work_bytes = ptr_bytes + unsh_bytes + x_bytes + yg_bytes + yu_bytes + w_bytes;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < work_bytes + (2ULL << 30)) {
    static_cast<void>(cudaGetLastError());
    return Status::OK();
  }
  void* d_work = nullptr;
  if (cudaMallocAsync(&d_work, work_bytes, stream) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return Status::OK();
  }
  auto work_cleanup = gsl::finally([&]() { static_cast<void>(cudaFreeAsync(d_work, stream)); });

  auto* base = static_cast<uint8_t*>(d_work);
  void** d_ptrs = reinterpret_cast<void**>(base);
  base += ptr_bytes;
  auto* d_unsh = kUseRowShift ? reinterpret_cast<int*>(base) : nullptr;
  base += unsh_bytes;
  auto* d_x = reinterpret_cast<GemmT*>(base);
  base += x_bytes;
  auto* d_yg = reinterpret_cast<GemmT*>(base);
  base += yg_bytes;
  auto* d_yu = reinterpret_cast<GemmT*>(base);
  base += yu_bytes;
  auto* d_w = reinterpret_cast<GemmT*>(base);
  int* d_gate_unsh = d_unsh;
  int* d_up_unsh = kUseRowShift ? (d_unsh + total_routes) : nullptr;
  int* d_fc2_unsh = kUseRowShift ? (d_unsh + 2 * total_routes) : nullptr;

  CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(d_active, active_e, static_cast<size_t>(num_active) * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));

  CUBLAS_RETURN_IF_ERROR(cublasSetStream(st.cublas, stream));

  std::vector<cublasOperation_t> transa(num_active, CUBLAS_OP_T);
  std::vector<cublasOperation_t> transb(num_active, CUBLAS_OP_N);
  std::vector<int> m_arr(num_active), n_arr(num_active), k_arr(num_active);
  std::vector<int> lda(num_active), ldb(num_active), ldc(num_active);
  std::vector<int> group_sz(num_active, 1);
  std::vector<float> alpha(num_active, 1.0f), beta(num_active, 0.0f);

  const int64_t gate_stride =
      p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : static_cast<int64_t>(I) * p.gate_row_bytes;
  const int64_t up_stride =
      p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : static_cast<int64_t>(I) * p.up_row_bytes;
  const int64_t down_stride = static_cast<int64_t>(H) * p.down_row_bytes;
  const int64_t gate_tile_bytes = static_cast<int64_t>(H / 16) * (I / 16) * gate_tw * 4;
  const int64_t down_tile_bytes = static_cast<int64_t>(I / 16) * (H / 16) * down_tw * 4;

  const dim3 deq_grid(static_cast<unsigned int>(((I / 16) * (H / 16) + 7) / 8), static_cast<unsigned int>(num_active));

  auto run_grouped_gemm = [&](int slot, int M_dim, int K_dim, GemmT* B_buf, GemmT* C_buf) -> Status {
    const size_t base_off = static_cast<size_t>(slot) * 3 * kMaxSm90Experts;
    const void** hA = const_cast<const void**>(st.h_ptrs + base_off);
    const void** hB = const_cast<const void**>(st.h_ptrs + base_off + kMaxSm90Experts);
    void** hC = st.h_ptrs + base_off + 2 * kMaxSm90Experts;
    for (int i = 0; i < num_active; ++i) {
      const int st_r = active_start[i];
      m_arr[i] = M_dim;
      n_arr[i] = active_count[i];
      k_arr[i] = K_dim;
      lda[i] = K_dim;
      ldb[i] = K_dim;
      ldc[i] = M_dim;
      hA[i] = d_w + static_cast<int64_t>(i) * M_dim * K_dim;
      hB[i] = B_buf + static_cast<int64_t>(st_r) * K_dim;
      hC[i] = C_buf + static_cast<int64_t>(st_r) * M_dim;
    }
    const void** dA = const_cast<const void**>(d_ptrs + base_off);
    const void** dB = const_cast<const void**>(d_ptrs + base_off + kMaxSm90Experts);
    void** dC = d_ptrs + base_off + 2 * kMaxSm90Experts;
    CUDA_RETURN_IF_ERROR(
        cudaMemcpyAsync(dA, hA, static_cast<size_t>(num_active) * sizeof(void*), cudaMemcpyHostToDevice, stream));
    CUDA_RETURN_IF_ERROR(
        cudaMemcpyAsync(dB, hB, static_cast<size_t>(num_active) * sizeof(void*), cudaMemcpyHostToDevice, stream));
    CUDA_RETURN_IF_ERROR(
        cudaMemcpyAsync(dC, hC, static_cast<size_t>(num_active) * sizeof(void*), cudaMemcpyHostToDevice, stream));
    CUBLAS_RETURN_IF_ERROR(cublasGemmGroupedBatchedEx(
        st.cublas, transa.data(), transb.data(), m_arr.data(), n_arr.data(), k_arr.data(), alpha.data(),
        dA, kGemmDtype, lda.data(), dB, kGemmDtype, ldb.data(), beta.data(), dC, kGemmDtype, ldc.data(),
        num_active, group_sz.data(), CUBLAS_COMPUTE_32F));
    return Status::OK();
  };

  // 2. FC1 gate: Dequant gate -> Gather+Rotate X (g_suh) -> Grouped GEMM -> d_yg.
  DequantMoETrellisPureKernel<GemmT, kIsCptc><<<deq_grid, 256, 0, stream>>>(
      gate_bank, gate_stride, d_active, gate_rate, gate_tw, I, H, d_w);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  if constexpr (kIsCptc) {
    const unsigned int g_grid = static_cast<unsigned int>((total_routes * (H / 128) + 7) / 8);
    GatherRotateMoEInputBf16Kernel<CudaT><<<g_grid, 256, 0, stream>>>(
        input, gate_bank, gate_stride, gate_tile_bytes, sorted_routes, d_r2e, total_routes, p.k, H, d_x);
  } else {
    const size_t row_smem = static_cast<size_t>(H) * sizeof(float);
    GatherRotateMoEInputFp16Kernel<CudaT><<<static_cast<unsigned int>(total_routes), 256, row_smem, stream>>>(
        input, gate_bank, gate_stride, gate_tile_bytes, sorted_routes, d_r2e, total_routes, p.k, H, d_x, d_gate_unsh);
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  ORT_RETURN_IF_ERROR(run_grouped_gemm(0, I, H, d_x, d_yg));

  // 3. FC1 up: Dequant up -> Gather+Rotate X (u_suh) -> Grouped GEMM -> d_yu.
  DequantMoETrellisPureKernel<GemmT, kIsCptc><<<deq_grid, 256, 0, stream>>>(
      up_bank, up_stride, d_active, gate_rate, gate_tw, I, H, d_w);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  if constexpr (kIsCptc) {
    const unsigned int g_grid = static_cast<unsigned int>((total_routes * (H / 128) + 7) / 8);
    GatherRotateMoEInputBf16Kernel<CudaT><<<g_grid, 256, 0, stream>>>(
        input, up_bank, up_stride, gate_tile_bytes, sorted_routes, d_r2e, total_routes, p.k, H, d_x);
  } else {
    const size_t row_smem = static_cast<size_t>(H) * sizeof(float);
    GatherRotateMoEInputFp16Kernel<CudaT><<<static_cast<unsigned int>(total_routes), 256, row_smem, stream>>>(
        input, up_bank, up_stride, gate_tile_bytes, sorted_routes, d_r2e, total_routes, p.k, H, d_x, d_up_unsh);
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  ORT_RETURN_IF_ERROR(run_grouped_gemm(1, I, H, d_x, d_yu));

  // 4. Fused FC1 post-Hadamard + svh + SwiGLU/SiTU + FC2 d_suh + H128 -> d_yg (reused as X_fc2_rot [total_routes, I]).
  const size_t swiglu_smem = kUseRowShift ? (static_cast<size_t>(I) * sizeof(float)) : size_t{0};
  FusedSwiGluAndRotateFc2Kernel<CudaT, GemmT, kUseRowShift>
      <<<static_cast<unsigned int>(total_routes), 256, swiglu_smem, stream>>>(
          d_yg, d_yu, gate_bank, up_bank, down_bank, gate_stride, up_stride, down_stride,
          gate_tile_bytes, down_tile_bytes, p.gate_up_scales, d_r2e, d_gate_unsh, d_up_unsh,
          total_routes, H, I, p.situ_activation, p.situ_beta, p.situ_linear_beta, d_yg, d_fc2_unsh);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  // 5. FC2 down: Dequant down -> Grouped GEMM (B=d_yg [total_routes, I], C=d_x [total_routes, H]) -> PostHadamardFc2.
  DequantMoETrellisPureKernel<GemmT, kIsCptc><<<deq_grid, 256, 0, stream>>>(
      down_bank, down_stride, d_active, down_rate, down_tw, H, I, d_w);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  ORT_RETURN_IF_ERROR(run_grouped_gemm(2, H, I, d_yg, d_x));

  const unsigned int post_grid = static_cast<unsigned int>((total_routes * (H / 128) + 7) / 8);
  PostHadamardFc2Kernel<CudaT, GemmT, kUseRowShift><<<post_grid, 256, 0, stream>>>(
      d_x, down_bank, down_stride, down_tile_bytes, p.down_scales, sorted_routes, d_r2e, d_fc2_unsh,
      total_routes, H, I, fc2_out);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  handled = true;
  return Status::OK();
}
#else
template <typename CudaT, bool kIsCptc>
Status TryLaunchMoEPackedTrellisSm90GroupedPrefill(
    cudaStream_t /*stream*/,
    const CudaT* /*input*/,
    const uint8_t* /*gate_bank*/,
    const uint8_t* /*up_bank*/,
    const uint8_t* /*down_bank*/,
    const int* /*sorted_routes*/,
    const MoEPackedTile* /*tiles*/,
    const int* /*d_num_tiles*/,
    const MoEPackedParams& /*p*/,
    CudaT* /*fc2_out*/,
    bool& handled) {
  handled = false;
  return Status::OK();
}
#endif  // ORT_MOE_TRELLIS_SM90_HAS_GROUPED_GEMM

}  // namespace moe_trellis_sm90
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
