// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Native EXL3 (exllamav3 "mul1" trellis) experts for MoEPacked. A CTA computes 128 outputs of one expert tile: the
// routes' activations are rotated (suh, 128-point Hadamard) into shared memory in m16n8k16 B-fragment order, eight
// warps each decode one 16-output tile column and two k-splits share the inputs; the epilogue applies the output
// Hadamard and svh. Routes go eight at a time, so tiles of any route count work.

#include "contrib_ops/cuda/moe/moe_packed_trellis.h"
#include "contrib_ops/cuda/moe/moe_packed_trellis_sm90_prefill.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <type_traits>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "contrib_ops/cuda/quantization/trellis/exl3_codebook.cuh"
#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"
#include "core/providers/cuda/shared_inc/cuda_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

constexpr int kExl3Warps = 16;  // 8 output tiles x 2 k-splits
constexpr int kExl3Threads = kExl3Warps * 32;
constexpr int kExl3Routes = 8;  // routes per pass: the n8 of m16n8k16
constexpr float kInvSqrt128 = trellis::kInvSqrt128;

__device__ __forceinline__ void Exl3Mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();  // m16n8k16 needs sm_80; MoEPacked rejects EXL3 experts on older devices.
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void Exl3MmaF16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

template <typename T>
__device__ __forceinline__ T Exl3FromF32(float v);
template <>
__device__ __forceinline__ half Exl3FromF32<half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 Exl3FromF32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T>
__device__ __forceinline__ float Exl3ToF32(T v) { return trellis::ToFloat32<T>(v); }

template <typename CudaT>
__device__ __forceinline__ float Exl3RoundTrip(float v) { return Exl3ToF32<CudaT>(Exl3FromF32<CudaT>(v)); }

template <const uint8_t* MoEPackedSlotWeights::* Weight>
__device__ __forceinline__ const uint8_t* Exl3Slab(const MoEPackedParams& p, const uint8_t* bank,
                                                   const uint8_t* const* ptrs, int expert, int64_t expert_bytes) {
  if (ptrs != nullptr) return ptrs[expert];
  if (p.borrowed_weights != nullptr && expert >= p.native_slots) {
    return p.borrowed_weights[expert - p.native_slots].*Weight;
  }
  return bank + static_cast<int64_t>(expert) * expert_bytes;
}

template <int B>
__host__ __device__ __forceinline__ int64_t Exl3TileBytes(int k, int n) {
  return static_cast<int64_t>(k / 16) * (n / 16) * trellis::RateTraits<B>::kTileWords * 4;
}

// The rows' activations times suh, rotated per 128-block and scaled by a power of two per (row, block) into fp16
// B fragments: k-tile kt, route m at halves [(kt * 8 + m) * 16, +16) in BFragmentHalfIndex order. s_inv gets the inverse scales.
template <typename T>
__device__ __forceinline__ void Exl3Stage(const T* __restrict__ src, const int* s_row, int cnt, int k,
                                          const uint8_t* __restrict__ suh, half* s_b, float* s_inv) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nblk = k >> 7;
  const int active_tasks = cnt * nblk;
  for (int task = warp; task < active_tasks; task += kExl3Warps) {
    const int m = task / nblk;
    const int b = task - m * nblk;
    const T* x = src + static_cast<int64_t>(s_row[m]) * k + b * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = lane + 32 * j;
      v[j] = Exl3ToF32<T>(x[i]) *
             gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(suh + 2 * (b * 128 + i)));
    }
    trellis::Hadamard128Warp(v, lane);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] *= kInvSqrt128;
      mx = fmaxf(mx, fabsf(v[j]));
    }
    mx = trellis::WarpMax(mx);
    int e = 0;
    if (mx > 0.f && isfinite(mx)) {
      int ex = 0;
      frexpf(mx, &ex);
      e = min(max(15 - ex, -100), 100);  // the block's largest magnitude lands in [2^14, 2^15)
    }
    const float scale = ldexpf(1.f, e);
    const float inv = ldexpf(1.f, -e);
    if (lane == 0) s_inv[m * nblk + b] = inv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kk = b * 128 + lane + 32 * j;
      s_b[((kk >> 4) * kExl3Routes + m) * 16 + trellis::BFragmentHalfIndex(kk & 15)] = __float2half_rn(v[j] * scale);
    }
  }
  const half hz = __ushort_as_half(0);
  for (int task = active_tasks + warp; task < kExl3Routes * nblk; task += kExl3Warps) {
    const int m = task / nblk;
    const int b = task - m * nblk;
    if (lane == 0) s_inv[m * nblk + b] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kk = b * 128 + lane + 32 * j;
      s_b[((kk >> 4) * kExl3Routes + m) * 16 + trellis::BFragmentHalfIndex(kk & 15)] = hz;
    }
  }
}

// One warp's 16 outputs (tile column ntg) over its k-split, native 1x EXL3 weights times the staged inputs.
// acc[0], acc[1]: output 16 ntg + lane / 4, routes 2 q, 2 q + 1; acc[2], acc[3]: the output 8 rows below.
// kPrefetch loads the next 128-block's code words while this block decodes (8 tiles of loads in flight per warp); it
// doubles the registers, so it pays only for long K (the gate/up pass), not where it halves the CTAs per SM.
template <int B, bool kPrefetch>
__device__ __forceinline__ void Exl3Accumulate(const uint8_t* __restrict__ codes, int k, int n, int ntg,
                                               const half* s_b, const float* s_inv, float (&acc)[4]) {
  constexpr int kNw = trellis::RateTraits<B>::kTileWords;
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
  uint32_t w[8][kLoadWords];
  const auto load_block = [&](int b) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const uint8_t* tw = codes + (static_cast<int64_t>(b * 8 + d) * n_tiles + ntg) * kNw * sizeof(uint32_t);
      trellis::LoadLaneWordsUnaligned<B>(tw, meta, w[d]);
    }
  };
#pragma unroll
  for (int e = 0; e < 4; ++e) acc[e] = 0.f;
  if constexpr (kPrefetch) {
    if (b_begin < b_end) load_block(b_begin);
  }
  for (int b = b_begin; b < b_end; ++b) {
    if constexpr (!kPrefetch) load_block(b);
    uint32_t cur[8][kLoadWords];
#pragma unroll
    for (int d = 0; d < 8; ++d)
#pragma unroll
      for (int x = 0; x < kLoadWords; ++x) cur[d][x] = w[d][x];
    if constexpr (kPrefetch) {
      if (b + 1 < b_end) load_block(b + 1);
    }
    float g[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      uint32_t af[4];
      trellis::DecodeMul1FromWords<B>(cur[d], meta, af);
      const uint2 bb = xb[(b * 8 + d) * 32 + lane];
      Exl3Mma(g, af, bb.x, bb.y);
    }
    const float s0 = s_inv[(2 * q) * nblk + b];
    const float s1 = s_inv[(2 * q + 1) * nblk + b];
    acc[0] = fmaf(g[0], s0, acc[0]);
    acc[1] = fmaf(g[1], s1, acc[1]);
    acc[2] = fmaf(g[2], s0, acc[2]);
    acc[3] = fmaf(g[3], s1, acc[3]);
  }
}

// Lightweight 1-tile pipelined EXL3 decode accumulator (2 CTAs/SM with zero spills, matching CPTC decode occupancy).
template <int B>
__device__ __forceinline__ void Exl3AccumulatePipe(const uint8_t* __restrict__ codes, int k, int n, int ntg,
                                                   const half* s_b, const float* s_inv, float (&acc)[4]) {
  constexpr int kNw = trellis::RateTraits<B>::kTileWords;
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

  auto load_tile = [&](int b, int d, uint32_t (&w)[kLoadWords]) {
    const uint8_t* tw = codes + (static_cast<int64_t>(b * 8 + d) * n_tiles + ntg) * kNw * sizeof(uint32_t);
    trellis::LoadLaneWordsUnaligned<B>(tw, meta, w);
  };

  for (int b = b_begin; b < b_end; ++b) {
    float g[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t w[kLoadWords];
    load_tile(b, 0, w);
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      uint32_t nw[kLoadWords];
      if (d + 1 < 8) load_tile(b, d + 1, nw);
      uint32_t af[4];
      trellis::DecodeMul1FromWords<B>(w, meta, af);
      const uint2 bb = xb[(b * 8 + d) * 32 + lane];
      Exl3Mma(g, af, bb.x, bb.y);
      if (d + 1 < 8) {
#pragma unroll
        for (int x = 0; x < kLoadWords; ++x) w[x] = nw[x];
      }
    }
    const float s0 = s_inv[(2 * q) * nblk + b];
    const float s1 = s_inv[(2 * q + 1) * nblk + b];
    acc[0] = fmaf(g[0], s0, acc[0]);
    acc[1] = fmaf(g[1], s1, acc[1]);
    acc[2] = fmaf(g[2], s0, acc[2]);
    acc[3] = fmaf(g[3], s1, acc[3]);
  }
}

// red: [k-split][route][128 outputs]
__device__ __forceinline__ void Exl3StorePartial(float* red, const float (&acc)[4]) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int o = (warp & 7) * 16 + (lane >> 2);
  const int t0 = (warp >> 3) * kExl3Routes + 2 * (lane & 3);
  red[t0 * 128 + o] = acc[0];
  red[(t0 + 1) * 128 + o] = acc[1];
  red[t0 * 128 + o + 8] = acc[2];
  red[(t0 + 1) * 128 + o + 8] = acc[3];
}

// Route m's 128 sums (both k-splits), output Hadamard, normalization and svh. Lane l: l + 32 j.
__device__ __forceinline__ void Exl3Finish(const float* red, int m, const uint8_t* __restrict__ svh, float (&v)[4]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int o = lane + 32 * j;
    v[j] = red[m * 128 + o] + red[(kExl3Routes + m) * 128 + o];
  }
  trellis::Hadamard128Warp(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] *= 0.25f * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(svh + 2 * (lane + 32 * j)));
}

template <typename CudaT>
__device__ __forceinline__ CudaT Exl3EvalGatedFromRoundedG(float g_val, float u_scaled, const MoEPackedParams& p) {
  const float u_val = Exl3RoundTrip<CudaT>(u_scaled);
  if (p.situ_activation) {
    const float sig = 1.0f / (1.0f + expf(-g_val));
    const float g_act = (p.situ_beta * tanhf(g_val / p.situ_beta)) * sig;
    const float u_act = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tanhf(u_val / p.situ_linear_beta)) : u_val;
    return Exl3FromF32<CudaT>(g_act * u_act);
  }
  return Exl3FromF32<CudaT>(u_val * (g_val / (1.0f + expf(-g_val))));
}

template <typename CudaT>
__device__ __forceinline__ CudaT Exl3Fc1Activation(float g_raw, float u_raw, const MoEPackedParams& p) {
  return Exl3EvalGatedFromRoundedG<CudaT>(Exl3RoundTrip<CudaT>(g_raw), u_raw, p);
}

__host__ __device__ __forceinline__ size_t Exl3StageBytes(int k) {
  const size_t stage_bytes =
      static_cast<size_t>(k) * kExl3Routes * sizeof(half) + static_cast<size_t>(kExl3Routes) * (k / 128) * sizeof(float);
  const size_t red_bytes = 2 * kExl3Routes * 128 * sizeof(float);
  return stage_bytes > red_bytes ? stage_bytes : red_bytes;
}

template <typename CudaT, int B>
__global__ __launch_bounds__(kExl3Threads) void MoEPackedExl3Fc1Kernel(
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
  extern __shared__ __align__(16) unsigned char exl3_smem[];
  __shared__ int s_route[kExl3Routes];
  __shared__ int s_row[kExl3Routes];
  const int k = p.hidden_size;
  const int n = p.inter_size;
  half* s_b = reinterpret_cast<half*>(exl3_smem);
  float* s_inv = reinterpret_cast<float*>(exl3_smem + static_cast<size_t>(k) * kExl3Routes * sizeof(half));
  float* s_red = reinterpret_cast<float*>(exl3_smem);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const int64_t gate_stride =
      p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : static_cast<int64_t>(n) * p.gate_row_bytes;
  const int64_t up_stride =
      p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : static_cast<int64_t>(n) * p.up_row_bytes;
  const uint8_t* g_slab = Exl3Slab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, gate_stride);
  const uint8_t* u_slab = Exl3Slab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, up_stride);
  const int64_t tile_bytes = Exl3TileBytes<B>(k, n);
  const uint8_t* g_suh = g_slab + tile_bytes;
  const uint8_t* u_suh = u_slab + tile_bytes;
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const uint8_t* g_svh = g_suh + 2 * (k + o0);
  const uint8_t* u_svh = u_suh + 2 * (k + o0);
  const float gu_sc = p.gate_up_scales != nullptr ? __ldg(p.gate_up_scales + expert) : 1.0f;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = static_cast<int>(blockIdx.x) * 8 + (warp & 7);

  for (int c0 = 0; c0 < tile.count; c0 += kExl3Routes) {
    const int cnt = min(kExl3Routes, tile.count - c0);
    if (threadIdx.x < kExl3Routes) {
      const int r = static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
      s_route[threadIdx.x] = r;
      s_row[threadIdx.x] = r / p.k;
    }
    __syncthreads();
    float acc[4];
    Exl3Stage<CudaT>(input, s_row, cnt, k, g_suh, s_b, s_inv);
    __syncthreads();
    Exl3Accumulate<B, true>(g_slab, k, n, ntg, s_b, s_inv, acc);
    __syncthreads();
    Exl3StorePartial(s_red, acc);
    __syncthreads();
    if (warp < cnt) {
      float gv[4];
      Exl3Finish(s_red, warp, g_svh, gv);
      CudaT* dst = fc1_out + static_cast<int64_t>(s_route[warp]) * n + o0;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = Exl3FromF32<CudaT>(gv[j] * gu_sc);
    }
    __syncthreads();
    Exl3Stage<CudaT>(input, s_row, cnt, k, u_suh, s_b, s_inv);
    __syncthreads();
    Exl3Accumulate<B, true>(u_slab, k, n, ntg, s_b, s_inv, acc);
    __syncthreads();
    Exl3StorePartial(s_red, acc);
    __syncthreads();
    if (warp < cnt) {
      float uv[4];
      Exl3Finish(s_red, warp, u_svh, uv);
      CudaT* dst = fc1_out + static_cast<int64_t>(s_route[warp]) * n + o0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g_val = Exl3ToF32<CudaT>(dst[lane + 32 * j]);
        dst[lane + 32 * j] = Exl3EvalGatedFromRoundedG<CudaT>(g_val, uv[j] * gu_sc, p);
      }
    }
    __syncthreads();
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

template <typename CudaT, int B>
__global__ __launch_bounds__(kExl3Threads, 2) void MoEPackedExl3Fc1SplitKernel(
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
  extern __shared__ __align__(16) unsigned char exl3_smem[];
  __shared__ int s_route[kExl3Routes];
  __shared__ int s_row[kExl3Routes];
  const int proj = static_cast<int>(blockIdx.z);
  const int k = p.hidden_size;
  const int n = p.inter_size;
  half* s_b = reinterpret_cast<half*>(exl3_smem);
  float* s_inv = reinterpret_cast<float*>(exl3_smem + static_cast<size_t>(k) * kExl3Routes * sizeof(half));
  float* s_red = reinterpret_cast<float*>(exl3_smem);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const int64_t stride =
      proj == 0 ? (p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : static_cast<int64_t>(n) * p.gate_row_bytes)
                : (p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : static_cast<int64_t>(n) * p.up_row_bytes);
  const uint8_t* slab = proj == 0 ? Exl3Slab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, stride)
                                  : Exl3Slab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, stride);
  const int64_t tile_bytes = Exl3TileBytes<B>(k, n);
  const uint8_t* suh = slab + tile_bytes;
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const uint8_t* svh = suh + 2 * (k + o0);
  const float gu_sc = p.gate_up_scales != nullptr ? __ldg(p.gate_up_scales + expert) : 1.0f;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = static_cast<int>(blockIdx.x) * 8 + (warp & 7);
  CudaT* out_base = (proj == 0) ? fc1_out : up_scratch;

  for (int c0 = 0; c0 < tile.count; c0 += kExl3Routes) {
    const int cnt = min(kExl3Routes, tile.count - c0);
    if (threadIdx.x < kExl3Routes) {
      const int r = static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
      s_route[threadIdx.x] = r;
      s_row[threadIdx.x] = r / p.k;
    }
    __syncthreads();
    float acc[4];
    Exl3Stage<CudaT>(input, s_row, cnt, k, suh, s_b, s_inv);
    __syncthreads();
    Exl3AccumulatePipe<B>(slab, k, n, ntg, s_b, s_inv, acc);
    __syncthreads();
    Exl3StorePartial(s_red, acc);
    __syncthreads();
    if (warp < cnt) {
      float v[4];
      Exl3Finish(s_red, warp, svh, v);
      const int64_t out_stride = (proj == 0) ? static_cast<int64_t>(n) : static_cast<int64_t>(p.hidden_size);
      CudaT* dst = out_base + static_cast<int64_t>(s_route[warp]) * out_stride + o0;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = Exl3FromF32<CudaT>(v[j] * gu_sc);
    }
    __syncthreads();
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedExl3SwiGLUKernel(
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
      const float g_val = Exl3ToF32<CudaT>(fc1_out[g_idx]);
      const float u_val = Exl3ToF32<CudaT>(up_scratch[u_idx]);
      fc1_out[g_idx] = Exl3EvalGatedFromRoundedG<CudaT>(g_val, u_val, p);
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

template <typename CudaT, int B>
__global__ __launch_bounds__(kExl3Threads) void MoEPackedExl3Fc2Kernel(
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
  extern __shared__ __align__(16) unsigned char exl3_smem[];
  __shared__ int s_route[kExl3Routes];
  const int k = p.inter_size;
  const int n = p.hidden_size;
  half* s_b = reinterpret_cast<half*>(exl3_smem);
  float* s_inv = reinterpret_cast<float*>(exl3_smem + static_cast<size_t>(k) * kExl3Routes * sizeof(half));
  float* s_red = reinterpret_cast<float*>(exl3_smem);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const uint8_t* d_slab = Exl3Slab<&MoEPackedSlotWeights::down>(
      p, down_bank, down_ptrs, expert, static_cast<int64_t>(n) * p.down_row_bytes);
  const uint8_t* d_suh = d_slab + Exl3TileBytes<B>(k, n);
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const uint8_t* d_svh = d_suh + 2 * (k + o0);
  const float down_sc = p.down_scales != nullptr ? __ldg(p.down_scales + expert) : 1.0f;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = static_cast<int>(blockIdx.x) * 8 + (warp & 7);

  for (int c0 = 0; c0 < tile.count; c0 += kExl3Routes) {
    const int cnt = min(kExl3Routes, tile.count - c0);
    if (threadIdx.x < kExl3Routes) {
      s_route[threadIdx.x] =
          static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
    }
    __syncthreads();
    float acc[4];
    Exl3Stage<CudaT>(fc1_out, s_route, cnt, k, d_suh, s_b, s_inv);
    __syncthreads();
    Exl3Accumulate<B, false>(d_slab, k, n, ntg, s_b, s_inv, acc);
    __syncthreads();
    Exl3StorePartial(s_red, acc);
    __syncthreads();
    if (warp < cnt) {
      float v[4];
      Exl3Finish(s_red, warp, d_svh, v);
      CudaT* dst = fc2_out + static_cast<int64_t>(s_route[warp]) * n + o0;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = Exl3FromF32<CudaT>(v[j] * down_sc);
    }
    __syncthreads();
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

// ---- SM90 Fast Decode Kernels (8 warps / 256 threads, <= 64 regs -> 4 CTAs/SM, coalesced tile loads) ----

template <typename T>
__device__ __forceinline__ void Exl3StageSlice8W(const T* __restrict__ src, const int* s_row, int cnt, int k,
                                                 int b_begin, int nblk_slice, const uint8_t* __restrict__ suh,
                                                 half* s_b, float* s_inv) {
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
      v[j] = Exl3ToF32<T>(x[i]) * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(suh + 2 * (b * 128 + i)));
    }
    trellis::Hadamard128Warp(v, lane);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] *= kInvSqrt128;
      mx = fmaxf(mx, fabsf(v[j]));
    }
    mx = trellis::WarpMax(mx);
    int e = 0;
    if (mx > 0.f && isfinite(mx)) {
      int ex = 0;
      frexpf(mx, &ex);
      e = min(max(15 - ex, -100), 100);
    }
    const float scale = ldexpf(1.f, e);
    const float inv = ldexpf(1.f, -e);
    if (lane == 0) s_inv[m * nblk_slice + lb] = inv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kk = lb * 128 + lane + 32 * j;
      s_b[((kk >> 4) * kExl3Routes + m) * 16 + trellis::BFragmentHalfIndex(kk & 15)] = __float2half_rn(v[j] * scale);
    }
  }
  const half hz = __ushort_as_half(0);
  for (int task = active_tasks + warp; task < kExl3Routes * nblk_slice; task += 8) {
    const int m = task / nblk_slice;
    const int lb = task - m * nblk_slice;
    if (lane == 0) s_inv[m * nblk_slice + lb] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kk = lb * 128 + lane + 32 * j;
      s_b[((kk >> 4) * kExl3Routes + m) * 16 + trellis::BFragmentHalfIndex(kk & 15)] = hz;
    }
  }
}

template <int B>
__device__ __forceinline__ void Exl3AccumSlice8W(const uint8_t* __restrict__ codes, int n, int ntg, int b_begin,
                                                 int nblk_slice, const half* s_b, const float* s_inv,
                                                 float (&acc)[4]) {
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
      for (int lb = 0; lb < nblk_slice; ++lb) {
        const int b = b_begin + lb;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const uint32_t* tw = codes_u32 + (static_cast<int64_t>(b * 8 + d) * n_tiles + ntg) * kTileWords;
          raw[d] = (lane < kTileWords) ? __ldg(tw + lane) : 0u;
        }
        float g[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          uint32_t w[kLoadWords];
          trellis::ExtractWordsFromSingleReg<B>(raw[d], meta, w);
          uint32_t af[4];
          trellis::DecodeMul1FromWords<B>(w, meta, af);
          const uint2 bb = xb[(lb * 8 + d) * 32 + lane];
          Exl3Mma(g, af, bb.x, bb.y);
        }
        const float s0 = s_inv[(2 * q) * nblk_slice + lb];
        const float s1 = s_inv[(2 * q + 1) * nblk_slice + lb];
        acc[0] = fmaf(g[0], s0, acc[0]);
        acc[1] = fmaf(g[1], s1, acc[1]);
        acc[2] = fmaf(g[2], s0, acc[2]);
        acc[3] = fmaf(g[3], s1, acc[3]);
      }
      return;
    }
  }

  for (int lb = 0; lb < nblk_slice; ++lb) {
    const int b = b_begin + lb;
    float g[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const uint8_t* tw = codes + (static_cast<int64_t>(b * 8 + d) * n_tiles + ntg) * kTileBytes;
      uint32_t w[kLoadWords];
      if (aligned4) {
        trellis::LoadLaneWordsAligned<B>(reinterpret_cast<const uint32_t*>(tw), meta, w);
      } else {
        trellis::LoadLaneWordsUnaligned<B>(tw, meta, w);
      }
      uint32_t af[4];
      trellis::DecodeMul1FromWords<B>(w, meta, af);
      const uint2 bb = xb[(lb * 8 + d) * 32 + lane];
      Exl3Mma(g, af, bb.x, bb.y);
    }
    const float s0 = s_inv[(2 * q) * nblk_slice + lb];
    const float s1 = s_inv[(2 * q + 1) * nblk_slice + lb];
    acc[0] = fmaf(g[0], s0, acc[0]);
    acc[1] = fmaf(g[1], s1, acc[1]);
    acc[2] = fmaf(g[2], s0, acc[2]);
    acc[3] = fmaf(g[3], s1, acc[3]);
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
// Empty pre-SM90 body; nvcc rejects __cluster_dims__ there. The parameter list must match the SM90 definition exactly,
// including __restrict__: nvcc emits host stubs for every target architecture, and MSVC rejects stubs whose parameter
// types differ (C2912).
template <typename CudaT, int B>
__global__ void MoEPackedExl3Fc1Cluster4Kernel(const CudaT* __restrict__, const uint8_t* __restrict__,
                                               const uint8_t* __restrict__, const uint8_t* const* __restrict__,
                                               const uint8_t* const* __restrict__, const int* __restrict__,
                                               const MoEPackedTile* __restrict__, const int* __restrict__,
                                               MoEPackedParams, CudaT* __restrict__) {}
#else
template <typename CudaT, int B>
__global__ void __launch_bounds__(256, 4) __cluster_dims__(4, 1, 1) MoEPackedExl3Fc1Cluster4Kernel(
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
  const int rank = static_cast<int>(cluster.block_rank());
  const int ch_blk = static_cast<int>(blockIdx.x) >> 2;

  extern __shared__ __align__(16) unsigned char dyn_smem[];
  __shared__ int s_route[kExl3Routes];
  __shared__ int s_row[kExl3Routes];
  __shared__ float s_part[2 * kExl3Routes * 128];

  const int k = p.hidden_size;
  const int n = p.inter_size;
  const int nblk_slice = (k >> 7) >> 2;
  const int b_begin = rank * nblk_slice;
  half* s_b = reinterpret_cast<half*>(dyn_smem);
  float* s_inv = reinterpret_cast<float*>(dyn_smem + static_cast<size_t>(nblk_slice) * 128 * kExl3Routes * sizeof(half));

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const int64_t gate_stride =
      p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : static_cast<int64_t>(n) * p.gate_row_bytes;
  const int64_t up_stride =
      p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : static_cast<int64_t>(n) * p.up_row_bytes;
  const uint8_t* g_slab = Exl3Slab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, gate_stride);
  const uint8_t* u_slab = Exl3Slab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, up_stride);
  const int64_t tile_bytes = Exl3TileBytes<B>(k, n);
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

  for (int c0 = 0; c0 < tile.count; c0 += kExl3Routes) {
    const int cnt = min(kExl3Routes, tile.count - c0);
    if (threadIdx.x < kExl3Routes) {
      const int r = static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
      s_route[threadIdx.x] = r;
      s_row[threadIdx.x] = r / p.k;
    }
    __syncthreads();

    float acc[4];
    Exl3StageSlice8W<CudaT>(input, s_row, cnt, k, b_begin, nblk_slice, g_suh, s_b, s_inv);
    __syncthreads();
    Exl3AccumSlice8W<B>(g_slab, n, ntg, b_begin, nblk_slice, s_b, s_inv, acc);
    s_part[t0 * 128 + o_local] = acc[0];
    s_part[(t0 + 1) * 128 + o_local] = acc[1];
    s_part[t0 * 128 + o_local + 8] = acc[2];
    s_part[(t0 + 1) * 128 + o_local + 8] = acc[3];
    __syncthreads();

    Exl3StageSlice8W<CudaT>(input, s_row, cnt, k, b_begin, nblk_slice, u_suh, s_b, s_inv);
    __syncthreads();
    Exl3AccumSlice8W<B>(u_slab, n, ntg, b_begin, nblk_slice, s_b, s_inv, acc);
    s_part[1024 + t0 * 128 + o_local] = acc[0];
    s_part[1024 + (t0 + 1) * 128 + o_local] = acc[1];
    s_part[1024 + t0 * 128 + o_local + 8] = acc[2];
    s_part[1024 + (t0 + 1) * 128 + o_local + 8] = acc[3];

    cluster.sync();

    if (warp < 2) {
      const int m = rank + warp * 4;
      if (m < cnt) {
        float gv[4] = {0.f, 0.f, 0.f, 0.f};
        float uv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int rk = 0; rk < 4; ++rk) {
          const float* rem = cluster.map_shared_rank(s_part, rk);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int o = lane + 32 * j;
            gv[j] += rem[m * 128 + o];
            uv[j] += rem[1024 + m * 128 + o];
          }
        }
        trellis::Hadamard128Warp(gv, lane);
        trellis::Hadamard128Warp(uv, lane);
        CudaT* dst = fc1_out + static_cast<int64_t>(s_route[m]) * n + o0;
        const float sc = 0.25f * kInvSqrt128 * gu_sc;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = lane + 32 * j;
          const float g_val = Exl3RoundTrip<CudaT>(gv[j] * sc * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(g_svh + 2 * col)));
          const float u_scaled = uv[j] * sc * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(u_svh + 2 * col));
          dst[col] = Exl3EvalGatedFromRoundedG<CudaT>(g_val, u_scaled, p);
        }
      }
    }
    cluster.sync();
  }
  asm volatile("griddepcontrol.launch_dependents;\n");
}
#endif

template <typename CudaT, int B>
__global__ void __launch_bounds__(256, 4) MoEPackedExl3Fc2FastKernel(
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
  __shared__ int s_route[kExl3Routes];

  const int k = p.inter_size;
  const int n = p.hidden_size;
  const int nblk = k >> 7;
  half* s_b = reinterpret_cast<half*>(dyn_smem);
  float* s_inv = reinterpret_cast<float*>(dyn_smem + static_cast<size_t>(k) * kExl3Routes * sizeof(half));
  float* s_red = reinterpret_cast<float*>(dyn_smem);

  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const uint8_t* d_slab = Exl3Slab<&MoEPackedSlotWeights::down>(
      p, down_bank, down_ptrs, expert, static_cast<int64_t>(n) * p.down_row_bytes);
  const uint8_t* d_suh = d_slab + Exl3TileBytes<B>(k, n);
  const int o0 = static_cast<int>(blockIdx.x) * 128;
  const uint8_t* d_svh = d_suh + 2 * (k + o0);
  const float down_sc = p.down_scales != nullptr ? __ldg(p.down_scales + expert) : 1.0f;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ntg = static_cast<int>(blockIdx.x) * 8 + warp;
  const int o_local = warp * 16 + (lane >> 2);
  const int t0 = 2 * (lane & 3);

  for (int c0 = 0; c0 < tile.count; c0 += kExl3Routes) {
    const int cnt = min(kExl3Routes, tile.count - c0);
    if (threadIdx.x < kExl3Routes) {
      s_route[threadIdx.x] =
          static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
    }
    __syncthreads();
    float acc[4];
    Exl3StageSlice8W<CudaT>(fc1_out, s_route, cnt, k, 0, nblk, d_suh, s_b, s_inv);
    __syncthreads();
    Exl3AccumSlice8W<B>(d_slab, n, ntg, 0, nblk, s_b, s_inv, acc);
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
      const float sc = 0.25f * kInvSqrt128 * down_sc;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = lane + 32 * j;
        dst[col] = Exl3FromF32<CudaT>(v[j] * sc * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(d_svh + 2 * col)));
      }
    }
    __syncthreads();
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

// ---- 32-route chunked-K prefill kernels (8 warps / 256 threads, ~17 KB SMEM -> 2-3 CTAs/SM) ----
// Streams one 128-input block at a time for up to 32 routes (4 route groups of 8): each decoded 16x16 weight tile
// drives 4 m16n8k16 MMAs (4x fewer trellis loads/decodes than the 8-route decode kernel). On Ada SM89, accumulates
// each 128-input block in full-rate FP16-acc MMA (max |x_scaled| in [2, 4), worst-case 128-term sum <= 7072 << 65504,
// zero overflow) and flushes to FP32 once per 128-block. On Inkling-2-Mini experts (RTX 4090) this is 15% faster than
// FP32-acc at 1.3e-3 relative RMS from it (FP16 outputs); flushing every 64 / 32 terms costs 1.3% / 8% for 1.0e-3 / 0.9e-3.
constexpr int kExl3PrefillWarps = 8;
constexpr int kExl3PrefillThreads = kExl3PrefillWarps * 32;
constexpr int kExl3PrefillRoutes = 32;
constexpr int kExl3PrefillGroups = kExl3PrefillRoutes / 8;  // 4
constexpr int kExl3PrefillRedStride = 132;                  // 128 + 4 for conflict-free fragment stores

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
constexpr bool kExl3PrefillUseF16Acc = true;
constexpr int kExl3PrefillExpTarget = 2;  // max |x_scaled| in [2, 4) -> 128 * 13.8125 * 4 = 7072 << 65504
#else
constexpr bool kExl3PrefillUseF16Acc = false;
constexpr int kExl3PrefillExpTarget = 15;
#endif

template <int kGroups = kExl3PrefillGroups>
__device__ __forceinline__ void Exl3RotateAndPackBlock128(
    float (&v)[4], int m, half* s_b, float* s_inv) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  trellis::Hadamard128Warp(v, lane);
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] *= kInvSqrt128;
    mx = fmaxf(mx, fabsf(v[j]));
  }
  mx = trellis::WarpMax(mx);
  int e = 0;
  if (mx > 0.f && isfinite(mx)) {
    int ex = 0;
    frexpf(mx, &ex);
    e = min(max(kExl3PrefillExpTarget - ex, -100), 100);
  }
  const float scale = ldexpf(1.f, e);
  const float inv = ldexpf(1.f, -e);
  if (lane == 0) s_inv[m] = inv;
  const int r = m >> 3;
  const int rm = m & 7;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int kk = lane + 32 * j;
    const int d = kk >> 4;
    s_b[((d * kGroups + r) * 8 + rm) * 16 + trellis::BFragmentHalfIndex(kk & 15)] = __float2half_rn(v[j] * scale);
  }
}

template <int kGroups = kExl3PrefillGroups>
__device__ __forceinline__ void Exl3ZeroBlock128(int m, half* s_b, float* s_inv) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) s_inv[m] = 0.f;
  const int r = m >> 3;
  const int rm = m & 7;
  const half hz = __ushort_as_half(0);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int kk = lane + 32 * j;
    const int d = kk >> 4;
    s_b[((d * kGroups + r) * 8 + rm) * 16 + trellis::BFragmentHalfIndex(kk & 15)] = hz;
  }
}

template <int B>
__device__ __forceinline__ void Exl3DecodeTile16(
    const uint8_t* __restrict__ codes, int64_t tile_idx, const trellis::LaneBitMeta<B>& meta, uint32_t (&af)[4]) {
  constexpr int kNw = trellis::RateTraits<B>::kTileWords;
  const uint8_t* tw = codes + tile_idx * kNw * sizeof(uint32_t);
  uint32_t w[trellis::RateTraits<B>::kLoadWords];
  trellis::LoadLaneWordsUnaligned<B>(tw, meta, w);
  trellis::DecodeMul1FromWords<B>(w, meta, af);
}

template <int B, int kGroups = kExl3PrefillGroups>
__device__ __forceinline__ void Exl3AccumBlock32(
    const uint8_t* __restrict__ codes, int b, int n_tiles, int ntg,
    const trellis::LaneBitMeta<B>& plan, const half* s_b, const float* s_inv, int active_groups,
    float (&acc)[kGroups][4]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane & 3;
  const uint2* xb = reinterpret_cast<const uint2*>(s_b);
  if constexpr (kGroups > 8 && kExl3PrefillUseF16Acc) {
    // 128-route (16-group) paired 2-k-tile loop: keeps live FP16 accumulators to 2 regs so acc[16][4] stays
    // zero-spill at 2 CTAs/SM while halving trellis weight loads and decodes vs 64-route tiles.
    auto run_paired = [&](auto full_tag) {
      constexpr bool kFull = decltype(full_tag)::value;
#pragma unroll 1
      for (int d = 0; d < 8; d += 2) {
        uint32_t af0[4], af1[4];
        Exl3DecodeTile16<B>(codes, static_cast<int64_t>(b * 8 + d) * n_tiles + ntg, plan, af0);
        Exl3DecodeTile16<B>(codes, static_cast<int64_t>(b * 8 + d + 1) * n_tiles + ntg, plan, af1);
#pragma unroll
        for (int r = 0; r < kGroups; ++r) {
          if (kFull || r < active_groups) {
            uint32_t hacc[2] = {0u, 0u};
            const uint2 bb0 = xb[(d * kGroups + r) * 32 + lane];
            const uint2 bb1 = xb[((d + 1) * kGroups + r) * 32 + lane];
            Exl3MmaF16(hacc, af0, bb0.x, bb0.y);
            Exl3MmaF16(hacc, af1, bb1.x, bb1.y);
            const float s0 = s_inv[r * 8 + 2 * q];
            const float s1 = s_inv[r * 8 + 2 * q + 1];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[1]));
            acc[r][0] = fmaf(f0.x, s0, acc[r][0]);
            acc[r][1] = fmaf(f0.y, s1, acc[r][1]);
            acc[r][2] = fmaf(f1.x, s0, acc[r][2]);
            acc[r][3] = fmaf(f1.y, s1, acc[r][3]);
          }
        }
      }
    };
    if (active_groups == kGroups) {
      run_paired(std::true_type{});
    } else {
      run_paired(std::false_type{});
    }
    return;
  }
  uint32_t af[4];
  Exl3DecodeTile16<B>(codes, static_cast<int64_t>(b * 8) * n_tiles + ntg, plan, af);
  if constexpr (kExl3PrefillUseF16Acc) {
    uint32_t hacc[kGroups][2];
#pragma unroll
    for (int r = 0; r < kGroups; ++r) {
      hacc[r][0] = 0u;
      hacc[r][1] = 0u;
    }
#pragma unroll 1
    for (int d = 0; d < 8; ++d) {
      uint32_t an[4];
      if (d + 1 < 8) {
        Exl3DecodeTile16<B>(codes, static_cast<int64_t>(b * 8 + d + 1) * n_tiles + ntg, plan, an);
      }
#pragma unroll
      for (int r = 0; r < kGroups; ++r) {
        if (r < active_groups) {
          const uint2 bb = xb[(d * kGroups + r) * 32 + lane];
          Exl3MmaF16(hacc[r], af, bb.x, bb.y);
        }
      }
      if (d + 1 < 8) {
#pragma unroll
        for (int e = 0; e < 4; ++e) af[e] = an[e];
      }
    }
#pragma unroll
    for (int r = 0; r < kGroups; ++r) {
      if (r < active_groups) {
        const float s0 = s_inv[r * 8 + 2 * q];
        const float s1 = s_inv[r * 8 + 2 * q + 1];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][1]));
        acc[r][0] = fmaf(f0.x, s0, acc[r][0]);
        acc[r][1] = fmaf(f0.y, s1, acc[r][1]);
        acc[r][2] = fmaf(f1.x, s0, acc[r][2]);
        acc[r][3] = fmaf(f1.y, s1, acc[r][3]);
      }
    }
  } else {
    float g[kGroups][4];
#pragma unroll
    for (int r = 0; r < kGroups; ++r)
#pragma unroll
      for (int e = 0; e < 4; ++e) g[r][e] = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      uint32_t an[4];
      if (d + 1 < 8) {
        Exl3DecodeTile16<B>(codes, static_cast<int64_t>(b * 8 + d + 1) * n_tiles + ntg, plan, an);
      }
#pragma unroll
      for (int r = 0; r < kGroups; ++r) {
        if (r < active_groups) {
          const uint2 bb = xb[(d * kGroups + r) * 32 + lane];
          Exl3Mma(g[r], af, bb.x, bb.y);
        }
      }
      if (d + 1 < 8) {
#pragma unroll
        for (int e = 0; e < 4; ++e) af[e] = an[e];
      }
    }
#pragma unroll
    for (int r = 0; r < kGroups; ++r) {
      if (r < active_groups) {
        const float s0 = s_inv[r * 8 + 2 * q];
        const float s1 = s_inv[r * 8 + 2 * q + 1];
        acc[r][0] = fmaf(g[r][0], s0, acc[r][0]);
        acc[r][1] = fmaf(g[r][1], s1, acc[r][1]);
        acc[r][2] = fmaf(g[r][2], s0, acc[r][2]);
        acc[r][3] = fmaf(g[r][3], s1, acc[r][3]);
      }
    }
  }
}

// 64-route sequential gate->up FC1 prefill kernel (~17 KB SMEM -> 3 CTAs/SM, 32 float acc regs -> 0 spill,
// 8x weight/trellis reuse per decoded tile vs decode and 2x fewer trellis decodes than 32-route prefill).
// ---- Pipelined cp.async prefill engine for EXL3 (mirrors CPTC cp.async engine) ----
// Separates Hadamard128 + FP16 activation scaling into a single-pass prologue per (tile, 128-K block) (eliminating
// 4x redundant staging in FC1 and 16x in FC2), then streams codes and pre-packed FP16 activations into SMEM via
// 2-stage cp.async so the GEMM mainloop runs pure SMEM trellis decode + m16n8k16 HMMA at 2 CTAs/SM.

template <int B>
struct Exl3PrefillPipePlan {
  static constexpr int kTileWords = trellis::RateTraits<B>::kTileWords;
  static constexpr int kCodeWords = 8 * 8 * kTileWords;
  static constexpr int kActWords = 8 * 512;  // 64 routes x 128 halfs = 16384 B = 4096 u32
  static constexpr int kScaleWords = 64;     // 64 floats
  static constexpr int kStageWords = kCodeWords + kActWords + kScaleWords;
  static constexpr int kStageBytes = kStageWords * 4;
  static constexpr int kStages = 2;
  static constexpr int kEpilogueBytes = 32 * kExl3PrefillRedStride * static_cast<int>(sizeof(float));
  static constexpr int kSmemBytes =
      (kStages * kStageBytes > kEpilogueBytes) ? (kStages * kStageBytes) : kEpilogueBytes;
  static constexpr int kBlocksPerSm = (2 * ((((kSmemBytes + 512 + 255) / 256) * 256) + 1024) <= 101376) ? 2 : 1;
};

// kMode: 0 = fc1 gate, 1 = fc1 up, 2 = fc2 down
template <typename CudaT, int B, int kMode>
__global__ __launch_bounds__(kExl3PrefillThreads, 2) void PrepareMoEPackedExl3PrefillActsKernel(
    const CudaT* __restrict__ src,
    const uint8_t* __restrict__ weight_bank,
    const uint8_t* const* __restrict__ weight_ptrs,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    int tile_offset,
    MoEPackedParams p,
    half* __restrict__ packed_acts,
    float* __restrict__ act_scales) {
  const int local_tile = static_cast<int>(blockIdx.y);
  const int tile_idx = tile_offset + local_tile;
  if (tile_idx >= *d_num_tiles) return;
  const int b = static_cast<int>(blockIdx.x);

  constexpr int kRoutes = 64;
  constexpr int kGroups = 8;
  __shared__ __align__(16) half sm_b[8 * kRoutes * 16];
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
  const uint8_t* slab =
      (kMode == 0) ? Exl3Slab<&MoEPackedSlotWeights::gate>(p, weight_bank, weight_ptrs, expert, stride)
                   : ((kMode == 1) ? Exl3Slab<&MoEPackedSlotWeights::up>(p, weight_bank, weight_ptrs, expert, stride)
                                   : Exl3Slab<&MoEPackedSlotWeights::down>(p, weight_bank, weight_ptrs, expert, stride));
  const uint8_t* suh = slab + Exl3TileBytes<B>(k, n);

  const int warp = tid >> 5;
  const int lane = tid & 31;
  float ds[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ds[j] = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(suh + 2 * (b * 128 + lane + 32 * j)));
  }

#pragma unroll
  for (int m = warp; m < kRoutes; m += kExl3PrefillWarps) {
    if (m < cnt) {
      const CudaT* x = src + static_cast<int64_t>(s_row[m]) * k + b * 128;
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = Exl3ToF32<CudaT>(x[lane + 32 * j]) * ds[j];
      Exl3RotateAndPackBlock128<kGroups>(v, m, sm_b, sm_s);
    } else if (m < active_groups * 8) {
      Exl3ZeroBlock128<kGroups>(m, sm_b, sm_s);
    }
  }
  __syncthreads();

  const size_t blk_idx = static_cast<size_t>(local_tile) * nblk + b;
  uint4* dst_b = reinterpret_cast<uint4*>(packed_acts + blk_idx * (kRoutes * 128));
  const uint4* src_b = reinterpret_cast<const uint4*>(sm_b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst_b[tid + i * 256] = src_b[tid + i * 256];
  }
  if (tid < kRoutes) {
    act_scales[blk_idx * kRoutes + tid] = sm_s[tid];
  }
}

// kMode: 0 = fc1 gate -> fc1_out, 1 = fc1 up + SwiGLU -> fc1_out, 2 = fc2 down -> fc2_out
template <typename CudaT, int B, int kMode>
__global__ __launch_bounds__(kExl3PrefillThreads, Exl3PrefillPipePlan<B>::kBlocksPerSm) void MoEPackedExl3PrefillPipeKernel(
    const half* __restrict__ packed_acts,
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

  using Plan = Exl3PrefillPipePlan<B>;
  constexpr int kRoutes = 64;
  constexpr int kGroups = 8;
  constexpr int kTileWords = Plan::kTileWords;
  constexpr int kCodeWords = Plan::kCodeWords;
  constexpr int kActWords = Plan::kActWords;
  constexpr int kStageWords = Plan::kStageWords;
  constexpr int kStages = Plan::kStages;
  constexpr int kTileUnits = 8 * (kTileWords / 4);
  constexpr int kCodeUnits = 8 * kTileUnits;
  constexpr int kCodeCopies = (kCodeUnits + kExl3PrefillThreads - 1) / kExl3PrefillThreads;

  extern __shared__ __align__(16) uint32_t smem[];
  __shared__ int s_route[kRoutes];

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
  const uint8_t* slab =
      (kMode == 0) ? Exl3Slab<&MoEPackedSlotWeights::gate>(p, weight_bank, weight_ptrs, expert, stride)
                   : ((kMode == 1) ? Exl3Slab<&MoEPackedSlotWeights::up>(p, weight_bank, weight_ptrs, expert, stride)
                                   : Exl3Slab<&MoEPackedSlotWeights::down>(p, weight_bank, weight_ptrs, expert, stride));
  const uint32_t* slab_u32 = reinterpret_cast<const uint32_t*>(slab);
  const int o0 = ch_blk * 128;
  const uint8_t* svh = slab + Exl3TileBytes<B>(k, n) + 2 * (k + o0);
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
    const int u = tid + kExl3PrefillThreads * i;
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
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      trellis::CpAsync16(act_dst0 + byte_off + 4u * static_cast<uint32_t>(i * 1024), a_ptr + 4 * tid + i * 1024);
    }
    if (tid < 16) {
      trellis::CpAsync16(sc_dst0 + byte_off, sc_base + static_cast<size_t>(b) * kRoutes + 4 * tid);
    }
  };

  if (nblk > 0) issue_stage(0, 0);
  trellis::CpAsyncCommit();

  const trellis::LaneBitMeta<B> plan(lane);
  float acc[kGroups][4];
#pragma unroll
  for (int r = 0; r < kGroups; ++r)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[r][e] = 0.f;

  auto run_k_loop = [&](auto full_tag) {
    constexpr bool kFull = decltype(full_tag)::value;
#pragma unroll 1
    for (int b = 0; b < nblk; ++b) {
      const int cur = b & 1;
      const int next = cur ^ 1;
      trellis::CpAsyncWait<0>();
      __syncthreads();
      if (b + 1 < nblk) issue_stage(b + 1, next);
      trellis::CpAsyncCommit();

      const uint32_t* stage_ptr = smem + cur * kStageWords;
      const uint32_t* tile_base = stage_ptr + warp * 8 * kTileWords;
      const uint2* xb = reinterpret_cast<const uint2*>(stage_ptr + kCodeWords);
      const float* s_inv = reinterpret_cast<const float*>(stage_ptr + kCodeWords + kActWords);

      if constexpr (kExl3PrefillUseF16Acc) {
        uint32_t hacc[kGroups][2];
#pragma unroll
        for (int r = 0; r < kGroups; ++r) {
          hacc[r][0] = 0u;
          hacc[r][1] = 0u;
        }
        uint32_t af[4];
        trellis::DecodeMul1Aligned<B>(tile_base, plan, af);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          uint32_t an[4];
          if (d + 1 < 8) {
            trellis::DecodeMul1Aligned<B>(tile_base + (d + 1) * kTileWords, plan, an);
          }
#pragma unroll
          for (int r = 0; r < kGroups; ++r) {
            if (kFull || r < active_groups) {
              const uint2 bb = xb[(d * kGroups + r) * 32 + lane];
              Exl3MmaF16(hacc[r], af, bb.x, bb.y);
            }
          }
          if (d + 1 < 8) {
#pragma unroll
            for (int e = 0; e < 4; ++e) af[e] = an[e];
          }
        }
#pragma unroll
        for (int r = 0; r < kGroups; ++r) {
          if (kFull || r < active_groups) {
            const float s0 = s_inv[r * 8 + 2 * q];
            const float s1 = s_inv[r * 8 + 2 * q + 1];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][1]));
            acc[r][0] = fmaf(f0.x, s0, acc[r][0]);
            acc[r][1] = fmaf(f0.y, s1, acc[r][1]);
            acc[r][2] = fmaf(f1.x, s0, acc[r][2]);
            acc[r][3] = fmaf(f1.y, s1, acc[r][3]);
          }
        }
      } else {
        float gacc[kGroups][4];
#pragma unroll
        for (int r = 0; r < kGroups; ++r)
#pragma unroll
          for (int e = 0; e < 4; ++e) gacc[r][e] = 0.f;
        uint32_t af[4];
        trellis::DecodeMul1Aligned<B>(tile_base, plan, af);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          uint32_t an[4];
          if (d + 1 < 8) {
            trellis::DecodeMul1Aligned<B>(tile_base + (d + 1) * kTileWords, plan, an);
          }
#pragma unroll
          for (int r = 0; r < kGroups; ++r) {
            if (kFull || r < active_groups) {
              const uint2 bb = xb[(d * kGroups + r) * 32 + lane];
              Exl3Mma(gacc[r], af, bb.x, bb.y);
            }
          }
          if (d + 1 < 8) {
#pragma unroll
            for (int e = 0; e < 4; ++e) af[e] = an[e];
          }
        }
#pragma unroll
        for (int r = 0; r < kGroups; ++r) {
          if (kFull || r < active_groups) {
            const float s0 = s_inv[r * 8 + 2 * q];
            const float s1 = s_inv[r * 8 + 2 * q + 1];
            acc[r][0] = fmaf(gacc[r][0], s0, acc[r][0]);
            acc[r][1] = fmaf(gacc[r][1], s1, acc[r][1]);
            acc[r][2] = fmaf(gacc[r][2], s0, acc[r][2]);
            acc[r][3] = fmaf(gacc[r][3], s1, acc[r][3]);
          }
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
    post[j] = 0.25f * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(svh + 2 * col));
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
      red[tl * kExl3PrefillRedStride + ol] = acc[r][0];
      red[(tl + 1) * kExl3PrefillRedStride + ol] = acc[r][1];
      red[tl * kExl3PrefillRedStride + ol + 8] = acc[r][2];
      red[(tl + 1) * kExl3PrefillRedStride + ol + 8] = acc[r][3];
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int lm = warp + pass * kExl3PrefillWarps;
      const int m = sub * 32 + lm;
      if (m < cnt) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = red[lm * kExl3PrefillRedStride + lane + 32 * j];
        trellis::Hadamard128Warp(v, lane);
        CudaT* dst = out + static_cast<int64_t>(s_route[m]) * n + o0;
        if constexpr (kMode == 1) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int col = lane + 32 * j;
            const float g_val = Exl3ToF32<CudaT>(dst[col]);
            dst[col] = Exl3EvalGatedFromRoundedG<CudaT>(g_val, ScaleMoEPackedTrellisOutput(v[j], post[j], out_sc), p);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dst[lane + 32 * j] = Exl3FromF32<CudaT>(ScaleMoEPackedTrellisOutput(v[j], post[j], out_sc));
          }
        }
      }
    }
    __syncthreads();
  }
}

template <typename CudaT, int B, int kRoutes = 64>
__global__ __launch_bounds__(kExl3PrefillThreads, 2) void MoEPackedExl3Fc1Prefill64Kernel(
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
      half b[8 * kRoutes * 16];
      float inv[kRoutes];
    } st;
    float red[32 * kExl3PrefillRedStride];
  } sm;
  __shared__ int s_route[kRoutes];
  __shared__ int s_row[kRoutes];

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
  const uint8_t* g_slab = Exl3Slab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, gate_stride);
  const uint8_t* u_slab = Exl3Slab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, up_stride);
  const int64_t tile_bytes = Exl3TileBytes<B>(k, n);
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
  const trellis::LaneBitMeta<B> plan(lane);

  float g_post[4], u_post[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = lane + 32 * j;
    g_post[j] = 0.25f * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(g_svh + 2 * col));
    u_post[j] = 0.25f * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(u_svh + 2 * col));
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

    // Pass 0: gate projection -> store rounded BF16/FP16 gate into fc1_out (L2-resident).
    // Pass 1: up projection -> read gate from fc1_out and fuse gated activation in place.
    for (int proj = 0; proj < 2; ++proj) {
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
        for (int m = warp; m < kRoutes; m += kExl3PrefillWarps) {
          if (m < cnt) {
            const CudaT* x = input + static_cast<int64_t>(s_row[m]) * k + b * 128;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = Exl3ToF32<CudaT>(x[lane + 32 * j]) * ds[j];
            Exl3RotateAndPackBlock128<kGroups>(v, m, sm.st.b, sm.st.inv);
          } else if (m < active_groups * 8) {
            Exl3ZeroBlock128<kGroups>(m, sm.st.b, sm.st.inv);
          }
        }
        __syncthreads();
        Exl3AccumBlock32<B, kGroups>(slab, b, n_tiles, ntg, plan, sm.st.b, sm.st.inv, active_groups, acc);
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
          sm.red[tl * kExl3PrefillRedStride + ol] = acc[r][0];
          sm.red[(tl + 1) * kExl3PrefillRedStride + ol] = acc[r][1];
          sm.red[tl * kExl3PrefillRedStride + ol + 8] = acc[r][2];
          sm.red[(tl + 1) * kExl3PrefillRedStride + ol + 8] = acc[r][3];
        }
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
          const int lm = warp + pass * kExl3PrefillWarps;
          const int m = sub * 32 + lm;
          if (m < cnt) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = sm.red[lm * kExl3PrefillRedStride + lane + 32 * j];
            trellis::Hadamard128Warp(v, lane);
            CudaT* dst = fc1_out + static_cast<int64_t>(s_route[m]) * n + o0;
            if (proj == 0) {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                dst[lane + 32 * j] = Exl3FromF32<CudaT>(ScaleMoEPackedTrellisOutput(v[j], g_post[j], gu_sc));
              }
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int col = lane + 32 * j;
                const float g_val = Exl3ToF32<CudaT>(dst[col]);
                dst[col] = Exl3EvalGatedFromRoundedG<CudaT>(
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
__global__ __launch_bounds__(kExl3PrefillThreads, 2) void MoEPackedExl3Fc1PrefillKernel(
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
      half bg[8 * kExl3PrefillRoutes * 16];
      half bu[8 * kExl3PrefillRoutes * 16];
      float inv_g[kExl3PrefillRoutes];
      float inv_u[kExl3PrefillRoutes];
    } st;
    struct {
      float g[16 * kExl3PrefillRedStride];
      float u[16 * kExl3PrefillRedStride];
    } red;
  } sm;
  __shared__ int s_route[kExl3PrefillRoutes];
  __shared__ int s_row[kExl3PrefillRoutes];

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
  const uint8_t* g_slab = Exl3Slab<&MoEPackedSlotWeights::gate>(p, gate_bank, gate_ptrs, expert, gate_stride);
  const uint8_t* u_slab = Exl3Slab<&MoEPackedSlotWeights::up>(p, up_bank, up_ptrs, expert, up_stride);
  const int64_t tile_bytes = Exl3TileBytes<B>(k, n);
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
  const trellis::LaneBitMeta<B> plan(lane);

  for (int c0 = 0; c0 < tile.count; c0 += kExl3PrefillRoutes) {
    const int cnt = min(kExl3PrefillRoutes, tile.count - c0);
    const int active_groups = (cnt + 7) >> 3;
    if (threadIdx.x < kExl3PrefillRoutes) {
      const int r = static_cast<int>(threadIdx.x) < cnt ? sorted_routes[tile.start_route + c0 + threadIdx.x] : 0;
      s_route[threadIdx.x] = r;
      s_row[threadIdx.x] = r / p.k;
    }
    __syncthreads();

    float acc_g[kExl3PrefillGroups][4];
    float acc_u[kExl3PrefillGroups][4];
#pragma unroll
    for (int r = 0; r < kExl3PrefillGroups; ++r)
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
      for (int m = warp; m < kExl3PrefillRoutes; m += kExl3PrefillWarps) {
        if (m < cnt) {
          const CudaT* x = input + static_cast<int64_t>(s_row[m]) * k + b * 128;
          float vg[4], vu[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float xv = Exl3ToF32<CudaT>(x[lane + 32 * j]);
            vg[j] = xv * gs[j];
            vu[j] = xv * us[j];
          }
          Exl3RotateAndPackBlock128(vg, m, sm.st.bg, sm.st.inv_g);
          Exl3RotateAndPackBlock128(vu, m, sm.st.bu, sm.st.inv_u);
        } else if (m < active_groups * 8) {
          Exl3ZeroBlock128(m, sm.st.bg, sm.st.inv_g);
          Exl3ZeroBlock128(m, sm.st.bu, sm.st.inv_u);
        }
      }
      __syncthreads();
      Exl3AccumBlock32<B>(g_slab, b, n_tiles, ntg, plan, sm.st.bg, sm.st.inv_g, active_groups, acc_g);
      Exl3AccumBlock32<B>(u_slab, b, n_tiles, ntg, plan, sm.st.bu, sm.st.inv_u, active_groups, acc_u);
      __syncthreads();
    }

    // Epilogue: 16 routes per half-pass through aliased sm.red.g / sm.red.u.
    float g_post[4], u_post[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = lane + 32 * j;
      g_post[j] = 0.25f * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(g_svh + 2 * col));
      u_post[j] = 0.25f * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(u_svh + 2 * col));
    }
#pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
      if (half_idx * 16 >= cnt) break;
      const int ol = warp * 16 + g_lane;
#pragma unroll
      for (int lr = 0; lr < 2; ++lr) {
        const int r = half_idx * 2 + lr;
        const int tl = lr * 8 + 2 * q;
        sm.red.g[tl * kExl3PrefillRedStride + ol] = acc_g[r][0];
        sm.red.g[(tl + 1) * kExl3PrefillRedStride + ol] = acc_g[r][1];
        sm.red.g[tl * kExl3PrefillRedStride + ol + 8] = acc_g[r][2];
        sm.red.g[(tl + 1) * kExl3PrefillRedStride + ol + 8] = acc_g[r][3];
        sm.red.u[tl * kExl3PrefillRedStride + ol] = acc_u[r][0];
        sm.red.u[(tl + 1) * kExl3PrefillRedStride + ol] = acc_u[r][1];
        sm.red.u[tl * kExl3PrefillRedStride + ol + 8] = acc_u[r][2];
        sm.red.u[(tl + 1) * kExl3PrefillRedStride + ol + 8] = acc_u[r][3];
      }
      __syncthreads();
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int lm = warp + pass * kExl3PrefillWarps;
        const int m = half_idx * 16 + lm;
        if (m < cnt) {
          float gv[4], uv[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            gv[j] = sm.red.g[lm * kExl3PrefillRedStride + lane + 32 * j];
            uv[j] = sm.red.u[lm * kExl3PrefillRedStride + lane + 32 * j];
          }
          trellis::Hadamard128Warp(gv, lane);
          trellis::Hadamard128Warp(uv, lane);
          CudaT* dst = fc1_out + static_cast<int64_t>(s_route[m]) * n + o0;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dst[lane + 32 * j] = Exl3Fc1Activation<CudaT>(ScaleMoEPackedTrellisOutput(gv[j], g_post[j], gu_sc),
                                                          ScaleMoEPackedTrellisOutput(uv[j], u_post[j], gu_sc), p);
          }
        }
      }
      __syncthreads();
    }
  }
}

template <typename CudaT, int B, int kRoutes = kExl3PrefillRoutes>
__global__ __launch_bounds__(kExl3PrefillThreads, 2) void MoEPackedExl3Fc2PrefillKernel(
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
      half b[8 * kRoutes * 16];
      float inv[kRoutes];
    } st;
    float red[32 * kExl3PrefillRedStride];
  } sm;
  __shared__ int s_route[kRoutes];

  const int k = p.inter_size;
  const int n = p.hidden_size;
  const int nblk = k >> 7;
  const int n_tiles = n >> 4;
  const MoEPackedTile tile = tiles[tile_idx];
  const int expert = tile.expert;
  const uint8_t* d_slab = Exl3Slab<&MoEPackedSlotWeights::down>(
      p, down_bank, down_ptrs, expert, static_cast<int64_t>(n) * p.down_row_bytes);
  const uint8_t* d_suh = d_slab + Exl3TileBytes<B>(k, n);
  const int o0 = ch_blk * 128;
  const uint8_t* d_svh = d_suh + 2 * (k + o0);
  const float down_sc = p.down_scales != nullptr ? __ldg(p.down_scales + expert) : 1.0f;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_lane = lane >> 2;
  const int q = lane & 3;
  const int ntg = ch_blk * 8 + warp;
  const trellis::LaneBitMeta<B> plan(lane);

  float d_post[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = lane + 32 * j;
    d_post[j] = 0.25f * kInvSqrt128 * gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(d_svh + 2 * col));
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
      for (int m = warp; m < kRoutes; m += kExl3PrefillWarps) {
        if (m < cnt) {
          const CudaT* x = fc1_out + static_cast<int64_t>(s_route[m]) * k + b * 128;
          float v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) v[j] = Exl3ToF32<CudaT>(x[lane + 32 * j]) * ds[j];
          Exl3RotateAndPackBlock128<kGroups>(v, m, sm.st.b, sm.st.inv);
        } else if (m < active_groups * 8) {
          Exl3ZeroBlock128<kGroups>(m, sm.st.b, sm.st.inv);
        }
      }
      __syncthreads();
      Exl3AccumBlock32<B, kGroups>(d_slab, b, n_tiles, ntg, plan, sm.st.b, sm.st.inv, active_groups, acc);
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
        sm.red[tl * kExl3PrefillRedStride + ol] = acc[r][0];
        sm.red[(tl + 1) * kExl3PrefillRedStride + ol] = acc[r][1];
        sm.red[tl * kExl3PrefillRedStride + ol + 8] = acc[r][2];
        sm.red[(tl + 1) * kExl3PrefillRedStride + ol + 8] = acc[r][3];
      }
      __syncthreads();
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const int lm = warp + pass * kExl3PrefillWarps;
        const int m = sub * 32 + lm;
        if (m < cnt) {
          float v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) v[j] = sm.red[lm * kExl3PrefillRedStride + lane + 32 * j];
          trellis::Hadamard128Warp(v, lane);
          CudaT* dst = fc2_out + static_cast<int64_t>(s_route[m]) * n + o0;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dst[lane + 32 * j] = Exl3FromF32<CudaT>(ScaleMoEPackedTrellisOutput(v[j], d_post[j], down_sc));
          }
        }
      }
      __syncthreads();
    }
  }
}

// Static + dynamic shared memory passes 48 KB for wide K, which needs the opt-in; 100% SMEM carveout keeps 2 CTAs/SM
// on FC1 (~37.5 KB) and 3 CTAs/SM on FC2 (~25.0 KB) across SM86/89/120/121 (100 KB SMEM/SM).
// The cache is keyed by the kernel itself: every <CudaT, B> instantiation (and the decode/prefill variants) shares one
// function-pointer type, so a type-keyed cache would skip the opt-in for the second bit width of a mixed-bpw model.
template <auto kernel>
Status Exl3PrepareKernel(size_t smem) {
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

template <typename CudaT, int B>
Status LaunchExl3Fc1(cudaStream_t stream, const CudaT* input, const uint8_t* gate_bank, const uint8_t* up_bank,
                     const uint8_t* const* gate_ptrs, const uint8_t* const* up_ptrs, const int* sorted_routes,
                     const MoEPackedTile* tiles, const int* d_num_tiles, int launch_tiles,
                     const MoEPackedParams& p, CudaT* fc1_out, CudaT* up_scratch,
                     bool use_prefill_tiles, bool use_prefill_64, bool use_prefill_128,
                     size_t fc2_out_bytes) {
  if (use_prefill_tiles) {
    const int64_t g_stride = p.gate_exp_stride_bytes > 0
                                 ? p.gate_exp_stride_bytes
                                 : static_cast<int64_t>(p.inter_size) * p.gate_row_bytes;
    const int64_t u_stride = p.up_exp_stride_bytes > 0
                                 ? p.up_exp_stride_bytes
                                 : static_cast<int64_t>(p.inter_size) * p.up_row_bytes;
    const size_t nblk = static_cast<size_t>(p.hidden_size >> 7);
    const size_t per_tile_bytes =
        static_cast<size_t>(64) * static_cast<size_t>(p.hidden_size) * sizeof(half) +
        nblk * 64 * sizeof(float);
    const bool aligned = gate_ptrs == nullptr && up_ptrs == nullptr && p.borrowed_weights == nullptr &&
                         (reinterpret_cast<uintptr_t>(gate_bank) & 15u) == 0 &&
                         (reinterpret_cast<uintptr_t>(up_bank) & 15u) == 0 &&
                         (g_stride & 15) == 0 && (u_stride & 15) == 0;
    if (use_prefill_64 && !use_prefill_128 && MoEPackedExl3PrefillPipeEnabled() && aligned && up_scratch != nullptr &&
        fc2_out_bytes >= per_tile_bytes + 512) {
      const int max_batch_tiles = std::max(1, static_cast<int>((fc2_out_bytes - 512) / per_tile_bytes));
      constexpr size_t kSmem = static_cast<size_t>(Exl3PrefillPipePlan<B>::kSmemBytes);
      ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3PrefillPipeKernel<CudaT, B, 0>>(kSmem)));
      ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3PrefillPipeKernel<CudaT, B, 1>>(kSmem)));
      for (int t0 = 0; t0 < launch_tiles; t0 += max_batch_tiles) {
        const int cur_tiles = std::min(max_batch_tiles, launch_tiles - t0);
        const size_t acts_bytes =
            ((static_cast<size_t>(cur_tiles) * 64 * p.hidden_size * sizeof(half)) + 255u) & ~size_t{255u};
        half* packed_acts = reinterpret_cast<half*>(up_scratch);
        float* act_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(up_scratch) + acts_bytes);
        const dim3 prep_grid(static_cast<unsigned int>(nblk), static_cast<unsigned int>(cur_tiles));
        const int cur_tiles_aligned = (cur_tiles >= 16) ? ((cur_tiles + 3) & ~3) : cur_tiles;
        const dim3 gemm_grid(static_cast<unsigned int>(p.inter_size / 128),
                             static_cast<unsigned int>(cur_tiles_aligned));
        PrepareMoEPackedExl3PrefillActsKernel<CudaT, B, 0><<<prep_grid, kExl3PrefillThreads, 0, stream>>>(
            input, gate_bank, gate_ptrs, sorted_routes, tiles, d_num_tiles, t0, p, packed_acts, act_scales);
        MoEPackedExl3PrefillPipeKernel<CudaT, B, 0><<<gemm_grid, kExl3PrefillThreads, kSmem, stream>>>(
            packed_acts, act_scales, gate_bank, gate_ptrs, sorted_routes, tiles, d_num_tiles, t0, cur_tiles, p,
            fc1_out);
        PrepareMoEPackedExl3PrefillActsKernel<CudaT, B, 1><<<prep_grid, kExl3PrefillThreads, 0, stream>>>(
            input, up_bank, up_ptrs, sorted_routes, tiles, d_num_tiles, t0, p, packed_acts, act_scales);
        MoEPackedExl3PrefillPipeKernel<CudaT, B, 1><<<gemm_grid, kExl3PrefillThreads, kSmem, stream>>>(
            packed_acts, act_scales, up_bank, up_ptrs, sorted_routes, tiles, d_num_tiles, t0, cur_tiles, p, fc1_out);
      }
      return CUDA_CALL(cudaGetLastError());
    }
    if (use_prefill_128) {
      const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
      const dim3 pf_grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles_aligned));
      const auto pf128_kernel = MoEPackedExl3Fc1Prefill64Kernel<CudaT, B, 128>;
      ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc1Prefill64Kernel<CudaT, B, 128>>(0)));
      pf128_kernel<<<pf_grid, kExl3PrefillThreads, 0, stream>>>(
          input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles, d_num_tiles, p, fc1_out);
      return CUDA_CALL(cudaGetLastError());
    }
    if (use_prefill_64) {
      const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
      const dim3 pf_grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles_aligned));
      const auto pf64_kernel = MoEPackedExl3Fc1Prefill64Kernel<CudaT, B, 64>;
      ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc1Prefill64Kernel<CudaT, B, 64>>(0)));
      pf64_kernel<<<pf_grid, kExl3PrefillThreads, 0, stream>>>(
          input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles, d_num_tiles, p, fc1_out);
      return CUDA_CALL(cudaGetLastError());
    }
    const dim3 pf_grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles));
    const auto pf_kernel = MoEPackedExl3Fc1PrefillKernel<CudaT, B>;
    ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc1PrefillKernel<CudaT, B>>(0)));
    pf_kernel<<<pf_grid, kExl3PrefillThreads, 0, stream>>>(
        input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles, d_num_tiles, p, fc1_out);
    return CUDA_CALL(cudaGetLastError());
  }
  static const bool use_sm90_cluster =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_TRELLIS_SM90_CLUSTER_DECODE", 1) != 0;
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_cluster_ok;
  if (use_sm90_cluster && (p.hidden_size % 512) == 0 &&
      sm90_cluster_ok.Get([](int device) {
        return onnxruntime::cuda::DeviceRunsSm90Kernels(device, MoEPackedExl3Fc1Cluster4Kernel<CudaT, B>);
      })) {
    const dim3 cgrid(static_cast<unsigned int>((p.inter_size / 128) * 4), static_cast<unsigned int>(launch_tiles));
    const int nblk_slice = (p.hidden_size >> 7) >> 2;
    const size_t csmem =
        static_cast<size_t>(nblk_slice) * 128 * kExl3Routes * sizeof(half) +
        static_cast<size_t>(kExl3Routes) * static_cast<size_t>(nblk_slice) * sizeof(float);
    const auto ckernel = MoEPackedExl3Fc1Cluster4Kernel<CudaT, B>;
    ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc1Cluster4Kernel<CudaT, B>>(csmem)));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = cgrid;
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = csmem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, ckernel, input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles,
                           d_num_tiles, p, fc1_out) == cudaSuccess) {
      return Status::OK();
    }
    static_cast<void>(cudaGetLastError());
  }
  static const bool split_fc1_enabled = []() {
    const char* v = std::getenv("ORT_MOE_TRELLIS_SPLIT_FC1");
    return v == nullptr || std::atoi(v) != 0;
  }();
  if (split_fc1_enabled && up_scratch != nullptr && p.hidden_size >= p.inter_size) {
    const dim3 grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles), 2u);
    const size_t smem = Exl3StageBytes(p.hidden_size);
    const auto split_kernel = MoEPackedExl3Fc1SplitKernel<CudaT, B>;
    ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc1SplitKernel<CudaT, B>>(smem)));
    const dim3 act_grid(static_cast<unsigned int>((p.inter_size + 255) / 256), static_cast<unsigned int>(launch_tiles));
    const auto act_kernel = MoEPackedExl3SwiGLUKernel<CudaT>;
    static onnxruntime::cuda::CudaPerDeviceFlag sm90_pdl_split;
    if (sm90_pdl_split.Get(
            [split_kernel](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, split_kernel); })) {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = grid;
      cfg.blockDim = dim3(kExl3Threads);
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
    split_kernel<<<grid, kExl3Threads, smem, stream>>>(input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes,
                                                       tiles, d_num_tiles, p, fc1_out, up_scratch);
    act_kernel<<<act_grid, 256, 0, stream>>>(fc1_out, up_scratch, sorted_routes, tiles, d_num_tiles, p);
    return CUDA_CALL(cudaGetLastError());
  }
  const dim3 grid(static_cast<unsigned int>(p.inter_size / 128), static_cast<unsigned int>(launch_tiles));
  const size_t smem = Exl3StageBytes(p.hidden_size);
  const auto kernel = MoEPackedExl3Fc1Kernel<CudaT, B>;
  ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc1Kernel<CudaT, B>>(smem)));
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_pdl;
  if (sm90_pdl.Get([kernel](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, kernel); })) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(kExl3Threads);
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
  kernel<<<grid, kExl3Threads, smem, stream>>>(input, gate_bank, up_bank, gate_ptrs, up_ptrs, sorted_routes, tiles,
                                               d_num_tiles, p, fc1_out);
  return CUDA_CALL(cudaGetLastError());
}

template <typename CudaT, int B>
Status LaunchExl3Fc2(cudaStream_t stream, const CudaT* fc1_out, const uint8_t* down_bank,
                     const uint8_t* const* down_ptrs, const int* sorted_routes, const MoEPackedTile* tiles,
                     const int* d_num_tiles, int launch_tiles, const MoEPackedParams& p, CudaT* fc2_out,
                     bool use_prefill_tiles, bool use_prefill_64, bool use_prefill_128,
                     void* prefill_act_ws, size_t prefill_act_ws_bytes) {
  if (use_prefill_tiles) {
    const int64_t d_stride = static_cast<int64_t>(p.hidden_size) * p.down_row_bytes;
    const size_t nblk = static_cast<size_t>(p.inter_size >> 7);
    const size_t per_tile_bytes =
        static_cast<size_t>(64) * static_cast<size_t>(p.inter_size) * sizeof(half) + nblk * 64 * sizeof(float);
    const bool aligned = down_ptrs == nullptr && p.borrowed_weights == nullptr &&
                         (reinterpret_cast<uintptr_t>(down_bank) & 15u) == 0 && (d_stride & 15) == 0;
    if (use_prefill_64 && !use_prefill_128 && aligned && prefill_act_ws != nullptr &&
        prefill_act_ws_bytes >= per_tile_bytes + 512) {
      const int max_batch_tiles = std::max(1, static_cast<int>((prefill_act_ws_bytes - 512) / per_tile_bytes));
      constexpr size_t kSmem = static_cast<size_t>(Exl3PrefillPipePlan<B>::kSmemBytes);
      ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3PrefillPipeKernel<CudaT, B, 2>>(kSmem)));
      for (int t0 = 0; t0 < launch_tiles; t0 += max_batch_tiles) {
        const int cur_tiles = std::min(max_batch_tiles, launch_tiles - t0);
        const size_t acts_bytes =
            ((static_cast<size_t>(cur_tiles) * 64 * p.inter_size * sizeof(half)) + 255u) & ~size_t{255u};
        half* packed_acts = static_cast<half*>(prefill_act_ws);
        float* act_scales = reinterpret_cast<float*>(static_cast<uint8_t*>(prefill_act_ws) + acts_bytes);
        const dim3 prep_grid(static_cast<unsigned int>(nblk), static_cast<unsigned int>(cur_tiles));
        const int cur_tiles_aligned = (cur_tiles >= 16) ? ((cur_tiles + 3) & ~3) : cur_tiles;
        const dim3 gemm_grid(static_cast<unsigned int>(p.hidden_size / 128),
                             static_cast<unsigned int>(cur_tiles_aligned));
        PrepareMoEPackedExl3PrefillActsKernel<CudaT, B, 2><<<prep_grid, kExl3PrefillThreads, 0, stream>>>(
            fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, t0, p, packed_acts, act_scales);
        MoEPackedExl3PrefillPipeKernel<CudaT, B, 2><<<gemm_grid, kExl3PrefillThreads, kSmem, stream>>>(
            packed_acts, act_scales, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, t0, cur_tiles, p,
            fc2_out);
      }
      return CUDA_CALL(cudaGetLastError());
    }
    if (use_prefill_128) {
      const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
      const dim3 pf_grid(static_cast<unsigned int>(p.hidden_size / 128), static_cast<unsigned int>(launch_tiles_aligned));
      const auto pf128_kernel = MoEPackedExl3Fc2PrefillKernel<CudaT, B, 128>;
      ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc2PrefillKernel<CudaT, B, 128>>(0)));
      pf128_kernel<<<pf_grid, kExl3PrefillThreads, 0, stream>>>(
          fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, p, fc2_out);
      return CUDA_CALL(cudaGetLastError());
    }
    if (use_prefill_64) {
      const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
      const dim3 pf_grid(static_cast<unsigned int>(p.hidden_size / 128), static_cast<unsigned int>(launch_tiles_aligned));
      const auto pf64_kernel = MoEPackedExl3Fc2PrefillKernel<CudaT, B, 64>;
      ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc2PrefillKernel<CudaT, B, 64>>(0)));
      pf64_kernel<<<pf_grid, kExl3PrefillThreads, 0, stream>>>(
          fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, p, fc2_out);
      return CUDA_CALL(cudaGetLastError());
    }
    const dim3 pf_grid(static_cast<unsigned int>(p.hidden_size / 128), static_cast<unsigned int>(launch_tiles));
    const auto pf_kernel = MoEPackedExl3Fc2PrefillKernel<CudaT, B, 32>;
    ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc2PrefillKernel<CudaT, B, 32>>(0)));
    pf_kernel<<<pf_grid, kExl3PrefillThreads, 0, stream>>>(
        fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, p, fc2_out);
    return CUDA_CALL(cudaGetLastError());
  }
  const dim3 grid(static_cast<unsigned int>(p.hidden_size / 128), static_cast<unsigned int>(launch_tiles));
  static const bool use_sm90_fast_fc2 =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_TRELLIS_SM90_CLUSTER_DECODE", 1) != 0;
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_fc2_ok;
  if (use_sm90_fast_fc2 && p.inter_size <= 1024 &&
      sm90_fc2_ok.Get([](int device) {
        return onnxruntime::cuda::DeviceRunsSm90Kernels(device, MoEPackedExl3Fc2FastKernel<CudaT, B>);
      })) {
    const size_t st_b = static_cast<size_t>(p.inter_size) * kExl3Routes * sizeof(half) +
                        static_cast<size_t>(kExl3Routes) * (p.inter_size / 128) * sizeof(float);
    const size_t rd_b = static_cast<size_t>(kExl3Routes) * 128 * sizeof(float);
    const size_t fsmem = st_b > rd_b ? st_b : rd_b;
    const auto fkernel = MoEPackedExl3Fc2FastKernel<CudaT, B>;
    ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc2FastKernel<CudaT, B>>(fsmem)));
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
  const size_t smem = Exl3StageBytes(p.inter_size);
  const auto kernel = MoEPackedExl3Fc2Kernel<CudaT, B>;
  ORT_RETURN_IF_ERROR((Exl3PrepareKernel<&MoEPackedExl3Fc2Kernel<CudaT, B>>(smem)));
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_pdl;
  if (sm90_pdl.Get([kernel](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, kernel); })) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(kExl3Threads);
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
  kernel<<<grid, kExl3Threads, smem, stream>>>(fc1_out, down_bank, down_ptrs, sorted_routes, tiles, d_num_tiles, p,
                                               fc2_out);
  return CUDA_CALL(cudaGetLastError());
}

template <typename F>
Status Exl3DispatchBits(int type, F&& f) {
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
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "MoEPacked: unsupported EXL3 type ", type);
  }
}

}  // namespace

Status GetMoEPackedExl3KernelSupport(int device_id, bool& supported) {
  int previous_device = -1;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&previous_device));
  auto restore_device = gsl::finally([previous_device, device_id]() {
    if (previous_device != device_id) {
      ORT_IGNORE_RETURN_VALUE(CUDA_CALL(cudaSetDevice(previous_device)));
    }
  });
  if (previous_device != device_id) CUDA_RETURN_IF_ERROR(cudaSetDevice(device_id));
  cudaFuncAttributes f16_fc1{}, f16_fc2{}, bf16_fc1{}, bf16_fc2{};
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&f16_fc1, MoEPackedExl3Fc1Kernel<half, 3>));
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&f16_fc2, MoEPackedExl3Fc2Kernel<half, 3>));
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&bf16_fc1, MoEPackedExl3Fc1Kernel<__nv_bfloat16, 3>));
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&bf16_fc2, MoEPackedExl3Fc2Kernel<__nv_bfloat16, 3>));
  supported = f16_fc1.ptxVersion >= 80 && f16_fc2.ptxVersion >= 80 &&
              bf16_fc1.ptxVersion >= 80 && bf16_fc2.ptxVersion >= 80;
  return Status::OK();
}

bool MoEPackedExl3Supported(const MoEPackedParams& params) {
  return gguf_quant::IsExl3MoEType(params.gate_type) && params.up_type == params.gate_type &&
         gguf_quant::IsExl3MoEType(params.down_type) && !params.relu_squared &&
         params.hidden_size % 128 == 0 && params.inter_size % 128 == 0 &&
         params.hidden_size <= kMoEPackedMaxHiddenSize && params.inter_size <= kMoEPackedMaxHiddenSize;
}

template <typename CudaT>
Status LaunchMoEPackedExl3Tiles(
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
  if (gguf_quant::IsCptcMoEAnyType(params.gate_type)) {
    return LaunchMoEPackedCptcTiles<CudaT>(
        stream, input, gate_bank, up_bank, down_bank, sorted_routes, tiles, d_num_tiles, launch_tiles, params,
        fc1_out, fc2_out, gate_ptrs, up_ptrs, down_ptrs, use_prefill_tiles, use_prefill_64, use_prefill_128,
        prefill_act_ws, prefill_act_ws_bytes, fc2_out_scratch);
  }
  ORT_RETURN_IF_NOT(MoEPackedExl3Supported(params), "MoEPacked: unsupported EXL3 expert configuration");
  if (launch_tiles <= 0) return Status::OK();
  // The FC1 prefill pipe packs activations into fc2_out, so it is disabled when fc2_out holds earlier results.
  const size_t fc2_out_bytes =
      fc2_out_scratch ? static_cast<size_t>(params.num_rows) * static_cast<size_t>(params.k) *
                            static_cast<size_t>(params.hidden_size) * sizeof(CudaT)
                      : 0;
  if (use_prefill_tiles && use_prefill_64 && gate_ptrs == nullptr && up_ptrs == nullptr && down_ptrs == nullptr &&
      params.borrowed_weights == nullptr) {
    bool handled = false;
    ORT_RETURN_IF_ERROR((moe_trellis_sm90::TryLaunchMoEPackedTrellisSm90GroupedPrefill<CudaT, false>(
        stream, input, gate_bank, up_bank, down_bank, sorted_routes, tiles, d_num_tiles, params, fc2_out, handled)));
    if (handled) return Status::OK();
  }
  ORT_RETURN_IF_ERROR(Exl3DispatchBits(params.gate_type, [&](auto bits) {
    return LaunchExl3Fc1<CudaT, decltype(bits)::value>(stream, input, gate_bank, up_bank, gate_ptrs, up_ptrs,
                                                       sorted_routes, tiles, d_num_tiles, launch_tiles, params,
                                                       fc1_out, fc2_out, use_prefill_tiles, use_prefill_64,
                                                       use_prefill_128, fc2_out_bytes);
  }));
  return Exl3DispatchBits(params.down_type, [&](auto bits) {
    return LaunchExl3Fc2<CudaT, decltype(bits)::value>(stream, fc1_out, down_bank, down_ptrs, sorted_routes, tiles,
                                                       d_num_tiles, launch_tiles, params, fc2_out, use_prefill_tiles,
                                                       use_prefill_64, use_prefill_128, prefill_act_ws,
                                                       prefill_act_ws_bytes);
  });
}

template Status LaunchMoEPackedExl3Tiles<half>(
    cudaStream_t, const half*, const uint8_t*, const uint8_t*, const uint8_t*, const int*, const MoEPackedTile*,
    const int*, int, const MoEPackedParams&, half*, half*, const uint8_t* const*, const uint8_t* const*,
    const uint8_t* const*, bool, bool, bool, void*, size_t, bool);
template Status LaunchMoEPackedExl3Tiles<__nv_bfloat16>(
    cudaStream_t, const __nv_bfloat16*, const uint8_t*, const uint8_t*, const uint8_t*, const int*,
    const MoEPackedTile*, const int*, int, const MoEPackedParams&, __nv_bfloat16*, __nv_bfloat16*,
    const uint8_t* const*, const uint8_t* const*, const uint8_t* const*, bool, bool, bool, void*, size_t, bool);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
