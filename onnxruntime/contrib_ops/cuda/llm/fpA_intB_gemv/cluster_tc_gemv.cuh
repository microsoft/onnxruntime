// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Products of 1..8 BF16 activation rows and symmetric INT4 or INT8 weights (SM80-interleaved layout) on thread block
// clusters, for the dense projections of a decode step.
//
// In the other kernels (int8_tc_gemv.cuh, Bf16Int4ShortGemmKernel) every block computes 16 columns and reads all K
// activations for them after the wait for the kernel that computes them: 64 KB at K = 4096, as much as its weights.
// Here the blocks of a cluster compute more columns and split K, so that a block reads a part of the activations, once
// for all of its columns. The partial sums go through distributed shared memory: remote loads after a cluster barrier,
// which take 0.3 us where asynchronous stores or bulk copies that signal an mbarrier take 1.3 us.
//
// All weights are in registers before the wait, unconverted. The small register footprint lets the blocks of the
// neighboring kernels share the SMs, so that those load their weights early as well.
//
// K is split like in the kernel that would run otherwise and the partial sums are added in the same order, so the
// results are the same bit for bit.
//
// RTX 5090, 8 rows, us from the end of the previous kernel         before            here
//   INT8 N =  2048, K = 4096                                       3.9               3.0
//   INT4 N =  2048, K = 2048 / 4096 / 6144                         2.9 / 4.4 / 6.9   2.5 / 3.0 / 3.5
//   INT4 N = 12288, K = 2048, within a decode step                 8.4               6.6
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/int4_tc_gemv.cuh"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/int8_tc_gemv.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::llm::kernels::fpA_intB_gemv::cluster_tc {

#if defined(__CUDACC__)

// K values per step: one 16-byte load per lane and column.
template <int Bits>
constexpr int kStepK = Bits == 8 ? dense_tc::kTileK : 128;

// A cluster of `kBlocks` blocks computes `kTiles` column tiles of 16 columns. Their K steps are dealt out to `kParts`
// parts, part p has the steps p, p + kParts, ... Block s computes the parts s, s + kBlocks, ... of every tile, a warp
// `kPartsPerWarp` of them for one tile. The parts are the K splits of the kernel that this one replaces.
template <int Bits_, int Blocks_, int Tiles_, int Parts_, int PartsPerWarp_, int Steps_, int MinBlocks_>
struct Shape {
  static constexpr int kBits = Bits_;
  static constexpr int kBlocks = Blocks_;
  static constexpr int kTiles = Tiles_;
  static constexpr int kParts = Parts_;
  static constexpr int kPartsPerWarp = PartsPerWarp_;
  static constexpr int kSteps = Steps_;  // per part
  static constexpr int kMinBlocks = MinBlocks_;
  static constexpr int kPartsPerBlock = kParts / kBlocks;
  static constexpr int kWarps = kTiles * kPartsPerBlock / kPartsPerWarp;
  static constexpr int kThreads = kWarps * 32;
  static constexpr int kK = kParts * kSteps * kStepK<kBits>;
  static_assert(kTiles % kBlocks == 0 && kParts % kBlocks == 0 && kPartsPerBlock % kPartsPerWarp == 0);
};

// kPublish: makes the shared memory that a block wrote before the barrier visible to the others.
template <bool kPublish>
__device__ __forceinline__ void ClusterBarrier() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (kPublish) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
  }
#endif
}

// Loads the counterpart of the shared memory address `local` in block `rank` of the cluster.
__device__ __forceinline__ float4 LoadFromBlock(const float4* local, uint32_t rank) {
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t address;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(address)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(local))), "r"(rank));
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(address));
#endif
  return v;
}

// Lane (g, t) holds the weights of columns g and g + 8 of a tile, as in the other kernels.
template <typename S>
__global__ void __launch_bounds__(S::kThreads, S::kMinBlocks)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __cluster_dims__(S::kBlocks)
#endif
        ClusterTcGemvKernel(const __nv_bfloat16* __restrict__ act, const uint8_t* __restrict__ weight,
                            const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out, int m, int n,
                            int group_size) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int kBits = S::kBits;
  constexpr int kLoads = S::kPartsPerWarp * S::kSteps;
  constexpr int kChunks = kStepK<kBits> / 8;  // 16-byte chunks of activations per row and step
  constexpr int kRowChunks = S::kPartsPerBlock * S::kSteps * kChunks;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rank = blockIdx.x % S::kBlocks;
  const int cluster_column = blockIdx.x / S::kBlocks * (S::kTiles * 16);
  const int tile = warp % S::kTiles;
  const int first_part = warp / S::kTiles * S::kPartsPerWarp;  // among the parts of this block
  const int column = cluster_column + tile * 16 + g;
  __shared__ __align__(16) uint4 x[8][kRowChunks];
  __shared__ __align__(16) float4 partial[S::kPartsPerBlock][S::kTiles][32];

  onnxruntime::cuda::GridLaunchDependents();

  // K step of a load, and its position among the steps of this block. The parts of a warp alternate.
  const auto step_of = [&](int part, int i) { return rank + part * S::kBlocks + i * S::kParts; };
  uint4 lo[kLoads] = {};  // column g
  uint4 hi[kLoads] = {};  // column g + 8
  uint32_t scale[kLoads] = {};
  // Coherent loads: the compiler moves read-only loads below the wait. The condition always holds and keeps the rest of
  // the preparation above it.
  if (n > 0) {
    constexpr int64_t kRowBytes = 2LL * S::kK;
    const uint8_t* w =
        kBits == 8 ? weight + (column / 2) * kRowBytes + (column % 2) * 64 + t * 16
                   : weight + (column / 4) * kRowBytes + (column % 4) * 32 + (t >> 1) * 128 + (t & 1) * 16;
    const auto load_step = [&](int l) {
      return step_of(first_part + l % S::kPartsPerWarp, l / S::kPartsPerWarp);
    };
    uint32_t scale_lo[kLoads], scale_hi[kLoads];
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
      const uint8_t* ptr = w + load_step(l) * (2LL * kStepK<kBits>);
      lo[l] = __ldcg(reinterpret_cast<const uint4*>(ptr));
      hi[l] = __ldcg(reinterpret_cast<const uint4*>(ptr + (kBits == 8 ? 4 : 2) * kRowBytes));
    }
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
      const int k0 = load_step(l) * kStepK<kBits> + t * (kStepK<kBits> / 4);
      const __nv_bfloat16* sc = scales + static_cast<int64_t>(k0 / group_size) * n + column;
      scale_lo[l] = __ldcg(reinterpret_cast<const uint16_t*>(sc));
      scale_hi[l] = __ldcg(reinterpret_cast<const uint16_t*>(sc + 8));
    }
#pragma unroll
    for (int l = 0; l < kLoads; ++l) scale[l] = scale_lo[l] | (scale_hi[l] << 16);
  }

  onnxruntime::cuda::GridWait();

#pragma unroll
  for (int q = tid; q < 8 * kRowChunks; q += S::kThreads) {
    const int row = q / kRowChunks;
    const int step = q % kRowChunks / kChunks;
    const int64_t k0 = step_of(step % S::kPartsPerBlock, step / S::kPartsPerBlock) * kStepK<kBits> + q % kChunks * 8;
    x[row][q % kRowChunks] =
        row < m ? __ldcg(reinterpret_cast<const uint4*>(act + static_cast<int64_t>(row) * S::kK + k0))
                : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  float acc[S::kPartsPerWarp][2][4] = {};
#pragma unroll
  for (int l = 0; l < kLoads; ++l) {
    const int part = l % S::kPartsPerWarp;
    const int step = first_part + part + l / S::kPartsPerWarp * S::kPartsPerBlock;  // of this block
    const uint4* b = &x[g][step * kChunks + t * (kChunks / 4)];
    if constexpr (kBits == 8) {
      const uint4 b0 = b[0];
      const uint4 b1 = b[1];
      const uint32_t x0[4] = {b0.x, b0.y, b0.z, b0.w};
      const uint32_t x1[4] = {b1.x, b1.y, b1.z, b1.w};
      const uint32_t wl[4] = {lo[l].x, lo[l].y, lo[l].z, lo[l].w};
      const uint32_t wh[4] = {hi[l].x, hi[l].y, hi[l].z, hi[l].w};
      const dense_tc::DequantScale sl = dense_tc::PrepareDequantScale(scale[l] & 0xffffu);
      const dense_tc::DequantScale sh = dense_tc::PrepareDequantScale(scale[l] >> 16);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        dense_tc::MmaBf16(acc[part][j & 1], dense_tc::Dequant(__byte_perm(wl[j], 0u, 0x4240), sl),
                          dense_tc::Dequant(__byte_perm(wh[j], 0u, 0x4240), sh),
                          dense_tc::Dequant(__byte_perm(wl[j], 0u, 0x4341), sl),
                          dense_tc::Dequant(__byte_perm(wh[j], 0u, 0x4341), sh), x0[j], x1[j]);
      }
    } else {
      const uint4 row_tile[1][4] = {{b[0], b[1], b[2], b[3]}};
      int4_tc::StepMma<__nv_bfloat16>(reinterpret_cast<float (&)[1][4]>(acc[part][0]), lo[l], hi[l],
                                      __byte_perm(scale[l], 0, 0x1010), __byte_perm(scale[l], 0, 0x3232), row_tile);
    }
  }
#pragma unroll
  for (int part = 0; part < S::kPartsPerWarp; ++part) {
    const float (&v)[2][4] = acc[part];
    partial[first_part + part][tile][lane] =
        kBits == 8 ? make_float4(v[0][0] + v[1][0], v[0][1] + v[1][1], v[0][2] + v[1][2], v[0][3] + v[1][3])
                   : make_float4(v[0][0], v[0][1], v[0][2], v[0][3]);
  }

  // Every block adds the parts of its share of the tiles, in part order.
  ClusterBarrier<true>();
  if (warp < S::kTiles / S::kBlocks) {
    const int sum_tile = rank * (S::kTiles / S::kBlocks) + warp;
    float4 sum = LoadFromBlock(&partial[0][sum_tile][lane], 0);
#pragma unroll
    for (int part = 1; part < S::kParts; ++part) {
      const float4 v = LoadFromBlock(&partial[part / S::kBlocks][sum_tile][lane], part % S::kBlocks);
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    const int col = cluster_column + sum_tile * 16 + g;
    const int row = 2 * t;
    if (row < m) {
      out[static_cast<int64_t>(row) * n + col] = __float2bfloat16_rn(sum.x);
      out[static_cast<int64_t>(row) * n + col + 8] = __float2bfloat16_rn(sum.z);
    }
    if (row + 1 < m) {
      out[static_cast<int64_t>(row + 1) * n + col] = __float2bfloat16_rn(sum.y);
      out[static_cast<int64_t>(row + 1) * n + col + 8] = __float2bfloat16_rn(sum.w);
    }
  }
  // A block's shared memory must stay valid until the others have read it.
  ClusterBarrier<false>();
#endif
}

template <typename S>
bool Launch(const Params& p, cudaStream_t stream) {
  if (p.k != S::kK || p.n % (S::kTiles * 16) != 0) return false;
  constexpr auto kKernel = &ClusterTcGemvKernel<S>;
  static onnxruntime::cuda::CudaPerDeviceFlag runs_clusters;
  if (!runs_clusters.Get([kKernel](int device) {
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(S::kBlocks);
        config.blockDim = dim3(S::kThreads);
        int clusters = 0;
        const bool ok = onnxruntime::cuda::DeviceRunsSm90Kernels(device, kKernel) &&
                        cudaOccupancyMaxActiveClusters(&clusters, kKernel, &config) == cudaSuccess && clusters > 0;
        if (!ok) static_cast<void>(cudaGetLastError());
        return ok;
      })) {
    return false;
  }
  onnxruntime::cuda::PreferSharedMemory<ClusterTcGemvKernel<S>>();
  if (onnxruntime::cuda::LaunchKernel(kKernel, dim3(p.n / (S::kTiles * 16) * S::kBlocks), dim3(S::kThreads), stream,
                                      true, static_cast<const __nv_bfloat16*>(p.act),
                                      static_cast<const uint8_t*>(p.weight),
                                      static_cast<const __nv_bfloat16*>(p.scales), static_cast<__nv_bfloat16*>(p.out),
                                      p.m, p.n, p.groupsize) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return true;
}

// False without launching where the kernel does not apply or has not been measured to be faster.
inline bool LaunchClusterTcGemv(const Params& p, cudaStream_t stream) {
  const bool int8 = p.type == KernelType::BF16Int8Groupwise;
  if ((!int8 && p.type != KernelType::BF16Int4Groupwise) || !p.programmatic_launch || !p.constant_weights ||
      p.device_sm != 120 || p.m < 1 || p.m > 8 || p.n < 16 ||
      (p.groupsize != 32 && !(int8 && (p.groupsize == 64 || p.groupsize == 128))) || p.zeros || p.bias ||
      p.act_scale || p.apply_alpha_in_advance || p.alpha != 1.f || p.swiglu ||
      (reinterpret_cast<uintptr_t>(p.act) | reinterpret_cast<uintptr_t>(p.weight)) % 16 != 0) {
    return false;
  }
  if (p.n / 16 <= p.device_sm_count) {
    // Clusters of eight blocks for 128 columns.
    if (int8) return Launch<Shape<8, 8, 8, 8, 1, 8, 2>>(p, stream);  // K = 4096
    return Launch<Shape<4, 8, 8, 8, 1, 2, 2>>(p, stream) ||          // K = 2048
           Launch<Shape<4, 8, 8, 8, 1, 4, 2>>(p, stream) ||          // K = 4096
           Launch<Shape<4, 8, 8, 8, 1, 6, 2>>(p, stream);            // K = 6144
  }
  // Clusters of two blocks for 64 columns where the grid of the four-warp kernel needs more than three blocks per SM.
  if (!int8 && p.n / 16 > 3 * p.device_sm_count && p.n / 16 <= 5 * p.device_sm_count) {
    return Launch<Shape<4, 2, 4, 4, 1, 4, 3>>(p, stream);  // K = 2048
  }
  return false;
}

#endif  // defined(__CUDACC__)

}  // namespace onnxruntime::llm::kernels::fpA_intB_gemv::cluster_tc
