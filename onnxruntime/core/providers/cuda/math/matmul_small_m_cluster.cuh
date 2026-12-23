// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Small-M tensor-core GEMV for a 16-bit MatMul with a constant weight: C[M, N] = A[M, K] * B[K, N], M <= 8, all
// row-major. One thread block cluster per 32-column output tile; the cluster's CTAs split K evenly and every warp
// of a CTA takes 16-row k blocks. A warp step is an m16n8k16 MMA per 16 output columns with the weights as the A
// operand (16 columns x 16 k) and the activation rows as the B operand (16 k x 8 rows), so eight rows fill it.
// Lane (g = lane / 4, t = lane % 4) loads 8 bytes (columns 4g .. 4g+3) of B rows 2t, 2t+1, 2t+8 and 2t+9 of each
// k block and PRMT pairs consecutive k of one column; MMA tile 0 maps its rows g / g+8 to columns 4g / 4g+1 and
// tile 1 to 4g+2 / 4g+3, so no shared-memory transpose is needed.
//
// All of a CTA's weights are loaded before griddepcontrol.wait: under programmatic dependent launch they are read
// while the previous kernel finishes. The fp32 partials are reduced over warps, then over the cluster's CTAs
// through distributed shared memory, always in the same order, so the result is deterministic. There is no
// workspace, counter or second kernel.
#pragma once

#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <type_traits>

namespace onnxruntime {
namespace cuda {
namespace small_m_cluster {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxRows = 8;
constexpr int kTileN = 32;
constexpr int kMaxKb = 6;  // 16-row k blocks per warp

inline bool Supports(int m, int n, int k, int cluster) {
  // Power-of-two clusters split the 256 partials of a tile evenly.
  if (m < 1 || m > kMaxRows || n < kTileN || n % kTileN != 0 || cluster < 1 || cluster > 8 ||
      (cluster & (cluster - 1)) != 0) {
    return false;
  }
  if (k % (cluster * 16) != 0) return false;
  return (k / cluster / 16 + kWarps - 1) / kWarps <= kMaxKb;
}

template <typename T>
__device__ __forceinline__ void Mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  if constexpr (std::is_same_v<T, nv_bfloat16>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}

template <typename T>
__device__ __forceinline__ T FromFloat(float v) {
  if constexpr (std::is_same_v<T, nv_bfloat16>) {
    return __float2bfloat16(v);
  } else {
    return __float2half(v);
  }
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    SmallMGemvClusterKernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ c, int rows, int n,
                            int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const int cs = static_cast<int>(cluster.num_blocks());
  const int rank = static_cast<int>(cluster.block_rank());
  const int tile = static_cast<int>(blockIdx.x) / cs;
  const int kc = k / cs;
  const int nkb = kc / 16;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;

  // A dependent kernel reads only constants before it waits for this one, so it may start right away.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // B is a constant initializer, so it may be read before the producer of A has finished.
  const T* bp = b + static_cast<size_t>(rank * kc + 2 * t) * n + tile * kTileN + 4 * g;
  uint2 wv[kMaxKb][4];
#pragma unroll
  for (int i = 0; i < kMaxKb; ++i) {
    const int kb = warp + i * kWarps;
    if (kb < nkb) {
      const T* p = bp + static_cast<size_t>(kb) * 16 * n;
      wv[i][0] = __ldg(reinterpret_cast<const uint2*>(p));
      wv[i][1] = __ldg(reinterpret_cast<const uint2*>(p + n));
      wv[i][2] = __ldg(reinterpret_cast<const uint2*>(p + static_cast<size_t>(8) * n));
      wv[i][3] = __ldg(reinterpret_cast<const uint2*>(p + static_cast<size_t>(9) * n));
    }
  }
  // Announce that this CTA runs; the matching wait (before the first remote store) then costs nothing.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const bool a_valid = g < rows;
  const uint32_t* ap =
      reinterpret_cast<const uint32_t*>(a + static_cast<size_t>(a_valid ? g : 0) * k + rank * kc + 2 * t);
  float d[2][4] = {};
#pragma unroll
  for (int i = 0; i < kMaxKb; ++i) {
    const int kb = warp + i * kWarps;
    if (kb < nkb) {
      const uint32_t b0 = a_valid ? ap[kb * 8] : 0u;
      const uint32_t b1 = a_valid ? ap[kb * 8 + 4] : 0u;
      const uint32_t f0[4] = {__byte_perm(wv[i][0].x, wv[i][1].x, 0x5410), __byte_perm(wv[i][0].x, wv[i][1].x, 0x7632),
                              __byte_perm(wv[i][2].x, wv[i][3].x, 0x5410), __byte_perm(wv[i][2].x, wv[i][3].x, 0x7632)};
      const uint32_t f1[4] = {__byte_perm(wv[i][0].y, wv[i][1].y, 0x5410), __byte_perm(wv[i][0].y, wv[i][1].y, 0x7632),
                              __byte_perm(wv[i][2].y, wv[i][3].y, 0x5410), __byte_perm(wv[i][2].y, wv[i][3].y, 0x7632)};
      Mma<T>(d[0], f0, b0, b1);
      Mma<T>(d[1], f1, b0, b1);
    }
  }
  // Partials are indexed by (MMA tile, lane, fragment element): kThreads of them per CTA. CTA q of the cluster
  // owns partial indices [q * per, (q + 1) * per); every CTA stores its warp-reduced partials straight into the
  // owner's inbox (slot = source rank), so one cluster barrier separates the stores from the owner's sums.
  constexpr int kOut = 2 * 32 * 4;
  static_assert(kOut == kThreads, "one partial per thread");
  __shared__ float red[kWarps][kOut];
  __shared__ float inbox[kOut];
#pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) red[warp][(tt * 32 + lane) * 4 + j] = d[tt][j];
  }
  __syncthreads();
  const int per = kOut / cs;
  {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += red[w][threadIdx.x];
    const int owner = static_cast<int>(threadIdx.x) / per;
    const int slot = rank * per + static_cast<int>(threadIdx.x) % per;
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    *cluster.map_shared_rank(&inbox[slot], owner) = sum;
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

  // Sum the cluster's partials in rank order. Fragment element j of lane l in MMA tile tt is row
  // m = 2 * (l % 4) + (j & 1) of column 4 * (l / 4) + 2 * tt + (j >> 1).
  if (static_cast<int>(threadIdx.x) < per) {
    const int idx = rank * per + static_cast<int>(threadIdx.x);
    const int tt = idx / 128;
    const int l = (idx / 4) % 32;
    const int j = idx % 4;
    const int m = 2 * (l & 3) + (j & 1);
    if (m < rows) {
      float sum = 0.0f;
      for (int q = 0; q < cs; ++q) sum += inbox[q * per + threadIdx.x];
      c[static_cast<size_t>(m) * n + tile * kTileN + 4 * (l >> 2) + 2 * tt + (j >> 1)] = FromFloat<T>(sum);
    }
  }
#endif
}

// `pdl` launches with programmatic stream serialization; only valid when B is not written by earlier kernels.
template <typename T>
cudaError_t Launch(cudaStream_t stream, const T* a, const T* b, T* c, int m, int n, int k, int cluster, bool pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(n / kTileN * cluster));
  cfg.blockDim = dim3(kThreads);
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = static_cast<unsigned>(cluster);
  attrs[0].val.clusterDim.y = 1;
  attrs[0].val.clusterDim.z = 1;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = pdl ? 2 : 1;
  if (pdl) onnxruntime::cuda::PreferSharedMemory<SmallMGemvClusterKernel<T>>();
  return cudaLaunchKernelEx(&cfg, SmallMGemvClusterKernel<T>, a, b, c, m, n, k);
}

}  // namespace small_m_cluster
}  // namespace cuda
}  // namespace onnxruntime
