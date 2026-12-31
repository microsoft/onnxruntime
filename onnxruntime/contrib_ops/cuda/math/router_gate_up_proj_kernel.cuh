// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Skinny (M <= 8) 16-bit projection for a MoE layer that produces the router logits and the shared-expert
// gated activation in one kernel:
//   Y = X[M, K] * W[K, N], N = router + 2 * inter
//   router_out[M, router]  = T(Y[:, :router])
//   act_out[M, inter]      = Activation(T(Y[:, router : router + inter]), T(Y[:, router + inter :]))
// with T bfloat16 or float16 and Activation = SwiGLU.
//
// Tensor-core GEMV. The weights are the MMA "A" operand and the (up to 8) tokens are the "B" columns, so one
// m16n8k16 instruction covers 16 output columns x 8 tokens x 16 K. The MMA is free to sum the 16 K slots in any
// order as long as A and B agree, so slot pairs (2t, 2t + 1) / (2t + 8, 2t + 9) are mapped to rows of W that a lane
// loads with plain 16-byte vector loads (8 consecutive columns of four rows) and packs with byte permutes; no
// shared-memory staging or transposes are needed and every row segment a warp touches is 128 contiguous bytes.
//
// A cluster of kKSplit CTAs splits K and reduces through distributed shared memory in a fixed order, so the
// result is deterministic. By default (Params::pre_reduce) each CTA first sums its own warps, so a quarter of the
// partials crosses CTAs. Weight loads are issued before griddepcontrol.wait so that, when the launch uses
// programmatic dependent launch, they overlap the tail of the producer kernel: into registers for the first K
// iterations, as L2 prefetches for the others (see RouterGateUpProjKernel).
//
// This header only depends on the CUDA runtime so it can be benchmarked standalone.

#pragma once

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "contrib_ops/cuda/math/swiglu_activation.cuh"

namespace onnxruntime::contrib::cuda::router_gate_up {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kKSplit = 8;  // CTAs per cluster; also the maximum number of rows (one finalized per rank)
constexpr int kMaxRows = 8;
constexpr int kTilesPerCta = 2;  // 64-column MMA tiles per CTA (router: two router tiles; gated: gate and up)
constexpr int kWarpsPerTile = kWarps / kTilesPerCta;
constexpr int kTileCols = 64;
constexpr int kRouterUnit = kTilesPerCta * kTileCols;
constexpr int kGatedUnit = kTileCols;
constexpr int kKPerIter = 16 * kWarpsPerTile;  // K rows consumed per iteration by the warps of one tile
constexpr int kMaxIters = 5;

struct Params {
  const uint16_t* x;
  const uint16_t* w;
  const int8_t* w_shexp_q8;
  const __half* s_shexp_f16;
  uint16_t* router_out;
  uint16_t* act_out;
  int rows;
  int k;
  int n;
  int router;
  int inter;
  float limit;
  float alpha;
  float beta;
  // Half-tile kernel: clusters that fit on the device at once (ResidentHalfTileUnits). If there are more, the first
  // ones request the Q8 weights of those that start only when they exit. 0 if not known: no requests.
  int resident_units;
  // Sum each CTA's warps before the cross-CTA reduction (see RouterGateUpProjKernel).
  bool pre_reduce;
};

// Shapes the kernel handles; everything else must use the generic path. The kernel also needs `w` aligned to 16 bytes
// and `x` to 4 bytes (vector loads), which the caller checks.
inline bool Supports(int rows, int k, int router, int inter) {
  return rows >= 1 && rows <= kMaxRows && k > 0 && k % (kKSplit * kKPerIter) == 0 &&
         k / kKSplit / kKPerIter <= kMaxIters && router > 0 && router % kRouterUnit == 0 && inter > 0 &&
         inter % kGatedUnit == 0;
}

inline bool SupportsSm80(int rows, int k, int router, int inter) {
  return rows >= 1 && rows <= kMaxRows && k >= 256 && (k % 256) == 0 &&
         router >= 16 && (router % 16) == 0 && inter >= 8 && (inter % 8) == 0;
}

// Cluster `unit + resident_units` of the half-tile kernel starts when `unit` exits, so `unit` can request its Q8
// weights. The columns of kGatedUnitsPerLine gated clusters share a 128-byte line of a Q8 row, which one cluster
// requests for all of them. The first waiting cluster can share its line with running ones; those load only their own
// columns, so this line is requested as well. Returns the lines of a row that `unit` requests, or -1.
constexpr int kGatedUnitsPerLine = 4;
struct Q8Lines {
  int gate;
  int up;
};
__host__ __device__ constexpr Q8Lines RequestedQ8Lines(int unit, int resident_units, int router_units,
                                                       int gated_units) {
  const int waiting = unit + resident_units - router_units;
  if (waiting < 0 || waiting >= gated_units) return {-1, -1};
  const bool first = unit == 0 || waiting == 0;
  const int up = gated_units + waiting;  // the up columns of a row follow its gate columns
  return {first || waiting % kGatedUnitsPerLine == 0 ? waiting / kGatedUnitsPerLine : -1,
          first || up % kGatedUnitsPerLine == 0 ? up / kGatedUnitsPerLine : -1};
}

template <bool kBf16>
__device__ __forceinline__ float RoundToT(float v) {
  if constexpr (kBf16) {
    return __bfloat162float(__float2bfloat16_rn(v));
  } else {
    return __half2float(__float2half_rn(v));
  }
}

template <bool kBf16>
__device__ __forceinline__ uint16_t ToBits(float v) {
  if constexpr (kBf16) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
  } else {
    return __half_as_ushort(__float2half_rn(v));
  }
}

// Two values rounded to T and packed (low = a), with one paired conversion; the same bits as two ToBits calls.
template <bool kBf16>
__device__ __forceinline__ uint32_t ToBits2(float a, float b) {
  if constexpr (kBf16) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
  } else {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
  }
}

// Exact float of signed byte c (0..7) of q without I2F, a low-throughput conversion: the biased byte goes into the
// mantissa of 2^23, from which 2^23 + 128 is subtracted.
__device__ __forceinline__ float S8ToFloat(const uint2& q, int c) {
  const uint32_t w = (c < 4 ? q.x : q.y) ^ 0x80808080u;
  return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | static_cast<uint32_t>(c & 3))) - 8388736.0f;
}

__device__ __forceinline__ float S8ToFloat4(uint32_t q, int c) {
  const uint32_t w = q ^ 0x80808080u;
  return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | static_cast<uint32_t>(c & 3))) - 8388736.0f;
}

template <bool kBf16>
__device__ __forceinline__ void Mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  if constexpr (kBf16) {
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
// Clusters and programmatic dependent launch need sm_90. Device code generated from older PTX, including a JIT for a
// newer device, lands here, so the host launches this kernel only after checking the loaded image was built for sm_90+.
template <int NI, bool kBf16, int kPre>
__global__ void RouterGateUpProjKernel(Params) {}

template <int NI, bool kBf16, bool kRequests>
__global__ void RouterGateUpProjKernel32(Params) {}
#else
// The weights of the first kPre K iterations are loaded into registers before griddepcontrol.wait and those of the
// others are only prefetched into L2, then loaded right before their MMAs. With kPre < NI the kernel stays within 128
// registers, so a CTA fits on an SM next to one of the hyper-connection kernels that run before it; with all NI
// iterations in registers (206 registers at NI = 5) its clusters only found SMs as those kernels exited. The MMAs and
// their order are the same either way.
template <int NI, bool kBf16, int kPre>
__global__ void __launch_bounds__(kThreads, kPre < NI ? 2 : 1) __cluster_dims__(kKSplit, 1, 1)
    RouterGateUpProjKernel(Params p) {
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = static_cast<int>(cluster.block_rank());
  const int unit = blockIdx.x / kKSplit;
  const int router_units = p.router / kRouterUnit;
  const bool is_router = unit < router_units;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int ti = warp / kWarpsPerTile;
  const int wq = warp % kWarpsPerTile;
  const int g = lane >> 2;
  const int t = lane & 3;

  int tile_col;
  if (is_router) {
    tile_col = unit * kRouterUnit + ti * kTileCols;
  } else {
    tile_col = p.router + ti * p.inter + (unit - router_units) * kGatedUnit;
  }

  const int kc = p.k / kKSplit;
  const int k0 = rank * kc;
  const int col0 = tile_col + g * 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const bool dense_w = is_router || p.w_shexp_q8 == nullptr;
  const int w_stride = (p.w_shexp_q8 != nullptr) ? p.router : p.n;
  const int shexp_n = 2 * p.inter;
  const int sc_col0 = ti * p.inter + (unit - router_units) * kGatedUnit + g * 8;
  // The four 16-bit weight rows of K iteration `it` this lane feeds to its MMAs (dequantized for the Q8 shared
  // expert).
  auto fetch = [&](int it, uint4(&wq4)[4]) {
    const int r0 = k0 + (it * kWarpsPerTile + wq) * 16 + 2 * t;
    if (dense_w) {
      const uint16_t* base = p.w + static_cast<size_t>(r0) * w_stride + col0;
      wq4[0] = __ldg(reinterpret_cast<const uint4*>(base));
      wq4[1] = __ldg(reinterpret_cast<const uint4*>(base + w_stride));
      wq4[2] = __ldg(reinterpret_cast<const uint4*>(base + 8 * static_cast<size_t>(w_stride)));
      wq4[3] = __ldg(reinterpret_cast<const uint4*>(base + 9 * static_cast<size_t>(w_stride)));
    } else {
      const int8_t* qbase = p.w_shexp_q8 + static_cast<size_t>(r0) * shexp_n + sc_col0;
      const uint2 q_rows[4] = {
          __ldg(reinterpret_cast<const uint2*>(qbase)),
          __ldg(reinterpret_cast<const uint2*>(qbase + shexp_n)),
          __ldg(reinterpret_cast<const uint2*>(qbase + 8 * static_cast<size_t>(shexp_n))),
          __ldg(reinterpret_cast<const uint2*>(qbase + 9 * static_cast<size_t>(shexp_n))),
      };
      const uint4 sc_u4 = __ldg(
          reinterpret_cast<const uint4*>(p.s_shexp_f16 + static_cast<size_t>(r0 >> 5) * shexp_n + sc_col0));
      const __half* sh = reinterpret_cast<const __half*>(&sc_u4);
      float sf[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) sf[m] = __half2float(sh[m]);
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        uint32_t packed[4];
#pragma unroll
        for (int m = 0; m < 8; m += 2) {
          packed[m / 2] = ToBits2<kBf16>(S8ToFloat(q_rows[rr], m) * sf[m], S8ToFloat(q_rows[rr], m + 1) * sf[m + 1]);
        }
        wq4[rr] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
      }
    }
  };

  uint4 wv[kPre][4];
#pragma unroll
  for (int it = 0; it < kPre; ++it) fetch(it, wv[it]);
#pragma unroll
  for (int it = kPre; it < NI; ++it) {
    // One lane per row segment group pulls the rows of the later iterations into L2.
    if (g == 0) {
      const int r0 = k0 + (it * kWarpsPerTile + wq) * 16 + 2 * t;
      const void* rows[4];
      if (dense_w) {
        const uint16_t* base = p.w + static_cast<size_t>(r0) * w_stride + tile_col;
        rows[0] = base;
        rows[1] = base + w_stride;
        rows[2] = base + 8 * static_cast<size_t>(w_stride);
        rows[3] = base + 9 * static_cast<size_t>(w_stride);
      } else {
        const int8_t* qbase = p.w_shexp_q8 + static_cast<size_t>(r0) * shexp_n + sc_col0;
        rows[0] = qbase;
        rows[1] = qbase + shexp_n;
        rows[2] = qbase + 8 * static_cast<size_t>(shexp_n);
        rows[3] = qbase + 9 * static_cast<size_t>(shexp_n);
      }
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) asm volatile("prefetch.global.L2 [%0];" ::"l"(rows[rr]));
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  uint32_t xb[NI][2];
#pragma unroll
  for (int it = 0; it < NI; ++it) {
    const int kb = k0 + (it * kWarpsPerTile + wq) * 16 + 2 * t;
    uint32_t b0 = 0, b1 = 0;
    if (g < p.rows) {
      const uint16_t* xr = p.x + static_cast<size_t>(g) * p.k + kb;
      b0 = *reinterpret_cast<const uint32_t*>(xr);
      b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
    }
    xb[it][0] = b0;
    xb[it][1] = b1;
  }

  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[j][c] = 0.0f;
  }

#pragma unroll
  for (int it = 0; it < NI; ++it) {
    uint4 cur[4];
    if (it < kPre) {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) cur[rr] = wv[it < kPre ? it : 0][rr];
    } else {
      fetch(it, cur);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t v0 = (&cur[0].x)[j];
      const uint32_t v1 = (&cur[1].x)[j];
      const uint32_t v2 = (&cur[2].x)[j];
      const uint32_t v3 = (&cur[3].x)[j];
      const uint32_t a[4] = {__byte_perm(v0, v1, 0x5410), __byte_perm(v0, v1, 0x7632), __byte_perm(v2, v3, 0x5410),
                             __byte_perm(v2, v3, 0x7632)};
      Mma16816<kBf16>(acc[j], a, xb[it][0], xb[it][1]);
    }
  }

  __shared__ float red[kTilesPerCta][kWarpsPerTile][kMaxRows][kTileCols];
  // With p.pre_reduce: each CTA's sum over its warps, [token][tile][column].
  __shared__ float red_cta[kMaxRows][kTilesPerCta][kTileCols];

  // acc[j][0..1]: column g * 8 + 2j, tokens 2t / 2t + 1; acc[j][2..3]: column g * 8 + 2j + 1.
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = g * 8 + 2 * j;
    red[ti][wq][2 * t][c] = acc[j][0];
    red[ti][wq][2 * t + 1][c] = acc[j][1];
    red[ti][wq][2 * t][c + 1] = acc[j][2];
    red[ti][wq][2 * t + 1][c + 1] = acc[j][3];
  }
  if (p.pre_reduce) {
    // Remote shared-memory reads are slow on sm_120 (about 3.5 us for the 16 KB of partials per CTA), so the warps
    // of a tile are summed locally first and only a quarter of the data crosses CTAs. This changes the order of the
    // fp32 sum (CTA partials of four warps each, then the eight ranks) but not its terms.
    __syncthreads();
    for (int idx = tid; idx < p.rows * kTilesPerCta * kTileCols; idx += kThreads) {
      const int token = idx / (kTilesPerCta * kTileCols);
      const int tile = (idx / kTileCols) % kTilesPerCta;
      const int c = idx % kTileCols;
      float s = 0.0f;
#pragma unroll
      for (int q = 0; q < kWarpsPerTile; ++q) s += red[tile][q][token][c];
      red_cta[token][tile][c] = s;
    }
  }
  cluster.sync();

  // Rank r finalizes token r: it sums the K slices of every warp of every CTA in the cluster in a fixed order.
  const int tok = rank;
  if (tok < p.rows) {
    const float* parts[kKSplit];
    const float* parts_cta[kKSplit];
#pragma unroll
    for (int r = 0; r < kKSplit; ++r) {
      parts[r] = cluster.map_shared_rank(&red[0][0][0][0], r);
      parts_cta[r] = cluster.map_shared_rank(&red_cta[0][0][0], r);
    }
    auto slice = [&](int tile, int c) {
      float s = 0.0f;
      if (p.pre_reduce) {
#pragma unroll
        for (int r = 0; r < kKSplit; ++r) s += parts_cta[r][(tok * kTilesPerCta + tile) * kTileCols + c];
        return s;
      }
#pragma unroll
      for (int r = 0; r < kKSplit; ++r) {
#pragma unroll
        for (int q = 0; q < kWarpsPerTile; ++q) {
          s += parts[r][((tile * kWarpsPerTile + q) * kMaxRows + tok) * kTileCols + c];
        }
      }
      return s;
    };
    if (is_router) {
      if (tid < kRouterUnit) {
        const float s = slice(tid / kTileCols, tid % kTileCols);
        p.router_out[static_cast<size_t>(tok) * p.router + unit * kRouterUnit + tid] = ToBits<kBf16>(s);
      }
    } else if (tid < kGatedUnit) {
      const float gate = slice(0, tid);
      const float up = slice(1, tid);
      const float val =
          SwiGluActivation(RoundToT<kBf16>(gate), RoundToT<kBf16>(up), p.limit, p.alpha, p.beta);
      p.act_out[static_cast<size_t>(tok) * p.inter + (unit - router_units) * kGatedUnit + tid] = ToBits<kBf16>(val);
    }
  }
  // No CTA may exit while a peer still reads its partials. Every remote read above was consumed before this
  // point, so the arrive needs no release fence (which would wait for the output stores just issued).
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}

// Half-tile (32-column) variant doubling CTA count (e.g. 80 -> 160 CTAs for router=256, inter=512 on 170-SM GPUs),
// halving SMEM and register pressure so all NI iterations preload into registers at >=2 CTAs/SM.
// kRequests: running clusters request the Q8 weights of waiting ones (RequestedQ8Lines). This is a kernel of its own,
// so devices that hold all clusters at once run the code without the requests.
template <int NI, bool kBf16, bool kRequests>
__global__ void __launch_bounds__(kThreads, 2) __cluster_dims__(kKSplit, 1, 1)
    RouterGateUpProjKernel32(Params p) {
  constexpr int kHalfTileCols = 32;
  constexpr int kHalfRouterUnit = kTilesPerCta * kHalfTileCols;  // 64
  constexpr int kHalfGatedUnit = kHalfTileCols;                  // 32
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = static_cast<int>(cluster.block_rank());
  const int unit = blockIdx.x / kKSplit;
  const int router_units = p.router / kHalfRouterUnit;
  const bool is_router = unit < router_units;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int ti = warp / kWarpsPerTile;
  const int wq = warp % kWarpsPerTile;
  const int g = lane >> 2;
  const int t = lane & 3;

  int tile_col;
  if (is_router) {
    tile_col = unit * kHalfRouterUnit + ti * kHalfTileCols;
  } else {
    tile_col = p.router + ti * p.inter + (unit - router_units) * kHalfGatedUnit;
  }

  const int kc = p.k / kKSplit;
  const int k0 = rank * kc;
  const int col0 = tile_col + g * 4;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const bool dense_w = is_router || p.w_shexp_q8 == nullptr;
  const int w_stride = (p.w_shexp_q8 != nullptr) ? p.router : p.n;
  const int shexp_n = 2 * p.inter;
  const int sc_col0 = ti * p.inter + (unit - router_units) * kHalfGatedUnit + g * 4;

  // Before this CTA's own loads: next to them, the requests would raise the register count of the kernel, and fewer
  // CTAs would fit on an SM.
  if constexpr (kRequests) {
    constexpr int kLineBytes = kGatedUnitsPerLine * kHalfGatedUnit;
    static_assert(kLineBytes == 128);
    const Q8Lines lines = RequestedQ8Lines(unit, p.resident_units, router_units, p.inter / kHalfGatedUnit);
    if (lines.gate >= 0 || lines.up >= 0) {
      for (int row = k0 + tid; row < k0 + kc; row += kThreads) {
        const int8_t* q = p.w_shexp_q8 + static_cast<size_t>(row) * shexp_n;
        if (lines.gate >= 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(q + lines.gate * kLineBytes));
        if (lines.up >= 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(q + lines.up * kLineBytes));
      }
    }
  }

  uint2 wv[NI][4];
#pragma unroll
  for (int it = 0; it < NI; ++it) {
    const int r0 = k0 + (it * kWarpsPerTile + wq) * 16 + 2 * t;
    if (dense_w) {
      const uint16_t* base = p.w + static_cast<size_t>(r0) * w_stride + col0;
      wv[it][0] = __ldg(reinterpret_cast<const uint2*>(base));
      wv[it][1] = __ldg(reinterpret_cast<const uint2*>(base + w_stride));
      wv[it][2] = __ldg(reinterpret_cast<const uint2*>(base + 8 * static_cast<size_t>(w_stride)));
      wv[it][3] = __ldg(reinterpret_cast<const uint2*>(base + 9 * static_cast<size_t>(w_stride)));
    } else {
      const int8_t* qbase = p.w_shexp_q8 + static_cast<size_t>(r0) * shexp_n + sc_col0;
      const uint32_t q_rows[4] = {
          __ldg(reinterpret_cast<const uint32_t*>(qbase)),
          __ldg(reinterpret_cast<const uint32_t*>(qbase + shexp_n)),
          __ldg(reinterpret_cast<const uint32_t*>(qbase + 8 * static_cast<size_t>(shexp_n))),
          __ldg(reinterpret_cast<const uint32_t*>(qbase + 9 * static_cast<size_t>(shexp_n))),
      };
      const uint2 sc_u2 = __ldg(
          reinterpret_cast<const uint2*>(p.s_shexp_f16 + static_cast<size_t>(r0 >> 5) * shexp_n + sc_col0));
      const __half* sh = reinterpret_cast<const __half*>(&sc_u2);
      float sf[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) sf[m] = __half2float(sh[m]);
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const uint32_t p0 = ToBits2<kBf16>(S8ToFloat4(q_rows[rr], 0) * sf[0], S8ToFloat4(q_rows[rr], 1) * sf[1]);
        const uint32_t p1 = ToBits2<kBf16>(S8ToFloat4(q_rows[rr], 2) * sf[2], S8ToFloat4(q_rows[rr], 3) * sf[3]);
        wv[it][rr] = make_uint2(p0, p1);
      }
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  uint32_t xb[NI][2];
#pragma unroll
  for (int it = 0; it < NI; ++it) {
    const int kb = k0 + (it * kWarpsPerTile + wq) * 16 + 2 * t;
    uint32_t b0 = 0, b1 = 0;
    if (g < p.rows) {
      const uint16_t* xr = p.x + static_cast<size_t>(g) * p.k + kb;
      b0 = *reinterpret_cast<const uint32_t*>(xr);
      b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
    }
    xb[it][0] = b0;
    xb[it][1] = b1;
  }

  float acc[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[j][c] = 0.0f;
  }

#pragma unroll
  for (int it = 0; it < NI; ++it) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t v0 = j == 0 ? wv[it][0].x : wv[it][0].y;
      const uint32_t v1 = j == 0 ? wv[it][1].x : wv[it][1].y;
      const uint32_t v2 = j == 0 ? wv[it][2].x : wv[it][2].y;
      const uint32_t v3 = j == 0 ? wv[it][3].x : wv[it][3].y;
      const uint32_t a[4] = {__byte_perm(v0, v1, 0x5410), __byte_perm(v0, v1, 0x7632), __byte_perm(v2, v3, 0x5410),
                             __byte_perm(v2, v3, 0x7632)};
      Mma16816<kBf16>(acc[j], a, xb[it][0], xb[it][1]);
    }
  }

  __shared__ float red[kTilesPerCta][kWarpsPerTile][kMaxRows][kHalfTileCols];
  __shared__ float red_cta[kMaxRows][kTilesPerCta][kHalfTileCols];

#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = g * 4 + 2 * j;
    red[ti][wq][2 * t][c] = acc[j][0];
    red[ti][wq][2 * t + 1][c] = acc[j][1];
    red[ti][wq][2 * t][c + 1] = acc[j][2];
    red[ti][wq][2 * t + 1][c + 1] = acc[j][3];
  }
  if (p.pre_reduce) {
    __syncthreads();
    for (int idx = tid; idx < p.rows * kTilesPerCta * kHalfTileCols; idx += kThreads) {
      const int token = idx / (kTilesPerCta * kHalfTileCols);
      const int tile = (idx / kHalfTileCols) % kTilesPerCta;
      const int c = idx % kHalfTileCols;
      float s = 0.0f;
#pragma unroll
      for (int q = 0; q < kWarpsPerTile; ++q) s += red[tile][q][token][c];
      red_cta[token][tile][c] = s;
    }
  }
  cluster.sync();

  const int tok = rank;
  if (tok < p.rows) {
    const float* parts[kKSplit];
    const float* parts_cta[kKSplit];
#pragma unroll
    for (int r = 0; r < kKSplit; ++r) {
      parts[r] = cluster.map_shared_rank(&red[0][0][0][0], r);
      parts_cta[r] = cluster.map_shared_rank(&red_cta[0][0][0], r);
    }
    auto slice = [&](int tile, int c) {
      float s = 0.0f;
      if (p.pre_reduce) {
#pragma unroll
        for (int r = 0; r < kKSplit; ++r) s += parts_cta[r][(tok * kTilesPerCta + tile) * kHalfTileCols + c];
        return s;
      }
#pragma unroll
      for (int r = 0; r < kKSplit; ++r) {
#pragma unroll
        for (int q = 0; q < kWarpsPerTile; ++q) {
          s += parts[r][((tile * kWarpsPerTile + q) * kMaxRows + tok) * kHalfTileCols + c];
        }
      }
      return s;
    };
    if (is_router) {
      if (tid < kHalfRouterUnit) {
        const float s = slice(tid / kHalfTileCols, tid % kHalfTileCols);
        p.router_out[static_cast<size_t>(tok) * p.router + unit * kHalfRouterUnit + tid] = ToBits<kBf16>(s);
      }
    } else if (tid < kHalfGatedUnit) {
      const float gate = slice(0, tid);
      const float up = slice(1, tid);
      const float val =
          SwiGluActivation(RoundToT<kBf16>(gate), RoundToT<kBf16>(up), p.limit, p.alpha, p.beta);
      p.act_out[static_cast<size_t>(tok) * p.inter + (unit - router_units) * kHalfGatedUnit + tid] = ToBits<kBf16>(val);
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}
#endif

// Clusters of the half-tile kernel for K = `k` that the current device holds at once, or 0 if the runtime cannot tell.
// The SM count alone does not give this: the registers of the compiled kernel limit the CTAs per SM, and a cluster
// cannot span GPCs.
template <bool kBf16>
inline int ResidentHalfTileUnits(int k) {
  const auto query = [](auto kernel) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(kKSplit, 1, 1);
    config.blockDim = dim3(kThreads, 1, 1);
    int clusters = 0;
    if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &config) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    return clusters;
  };
  switch (k / kKSplit / kKPerIter) {
    case 1:
      return query(RouterGateUpProjKernel32<1, kBf16, true>);
    case 2:
      return query(RouterGateUpProjKernel32<2, kBf16, true>);
    case 3:
      return query(RouterGateUpProjKernel32<3, kBf16, true>);
    case 4:
      return query(RouterGateUpProjKernel32<4, kBf16, true>);
    default:
      return query(RouterGateUpProjKernel32<5, kBf16, true>);
  }
}

template <int NI, bool kBf16, int kPre>
inline cudaError_t LaunchIters(const Params& p, cudaStream_t stream, bool use_pdl) {
  const int units = p.router / kRouterUnit + p.inter / kGatedUnit;
  cudaLaunchConfig_t config = {};
  config.blockDim = dim3(kThreads, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = use_pdl ? 1 : 0;
  if (units * kKSplit < 128) {
    const int half_units = 2 * units;
    config.gridDim = dim3(half_units * kKSplit, 1, 1);
    if (p.w_shexp_q8 != nullptr && p.resident_units > 0 && p.resident_units < half_units) {
      return cudaLaunchKernelEx(&config, RouterGateUpProjKernel32<NI, kBf16, true>, p);
    }
    return cudaLaunchKernelEx(&config, RouterGateUpProjKernel32<NI, kBf16, false>, p);
  }
  config.gridDim = dim3(units * kKSplit, 1, 1);
  return cudaLaunchKernelEx(&config, RouterGateUpProjKernel<NI, kBf16, kPre>, p);
}

// preload_iters: how many K iterations' weights go into registers before the wait (clamped to the iteration count;
// 0 = all, the previous behavior). Values above 2 fall back to all.
template <int NI, bool kBf16>
inline cudaError_t LaunchItersPre(const Params& p, cudaStream_t stream, bool use_pdl, int preload_iters) {
  if constexpr (NI > 2) {
    if (preload_iters == 1) return LaunchIters<NI, kBf16, 1>(p, stream, use_pdl);
    if (preload_iters == 2) return LaunchIters<NI, kBf16, 2>(p, stream, use_pdl);
  }
  return LaunchIters<NI, kBf16, NI>(p, stream, use_pdl);
}

template <bool kBf16>
inline cudaError_t LaunchT(const Params& p, cudaStream_t stream, bool use_pdl, int preload_iters) {
  switch (p.k / kKSplit / kKPerIter) {
    case 1:
      return LaunchItersPre<1, kBf16>(p, stream, use_pdl, preload_iters);
    case 2:
      return LaunchItersPre<2, kBf16>(p, stream, use_pdl, preload_iters);
    case 3:
      return LaunchItersPre<3, kBf16>(p, stream, use_pdl, preload_iters);
    case 4:
      return LaunchItersPre<4, kBf16>(p, stream, use_pdl, preload_iters);
    default:
      return LaunchItersPre<5, kBf16>(p, stream, use_pdl, preload_iters);
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <bool kBf16>
__global__ void RouterGateUpProjSm80Kernel(Params) {}
template <bool kBf16, int kSplit>
__global__ void RouterGateUpProjSm80Split32Kernel(Params, float*, unsigned int*) {}
#else
// 32-col, 100% L2-sector-coalesced split-K SM 8.0+ Tensor-Core fused decode kernel.
// Deterministic fixed-order L2 partial reduction via self-resetting per-unit atomic counter (CUDA-Graph safe).
template <bool kBf16, int kSplit>
__global__ void __launch_bounds__(128, 4) RouterGateUpProjSm80Split32Kernel(
    Params p, float* __restrict__ partials, unsigned int* __restrict__ counters) {
  constexpr int kCols = 32;
  constexpr int kWarpsB = 4;
  const int unit = static_cast<int>(blockIdx.x);
  const int rank = static_cast<int>(blockIdx.y);
  const int router_units = p.router >> 5;
  const bool is_router = unit < router_units;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int kc = p.k / (kSplit * kWarpsB);
  const int k_start = (rank * kWarpsB + warp) * kc;
  const int k_end = k_start + kc;

  float acc0[2][4] = {};
  float acc1[2][4] = {};

  if (is_router) {
    const int tile_col = unit * kCols;
    const int w_stride = (p.w_shexp_q8 != nullptr) ? p.router : p.n;
    const int col0 = tile_col + g * 4;
    for (int k0 = k_start; k0 < k_end; k0 += 16) {
      const int r0 = k0 + t * 2;
      const uint16_t* base = p.w + static_cast<size_t>(r0) * w_stride + col0;
      const uint2 w0 = __ldg(reinterpret_cast<const uint2*>(base));
      const uint2 w1 = __ldg(reinterpret_cast<const uint2*>(base + w_stride));
      const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(base + 8 * static_cast<size_t>(w_stride)));
      const uint2 w3 = __ldg(reinterpret_cast<const uint2*>(base + 9 * static_cast<size_t>(w_stride)));
      uint32_t b0 = 0, b1 = 0;
      if (g < p.rows) {
        const uint16_t* xr = p.x + static_cast<size_t>(g) * p.k + r0;
        b0 = *reinterpret_cast<const uint32_t*>(xr);
        b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
      }
      const uint32_t a0[4] = {__byte_perm(w0.x, w1.x, 0x5410), __byte_perm(w0.x, w1.x, 0x7632),
                              __byte_perm(w2.x, w3.x, 0x5410), __byte_perm(w2.x, w3.x, 0x7632)};
      const uint32_t a1[4] = {__byte_perm(w0.y, w1.y, 0x5410), __byte_perm(w0.y, w1.y, 0x7632),
                              __byte_perm(w2.y, w3.y, 0x5410), __byte_perm(w2.y, w3.y, 0x7632)};
      Mma16816<kBf16>(acc0[0], a0, b0, b1);
      Mma16816<kBf16>(acc0[1], a1, b0, b1);
    }
  } else {
    const int g_unit = unit - router_units;
    const int c_base = g_unit * kCols;
    const int sc_col_g = c_base + g * 4;
    const int sc_col_u = p.inter + sc_col_g;
    const int shexp_n = p.inter * 2;
    for (int k0 = k_start; k0 < k_end; k0 += 32) {
      const size_t sc_row = static_cast<size_t>(k0 >> 5) * shexp_n;
      const uint2 sg_u2 = __ldg(reinterpret_cast<const uint2*>(p.s_shexp_f16 + sc_row + sc_col_g));
      const uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(p.s_shexp_f16 + sc_row + sc_col_u));
      const __half* sgh = reinterpret_cast<const __half*>(&sg_u2);
      const __half* suh = reinterpret_cast<const __half*>(&su_u2);
      float sg[4], su[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        sg[m] = __half2float(sgh[m]);
        su[m] = __half2float(suh[m]);
      }
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int r0 = k0 + s * 16 + t * 2;
        uint32_t b0 = 0, b1 = 0;
        if (g < p.rows) {
          const uint16_t* xr = p.x + static_cast<size_t>(g) * p.k + r0;
          b0 = *reinterpret_cast<const uint32_t*>(xr);
          b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
        }
        {
          const int8_t* qb = p.w_shexp_q8 + static_cast<size_t>(r0) * shexp_n + sc_col_g;
          const uint32_t qs[4] = {
              __ldg(reinterpret_cast<const uint32_t*>(qb)),
              __ldg(reinterpret_cast<const uint32_t*>(qb + shexp_n)),
              __ldg(reinterpret_cast<const uint32_t*>(qb + 8 * static_cast<size_t>(shexp_n))),
              __ldg(reinterpret_cast<const uint32_t*>(qb + 9 * static_cast<size_t>(shexp_n))),
          };
          uint2 wv[4];
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            wv[rr] = make_uint2(ToBits2<kBf16>(S8ToFloat4(qs[rr], 0) * sg[0], S8ToFloat4(qs[rr], 1) * sg[1]),
                                ToBits2<kBf16>(S8ToFloat4(qs[rr], 2) * sg[2], S8ToFloat4(qs[rr], 3) * sg[3]));
          }
          const uint32_t a0[4] = {__byte_perm(wv[0].x, wv[1].x, 0x5410), __byte_perm(wv[0].x, wv[1].x, 0x7632),
                                  __byte_perm(wv[2].x, wv[3].x, 0x5410), __byte_perm(wv[2].x, wv[3].x, 0x7632)};
          const uint32_t a1[4] = {__byte_perm(wv[0].y, wv[1].y, 0x5410), __byte_perm(wv[0].y, wv[1].y, 0x7632),
                                  __byte_perm(wv[2].y, wv[3].y, 0x5410), __byte_perm(wv[2].y, wv[3].y, 0x7632)};
          Mma16816<kBf16>(acc0[0], a0, b0, b1);
          Mma16816<kBf16>(acc0[1], a1, b0, b1);
        }
        {
          const int8_t* qb = p.w_shexp_q8 + static_cast<size_t>(r0) * shexp_n + sc_col_u;
          const uint32_t qs[4] = {
              __ldg(reinterpret_cast<const uint32_t*>(qb)),
              __ldg(reinterpret_cast<const uint32_t*>(qb + shexp_n)),
              __ldg(reinterpret_cast<const uint32_t*>(qb + 8 * static_cast<size_t>(shexp_n))),
              __ldg(reinterpret_cast<const uint32_t*>(qb + 9 * static_cast<size_t>(shexp_n))),
          };
          uint2 wv[4];
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            wv[rr] = make_uint2(ToBits2<kBf16>(S8ToFloat4(qs[rr], 0) * su[0], S8ToFloat4(qs[rr], 1) * su[1]),
                                ToBits2<kBf16>(S8ToFloat4(qs[rr], 2) * su[2], S8ToFloat4(qs[rr], 3) * su[3]));
          }
          const uint32_t a0[4] = {__byte_perm(wv[0].x, wv[1].x, 0x5410), __byte_perm(wv[0].x, wv[1].x, 0x7632),
                                  __byte_perm(wv[2].x, wv[3].x, 0x5410), __byte_perm(wv[2].x, wv[3].x, 0x7632)};
          const uint32_t a1[4] = {__byte_perm(wv[0].y, wv[1].y, 0x5410), __byte_perm(wv[0].y, wv[1].y, 0x7632),
                                  __byte_perm(wv[2].y, wv[3].y, 0x5410), __byte_perm(wv[2].y, wv[3].y, 0x7632)};
          Mma16816<kBf16>(acc1[0], a0, b0, b1);
          Mma16816<kBf16>(acc1[1], a1, b0, b1);
        }
      }
    }
  }

  __shared__ float red[2][kWarpsB][kMaxRows][kCols];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = g * 4 + 2 * j;
    red[0][warp][2 * t][c] = acc0[j][0];
    red[0][warp][2 * t + 1][c] = acc0[j][1];
    red[0][warp][2 * t][c + 1] = acc0[j][2];
    red[0][warp][2 * t + 1][c + 1] = acc0[j][3];
    if (!is_router) {
      red[1][warp][2 * t][c] = acc1[j][0];
      red[1][warp][2 * t + 1][c] = acc1[j][1];
      red[1][warp][2 * t][c + 1] = acc1[j][2];
      red[1][warp][2 * t + 1][c + 1] = acc1[j][3];
    }
  }
  __syncthreads();

  const int out_elems = p.rows * kCols;
  const int rank_stride = 2 * out_elems;
  const int unit_stride = kSplit * rank_stride;
  float* my_part = partials + static_cast<size_t>(unit) * unit_stride + rank * rank_stride;
  const int n_elems = (is_router ? 1 : 2) * out_elems;
  for (int idx = tid; idx < n_elems; idx += 128) {
    const int tile = idx / out_elems;
    const int rem = idx - tile * out_elems;
    const int tok = rem >> 5;
    const int c = rem & 31;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarpsB; ++w) s += red[tile][w][tok][c];
    my_part[idx] = s;
  }
  __threadfence();
  __syncthreads();

  __shared__ bool is_last;
  if (tid == 0) {
    const unsigned int arrived = atomicAdd(&counters[unit], 1u) + 1u;
    is_last = (arrived == static_cast<unsigned int>(kSplit));
  }
  __syncthreads();
  if (!is_last) return;

  float* unit_base = partials + static_cast<size_t>(unit) * unit_stride;
  for (int idx = tid; idx < out_elems; idx += 128) {
    const int tok = idx >> 5;
    const int c = idx & 31;
    if (is_router) {
      float s = 0.0f;
#pragma unroll
      for (int r = 0; r < kSplit; ++r) s += __ldcg(unit_base + r * rank_stride + idx);
      p.router_out[static_cast<size_t>(tok) * p.router + unit * kCols + c] = ToBits<kBf16>(s);
    } else {
      float gate = 0.0f;
      float up = 0.0f;
#pragma unroll
      for (int r = 0; r < kSplit; ++r) {
        const float* rp = unit_base + r * rank_stride;
        gate += __ldcg(rp + idx);
        up += __ldcg(rp + out_elems + idx);
      }
      const float val = SwiGluActivation(RoundToT<kBf16>(gate), RoundToT<kBf16>(up), p.limit, p.alpha, p.beta);
      p.act_out[static_cast<size_t>(tok) * p.inter + (unit - router_units) * kCols + c] = ToBits<kBf16>(val);
    }
  }
  __syncthreads();
  if (tid == 0) counters[unit] = 0u;
}

// Non-cluster SM 8.0+ Tensor-Core fused decode kernel (8 warps per CTA reducing K in shared memory):
// - Router units (16 cols/CTA): 1 m16n8k16 per K=16 step with 32B coalesced BF16/FP16 loads.
// - Gated units (8 gate + 8 up cols/CTA): 1 m16n8k16 per K=16 step holding gate in rows 0..7 and up in rows 8..15,
//   fusing SwiGLU in-register with optional INT8 shared-expert weights (w_shexp_q8, 32-row FP16 scales).
template <bool kBf16>
__global__ void __launch_bounds__(kThreads, 4) RouterGateUpProjSm80Kernel(Params p) {
  const int unit = static_cast<int>(blockIdx.x);
  const int router_units = p.router >> 4;
  const bool is_router = unit < router_units;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int kc = p.k >> 3;  // k is a multiple of 256 -> kc is a multiple of 32
  const int k_start = warp * kc;
  const int k_end = k_start + kc;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (is_router) {
    const int tile_col = unit << 4;
    const int w_stride = (p.w_shexp_q8 != nullptr) ? p.router : p.n;
    const int col0 = tile_col + (g << 1);
    for (int k0 = k_start; k0 < k_end; k0 += 16) {
      const int r0 = k0 + (t << 1);
      const uint16_t* base = p.w + static_cast<size_t>(r0) * w_stride + col0;
      const uint32_t v0 = __ldg(reinterpret_cast<const uint32_t*>(base));
      const uint32_t v1 = __ldg(reinterpret_cast<const uint32_t*>(base + w_stride));
      const uint32_t v2 = __ldg(reinterpret_cast<const uint32_t*>(base + 8 * static_cast<size_t>(w_stride)));
      const uint32_t v3 = __ldg(reinterpret_cast<const uint32_t*>(base + 9 * static_cast<size_t>(w_stride)));
      const uint32_t a[4] = {
          __byte_perm(v0, v1, 0x5410),
          __byte_perm(v0, v1, 0x7632),
          __byte_perm(v2, v3, 0x5410),
          __byte_perm(v2, v3, 0x7632),
      };
      uint32_t b0 = 0, b1 = 0;
      if (g < p.rows) {
        const uint16_t* xr = p.x + static_cast<size_t>(g) * p.k + r0;
        b0 = *reinterpret_cast<const uint32_t*>(xr);
        b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
      }
      Mma16816<kBf16>(acc, a, b0, b1);
    }
  } else {
    const int c_base = (unit - router_units) << 3;
    const int gate_col = c_base + g;
    const int up_col = p.inter + gate_col;
    if (p.w_shexp_q8 != nullptr) {
      const int shexp_n = p.inter << 1;
      for (int k0 = k_start; k0 < k_end; k0 += 32) {
        const size_t sc_row = static_cast<size_t>(k0 >> 5) * shexp_n;
        const float sg = __half2float(__ldg(p.s_shexp_f16 + sc_row + gate_col));
        const float su = __half2float(__ldg(p.s_shexp_f16 + sc_row + up_col));
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int r0 = k0 + (s << 4) + (t << 1);
          const int8_t* qg = p.w_shexp_q8 + static_cast<size_t>(r0) * shexp_n + gate_col;
          const int8_t* qu = p.w_shexp_q8 + static_cast<size_t>(r0) * shexp_n + up_col;
          const uint32_t a[4] = {
              ToBits2<kBf16>(static_cast<float>(__ldg(qg)) * sg, static_cast<float>(__ldg(qg + shexp_n)) * sg),
              ToBits2<kBf16>(static_cast<float>(__ldg(qu)) * su, static_cast<float>(__ldg(qu + shexp_n)) * su),
              ToBits2<kBf16>(static_cast<float>(__ldg(qg + 8 * static_cast<size_t>(shexp_n))) * sg,
                             static_cast<float>(__ldg(qg + 9 * static_cast<size_t>(shexp_n))) * sg),
              ToBits2<kBf16>(static_cast<float>(__ldg(qu + 8 * static_cast<size_t>(shexp_n))) * su,
                             static_cast<float>(__ldg(qu + 9 * static_cast<size_t>(shexp_n))) * su),
          };
          uint32_t b0 = 0, b1 = 0;
          if (g < p.rows) {
            const uint16_t* xr = p.x + static_cast<size_t>(g) * p.k + r0;
            b0 = *reinterpret_cast<const uint32_t*>(xr);
            b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
          }
          Mma16816<kBf16>(acc, a, b0, b1);
        }
      }
    } else {
      for (int k0 = k_start; k0 < k_end; k0 += 16) {
        const int r0 = k0 + (t << 1);
        const uint16_t* wg = p.w + static_cast<size_t>(r0) * p.n + p.router + gate_col;
        const uint16_t* wu = p.w + static_cast<size_t>(r0) * p.n + p.router + up_col;
        const uint32_t a[4] = {
            static_cast<uint32_t>(__ldg(wg)) | (static_cast<uint32_t>(__ldg(wg + p.n)) << 16),
            static_cast<uint32_t>(__ldg(wu)) | (static_cast<uint32_t>(__ldg(wu + p.n)) << 16),
            static_cast<uint32_t>(__ldg(wg + 8 * static_cast<size_t>(p.n))) |
                (static_cast<uint32_t>(__ldg(wg + 9 * static_cast<size_t>(p.n))) << 16),
            static_cast<uint32_t>(__ldg(wu + 8 * static_cast<size_t>(p.n))) |
                (static_cast<uint32_t>(__ldg(wu + 9 * static_cast<size_t>(p.n))) << 16),
        };
        uint32_t b0 = 0, b1 = 0;
        if (g < p.rows) {
          const uint16_t* xr = p.x + static_cast<size_t>(g) * p.k + r0;
          b0 = *reinterpret_cast<const uint32_t*>(xr);
          b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
        }
        Mma16816<kBf16>(acc, a, b0, b1);
      }
    }
  }

  __shared__ float red[kWarps][kMaxRows][16];
  if (is_router) {
    red[warp][2 * t][g * 2] = acc[0];
    red[warp][2 * t + 1][g * 2] = acc[1];
    red[warp][2 * t][g * 2 + 1] = acc[2];
    red[warp][2 * t + 1][g * 2 + 1] = acc[3];
    __syncthreads();
    if (tid < p.rows * 16) {
      const int tok = tid >> 4;
      const int c = tid & 15;
      float s = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) s += red[w][tok][c];
      p.router_out[static_cast<size_t>(tok) * p.router + (unit << 4) + c] = ToBits<kBf16>(s);
    }
  } else {
    red[warp][2 * t][g] = acc[0];
    red[warp][2 * t + 1][g] = acc[1];
    red[warp][2 * t][g + 8] = acc[2];
    red[warp][2 * t + 1][g + 8] = acc[3];
    __syncthreads();
    if (tid < p.rows * 8) {
      const int tok = tid >> 3;
      const int c = tid & 7;
      float gate = 0.0f;
      float up = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        gate += red[w][tok][c];
        up += red[w][tok][c + 8];
      }
      const float val = SwiGluActivation(RoundToT<kBf16>(gate), RoundToT<kBf16>(up), p.limit, p.alpha, p.beta);
      p.act_out[static_cast<size_t>(tok) * p.inter + ((unit - router_units) << 3) + c] = ToBits<kBf16>(val);
    }
  }
}
#endif

inline cudaError_t LaunchSm80(const Params& p, cudaStream_t stream, bool is_bf16,
                              float* sm80_partials = nullptr, unsigned int* sm80_counters = nullptr) {
  constexpr int kSplit = 8;
  const int units32 = (p.router >> 5) + (p.inter >> 5);
  if (p.w_shexp_q8 != nullptr && sm80_partials != nullptr && sm80_counters != nullptr &&
      (p.router & 31) == 0 && (p.inter & 31) == 0 && (p.k % (kSplit * 4 * 32)) == 0 && units32 <= 64) {
    const dim3 grid(static_cast<unsigned int>(units32), static_cast<unsigned int>(kSplit), 1u);
    if (is_bf16) {
      RouterGateUpProjSm80Split32Kernel<true, kSplit><<<grid, 128, 0, stream>>>(p, sm80_partials, sm80_counters);
    } else {
      RouterGateUpProjSm80Split32Kernel<false, kSplit><<<grid, 128, 0, stream>>>(p, sm80_partials, sm80_counters);
    }
    return cudaGetLastError();
  }
  const int units = (p.router >> 4) + (p.inter >> 3);
  if (is_bf16) {
    RouterGateUpProjSm80Kernel<true><<<units, kThreads, 0, stream>>>(p);
  } else {
    RouterGateUpProjSm80Kernel<false><<<units, kThreads, 0, stream>>>(p);
  }
  return cudaGetLastError();
}

inline cudaError_t Launch(const Params& p, cudaStream_t stream, bool use_pdl, bool is_bf16, int preload_iters = 0) {
  return is_bf16 ? LaunchT<true>(p, stream, use_pdl, preload_iters)
                 : LaunchT<false>(p, stream, use_pdl, preload_iters);
}

}  // namespace onnxruntime::contrib::cuda::router_gate_up
