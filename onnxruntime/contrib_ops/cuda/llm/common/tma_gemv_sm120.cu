// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// A block computes 128 output columns. It streams their weights with TMA copies of 256 K values (16 KB of codes, 2 KB of
// scales) through a ring in shared memory and stages the activations of a K chunk once for all of its columns. Kernels that
// load both with 16-byte loads read the activations again for every 16 columns: at 16 rows more bytes than the weights. The
// first stages are requested before the wait for the kernel in front, so the weights arrive while the small kernels between
// two projections run. K is split over the blocks of a cluster, which add their sums through distributed shared memory in
// block order. A row's result does not depend on the other rows or their number.

#include "contrib_ops/cuda/llm/common/tma_gemv.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <type_traits>

#include "core/common/common.h"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::llm::kernels::tma_gemv {
namespace {

struct KernelArgs {
  const void* act;
  void* out;
  const float* global_scale;
  int m;
  int n;
  int k;
  bool swiglu;
};
constexpr int kColumns = 128;  // output columns of a block
constexpr int kChunk = 256;    // K values of a TMA copy
constexpr int kWarps = kColumns / 16;
constexpr int kWeightBytes = kColumns * kChunk / 2;
constexpr int kScaleBytes = 2048;
constexpr int kStageBytes = kWeightBytes + kScaleBytes;
constexpr int kActRowBytes = kChunk * 2;
constexpr int kSwizzleSpan = 1024;
static_assert(kStageBytes % kSwizzleSpan == 0, "Every stage of the weight ring starts a swizzle span.");

__device__ __forceinline__ uint32_t SharedAddress(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void TmaLoad2D(void* dst, const CUtensorMap* map, uint64_t* barrier, int x, int y) {
#if __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(SharedAddress(dst)), "l"(map), "r"(x), "r"(y), "r"(SharedAddress(barrier)) : "memory");
#endif
}

template <typename T>
struct Ops;
template <>
struct Ops<__nv_bfloat16> {
  static __device__ __forceinline__ void Mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  static __device__ __forceinline__ uint32_t Mul(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
  }
  // Two E2M1 codes in bits 0..3 and 4..7 of byte `Byte` of w.
  template <int Byte>
  static __device__ __forceinline__ uint32_t Fp4Pair(uint32_t w) {
    const uint32_t x = w >> (8 * Byte);
    // code = s mm m: magnitude index 0..7 -> {0, .5, 1, 1.5, 2, 3, 4, 6}; bf16 bits 0x0000 3F00 3F80 3FC0 4000 4040 4080 40C0
    const uint32_t sel = (x & 7u) | ((x & 0x70u));
    uint32_t hi, lo;  // bytes for both codes
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(0x3F3F3F00u), "r"(0x40404040u), "r"(sel));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(0xC0800000u), "r"(0xC0804000u), "r"(sel));
    uint32_t v;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(lo), "r"(hi), "n"(0x5140));
    return v | ((x & 8u) << 12) | ((x & 0x80u) << 24);
  }
  static __device__ __forceinline__ uint32_t E4m3Pair(uint32_t byte) {  // the scale twice; exact
    // E4M3 (bias 7) -> BF16 (bias 127) for normal numbers; subnormals through the converter.
    const float f = __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(byte), __NV_E4M3)));
    const uint32_t h = __bfloat16_as_ushort(__float2bfloat16_rn(f));
    return h | (h << 16);
  }
  // One FMA per pair of INT4 codes: 16 + c in the mantissa, fma(16 + c, s, -24 s); -24 s must be exact.
  template <int Shift>
  static __device__ __forceinline__ uint32_t Int4Pair(uint32_t w, uint32_t s, uint32_t o) {
    const uint32_t x = Shift < 3 ? (w << (3 - Shift)) : (w >> (Shift - 3));
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"((x & 0x00780078u) | 0x41804180u), "r"(s), "r"(o));
    return d;
  }
  static constexpr uint32_t kMinus24 = 0xC1C0C1C0u;
  static __device__ __forceinline__ __nv_bfloat16 Out(float v) { return __float2bfloat16_rn(v); }
  static __device__ __forceinline__ float Round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
};
template <>
struct Ops<__half> {
  static __device__ __forceinline__ void Mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  static __device__ __forceinline__ uint32_t Mul(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
  }
  template <int Byte>
  static __device__ __forceinline__ uint32_t Fp4Pair(uint32_t w) {
    // The low byte of every E2M1 magnitude is zero in FP16: 0x0000 3800 3C00 3E00 4000 4200 4400 4600.
    const uint32_t x = w >> (8 * Byte);
    uint32_t high, v;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(high) : "r"(0x3E3C3800u), "r"(0x46444240u), "r"(x & 0x77u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(high), "r"(0u), "n"(0x1404));
    return v | ((x & 8u) << 12) | ((x & 0x80u) << 24);
  }
  static __device__ __forceinline__ uint32_t E4m3Pair(uint32_t byte) {
    const uint32_t h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(byte), __NV_E4M3).x;
    return h | (h << 16);
  }
  template <int Shift>
  static __device__ __forceinline__ uint32_t Int4Pair(uint32_t w, uint32_t s, uint32_t o) {
    const uint32_t x = Shift < 6 ? (w << (6 - Shift)) : (w >> (Shift - 6));
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"((x & 0x03C003C0u) | 0x4C004C00u), "r"(s), "r"(o));
    return d;
  }
  static constexpr uint32_t kMinus24 = 0xCE00CE00u;
  static __device__ __forceinline__ __half Out(float v) { return __float2half_rn(v); }
  static __device__ __forceinline__ float Round(float v) { return __half2float(__float2half_rn(v)); }
};

// Lane (g, t) of a warp has columns g and g + 8 of its 16 and the K values [64 t, 64 t + 64) of a chunk.
template <WeightFormat F, typename T, int RowTiles, int Splits, int Stages>
__global__ void __launch_bounds__(kWarps * 32, 2) __cluster_dims__(Splits)
    TmaGemvKernel(const __grid_constant__ CUtensorMap weight_map, const __grid_constant__ CUtensorMap scale_map, const KernelArgs p) {
#if __CUDA_ARCH__ >= 1200
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int kRows = 8 * RowTiles;
  extern __shared__ __align__(128) uint8_t shared_bytes[];
  // The 128-byte swizzle of the NVFP4 weight copies repeats every 1024 bytes of the shared address, and the reads below
  // assume it starts at each stage. Static shared memory comes first, so the dynamic part is only 128-byte aligned.
  uint8_t* const staging = shared_bytes + ((kSwizzleSpan - (SharedAddress(shared_bytes) & (kSwizzleSpan - 1))) & (kSwizzleSpan - 1));
  auto* const ring = reinterpret_cast<uint8_t (*)[kStageBytes]>(staging);
  auto* const acts = reinterpret_cast<uint8_t (*)[kRows][kActRowBytes]>(staging + Stages * kStageBytes);
  __shared__ __align__(16) float4 partial[RowTiles][kWarps][32];
  __shared__ uint64_t barrier[Stages];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int split = Splits > 1 ? static_cast<int>(blockIdx.x) % Splits : 0;
  const int cluster = blockIdx.x / Splits, clusters = gridDim.x / Splits;
  const int all_chunks = p.k / kChunk, tiles = (p.n + kColumns - 1) / kColumns;
  const int first_chunk = split * all_chunks / Splits, chunks = (split + 1) * all_chunks / Splits - first_chunk;
  const int items = (tiles - cluster + clusters - 1) / clusters, total = items * chunks;

  const auto request = [&](int q) {
    const int tile = cluster + (q / chunks) * clusters, chunk = first_chunk + q % chunks, s = q % Stages;
    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;" ::"r"(SharedAddress(&barrier[s])), "r"(kStageBytes) : "memory");
    if constexpr (F == WeightFormat::kNvfp4) {
      TmaLoad2D(ring[s], &weight_map, &barrier[s], chunk * (kChunk / 2), tile * kColumns);
      TmaLoad2D(ring[s] + kWeightBytes, &scale_map, &barrier[s], chunk * (kChunk / 16), tile * kColumns);
    } else {
      TmaLoad2D(ring[s], &weight_map, &barrier[s], chunk * (kChunk / 4), tile * (kColumns / 4));
      TmaLoad2D(ring[s] + kWeightBytes, &scale_map, &barrier[s], tile * kColumns, chunk * (kChunk / 32));
    }
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < Stages; ++s) asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(SharedAddress(&barrier[s])) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < Stages && s < total; ++s) request(s);
  }
  // The barriers are initialized before anyone waits on them.
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const uint8_t* act = static_cast<const uint8_t*>(p.act);
  const int64_t act_row_bytes = 2LL * p.k;
  // 16-byte pieces j of a row are stored at j ^ (row & 7), so that the lanes of a warp read from different banks.
  const auto request_acts = [&](int q) {
    const int chunk = first_chunk + q % chunks;
#pragma unroll
    for (int i = tid; i < kRows * (kActRowBytes / 16); i += kWarps * 32) {
      const int row = i / (kActRowBytes / 16), piece = i % (kActRowBytes / 16);
      if (row < p.m) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(SharedAddress(acts[q & 1][row] + 16 * (piece ^ (row & 7)))),
                     "l"(act + row * act_row_bytes + chunk * kActRowBytes + 16 * piece) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  // Rows behind the last one read zeros.
#pragma unroll
  for (int i = tid; i < 2 * kRows * (kActRowBytes / 16); i += kWarps * 32) {
    const int row = i / (kActRowBytes / 16) % kRows;
    if (row >= p.m) reinterpret_cast<uint4*>(acts)[i] = make_uint4(0, 0, 0, 0);
  }
  request_acts(0);

  float acc[RowTiles][4] = {};
  const int r0 = warp * 16 + g;
  T* out = static_cast<T*>(p.out);
  for (int q = 0; q < total; ++q) {
    const int s = q % Stages;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    uint32_t done = 0;
    while (!done) {
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }"
                   : "=r"(done) : "r"(SharedAddress(&barrier[s])), "r"((q / Stages) & 1) : "memory");
    }
    __syncthreads();  // everybody is done with chunk q - 1, and the activations of chunk q are there
    if (tid == 0 && q > 0 && q - 1 + Stages < total) request(q - 1 + Stages);
    if (q + 1 < total) request_acts(q + 1);

    const uint8_t* w = ring[s];
    const uint8_t* sc = ring[s] + kWeightBytes;
    uint4 w0[2], w1[2];
    uint32_t s0 = 0, s1 = 0;
    if constexpr (F == WeightFormat::kNvfp4) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int piece = (2 * t + j) ^ g;  // the 128-byte swizzle of the copy; g = row % 8
        w0[j] = *reinterpret_cast<const uint4*>(w + r0 * 128 + 16 * piece);
        w1[j] = *reinterpret_cast<const uint4*>(w + (r0 + 8) * 128 + 16 * piece);
      }
      s0 = *reinterpret_cast<const uint32_t*>(sc + r0 * 16 + 4 * t);
      s1 = *reinterpret_cast<const uint32_t*>(sc + (r0 + 8) * 16 + 4 * t);
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        w0[j] = *reinterpret_cast<const uint4*>(w + (r0 >> 2) * 512 + t * 128 + (r0 & 3) * 32 + 16 * j);
        w1[j] = *reinterpret_cast<const uint4*>(w + ((r0 >> 2) + 2) * 512 + t * 128 + (r0 & 3) * 32 + 16 * j);
      }
      const uint16_t* sv = reinterpret_cast<const uint16_t*>(sc) + 2 * t * kColumns;
      s0 = sv[r0] | (static_cast<uint32_t>(sv[kColumns + r0]) << 16);
      s1 = sv[r0 + 8] | (static_cast<uint32_t>(sv[kColumns + r0 + 8]) << 16);
    }
    // 16 products of 4 K values per lane. x piece j (8 values) serves products 2 j and 2 j + 1.
    const auto step = [&](auto half_, auto pair_) {
      constexpr int H = decltype(half_)::value;  // 16-byte half of the codes: 32 values
      constexpr int P = decltype(pair_)::value;  // 8 values of them
      uint32_t a0[2], a1[2], a2[2], a3[2];
      if constexpr (F == WeightFormat::kNvfp4) {
        const uint32_t c0 = P == 0 ? w0[H].x : P == 1 ? w0[H].y
                                           : P == 2   ? w0[H].z
                                                      : w0[H].w;
        const uint32_t c1 = P == 0 ? w1[H].x : P == 1 ? w1[H].y
                                           : P == 2   ? w1[H].z
                                                      : w1[H].w;
        constexpr int kScale = 2 * H + P / 2;
        const uint32_t e0 = Ops<T>::E4m3Pair((s0 >> (8 * kScale)) & 0xffu), e1 = Ops<T>::E4m3Pair((s1 >> (8 * kScale)) & 0xffu);
        a0[0] = Ops<T>::Mul(Ops<T>::template Fp4Pair<0>(c0), e0);
        a2[0] = Ops<T>::Mul(Ops<T>::template Fp4Pair<1>(c0), e0);
        a0[1] = Ops<T>::Mul(Ops<T>::template Fp4Pair<2>(c0), e0);
        a2[1] = Ops<T>::Mul(Ops<T>::template Fp4Pair<3>(c0), e0);
        a1[0] = Ops<T>::Mul(Ops<T>::template Fp4Pair<0>(c1), e1);
        a3[0] = Ops<T>::Mul(Ops<T>::template Fp4Pair<1>(c1), e1);
        a1[1] = Ops<T>::Mul(Ops<T>::template Fp4Pair<2>(c1), e1);
        a3[1] = Ops<T>::Mul(Ops<T>::template Fp4Pair<3>(c1), e1);
      } else {
        // The interleaved layout keeps nibble c of the words (2 i, 2 i + 1) for K offsets 8 c + 4 i + {0, 2} (+ 1).
        const uint32_t e0 = __byte_perm(s0, 0, H == 0 ? 0x1010 : 0x3232), e1 = __byte_perm(s1, 0, H == 0 ? 0x1010 : 0x3232);
        const uint32_t o0 = Ops<T>::Mul(e0, Ops<T>::kMinus24), o1 = Ops<T>::Mul(e1, Ops<T>::kMinus24);
        a0[0] = Ops<T>::template Int4Pair<4 * P>(w0[H].x, e0, o0);
        a2[0] = Ops<T>::template Int4Pair<4 * P>(w0[H].y, e0, o0);
        a0[1] = Ops<T>::template Int4Pair<4 * P>(w0[H].z, e0, o0);
        a2[1] = Ops<T>::template Int4Pair<4 * P>(w0[H].w, e0, o0);
        a1[0] = Ops<T>::template Int4Pair<4 * P>(w1[H].x, e1, o1);
        a3[0] = Ops<T>::template Int4Pair<4 * P>(w1[H].y, e1, o1);
        a1[1] = Ops<T>::template Int4Pair<4 * P>(w1[H].z, e1, o1);
        a3[1] = Ops<T>::template Int4Pair<4 * P>(w1[H].w, e1, o1);
      }
#pragma unroll
      for (int r = 0; r < RowTiles; ++r) {
        const uint4 x = *reinterpret_cast<const uint4*>(acts[q & 1][8 * r + g] + t * 128 + 16 * ((4 * H + P) ^ g));
        Ops<T>::Mma(acc[r], a0[0], a1[0], a2[0], a3[0], x.x, x.y);
        Ops<T>::Mma(acc[r], a0[1], a1[1], a2[1], a3[1], x.z, x.w);
      }
    };
    const auto half = [&](auto h) {
      step(h, std::integral_constant<int, 0>{});
      step(h, std::integral_constant<int, 1>{});
      step(h, std::integral_constant<int, 2>{});
      step(h, std::integral_constant<int, 3>{});
    };
    half(std::integral_constant<int, 0>{});
    half(std::integral_constant<int, 1>{});

    if (q % chunks != chunks - 1) continue;
    const int tile = cluster + (q / chunks) * clusters, column = tile * kColumns + r0;
    if constexpr (Splits > 1) {
#pragma unroll
      for (int r = 0; r < RowTiles; ++r) partial[r][warp][lane] = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (split == 0) {
#pragma unroll
        for (int b = 1; b < Splits; ++b) {
#pragma unroll
          for (int r = 0; r < RowTiles; ++r) {
            uint32_t address;
            float4 v;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(address) : "r"(SharedAddress(&partial[r][warp][lane])), "r"(b));
            asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(address));
            acc[r][0] += v.x;
            acc[r][1] += v.y;
            acc[r][2] += v.z;
            acc[r][3] += v.w;
          }
        }
      }
    }
    if (split == 0) {
      const float scale = F == WeightFormat::kNvfp4 ? *p.global_scale : 1.f;
#pragma unroll
      for (int r = 0; r < RowTiles; ++r) {
        float v[4] = {acc[r][0] * scale, acc[r][1] * scale, acc[r][2] * scale, acc[r][3] * scale};
        const int row = 8 * r + 2 * t;
        if (p.swiglu) {
          // Blocks of 4 gate and 4 up columns: lane g < 4 has gate columns, lane g + 4 the matching up columns.
          float up[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) up[i] = Ops<T>::Round(__shfl_xor_sync(0xffffffffu, v[i], 16));
          if (g < 4) {
            const int col = (column - g) / 2 + g;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float gate = Ops<T>::Round(v[i]);
              if (row + (i & 1) < p.m && column + 8 * (i >> 1) < p.n)
                out[static_cast<int64_t>(row + (i & 1)) * (p.n / 2) + col + 4 * (i >> 1)] = Ops<T>::Out(gate / (1.f + expf(-gate)) * up[i]);
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (row + (i & 1) < p.m && column + 8 * (i >> 1) < p.n)
              out[static_cast<int64_t>(row + (i & 1)) * p.n + column + 8 * (i >> 1)] = Ops<T>::Out(v[i]);
          }
        }
      }
    }
    // After the last use of the remote sums: a load still in flight does not keep the other blocks alive.
    if constexpr (Splits > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int r = 0; r < RowTiles; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
  }
#endif
}

// A map of a [height, width] matrix; `box` is what one copy loads.
bool EncodeMap(CUtensorMap& map, const void* base, CUtensorMapDataType type, uint64_t width, uint64_t height,
               uint64_t stride_bytes, uint32_t box_width, uint32_t box_height, bool swizzle) {
  const cuuint64_t dims[2] = {width, height};
  const cuuint64_t strides[1] = {stride_bytes};
  const cuuint32_t box[2] = {box_width, box_height};
  const cuuint32_t element_strides[2] = {1, 1};
  return cuTensorMapEncodeTiled(&map, type, 2, const_cast<void*>(base), dims, strides, box, element_strides,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <WeightFormat F, typename T, int RowTiles, int Splits>
bool LaunchKernel(const Params& p, const CUtensorMap& weight_map, const CUtensorMap& scale_map, cudaStream_t stream) {
  constexpr int kStages = 2;
  constexpr int kStagingBytes = kSwizzleSpan + kStages * kStageBytes + 2 * 8 * RowTiles * kActRowBytes;
  constexpr auto kKernel = &TmaGemvKernel<F, T, RowTiles, Splits, kStages>;
  static onnxruntime::cuda::CudaPerDeviceFlag runs;
  if (!runs.Get([kKernel](int /*device*/) {
        if (!onnxruntime::cuda::KernelImagesAtLeast(120, kKernel)) return false;
        if (cudaFuncSetAttribute(kKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kStagingBytes) == cudaSuccess) {
          return true;
        }
        static_cast<void>(cudaGetLastError());
        return false;
      })) return false;
  onnxruntime::cuda::PreferSharedMemory<kKernel>();
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(Splits);
  config.blockDim = dim3(kWarps * 32);
  config.dynamicSmemBytes = kStagingBytes;
  int max_clusters = 0;
  if (cudaOccupancyMaxActiveClusters(&max_clusters, kKernel, &config) != cudaSuccess || max_clusters <= 0) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  const int tiles = (p.n + kColumns - 1) / kColumns;
  const int items = (tiles + max_clusters - 1) / max_clusters;
  const int clusters = (tiles + items - 1) / items;
  const KernelArgs args{p.act, p.out, p.global_scale, p.m, p.n, p.k, p.swiglu};
  static onnxruntime::cuda::CudaPerDeviceFlag image;
  if (onnxruntime::cuda::LaunchKernelPdl(image, kKernel, dim3(clusters * Splits), dim3(kWarps * 32), kStagingBytes,
                                         stream, weight_map, scale_map, args) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return true;
}

template <WeightFormat F, typename T, int RowTiles>
bool LaunchRows(const Params& p, int num_sms, cudaStream_t stream) {
  CUtensorMap weight_map, scale_map;
  bool ok;
  if constexpr (F == WeightFormat::kNvfp4) {
    ok = EncodeMap(weight_map, p.weights, CU_TENSOR_MAP_DATA_TYPE_UINT8, p.k / 2, p.n, p.k / 2, kChunk / 2, kColumns,
                   true) &&
         EncodeMap(scale_map, p.weight_scales, CU_TENSOR_MAP_DATA_TYPE_UINT8, p.k / 16, p.n, p.k / 16, kChunk / 16,
                   kColumns, false);
  } else {
    // Four columns interleave in a row of 2 k bytes, copied as 8-byte elements.
    ok = EncodeMap(weight_map, p.weights, CU_TENSOR_MAP_DATA_TYPE_INT64, p.k / 4, p.n / 4, 2ull * p.k, kChunk / 4,
                   kColumns / 4, false) &&
         EncodeMap(scale_map, p.weight_scales, CU_TENSOR_MAP_DATA_TYPE_UINT16, p.n, p.k / 32, 2ull * p.n, kColumns,
                   kChunk / 32, false);
  }
  if (!ok) return false;
  // Split K where the column tiles alone would leave SMs without work. Clusters of three blocks can fill the device so
  // exactly that one of them often waits until another one has finished.
  const int tiles = (p.n + kColumns - 1) / kColumns;
  if (tiles * 2 <= num_sms) return LaunchKernel<F, T, RowTiles, 2>(p, weight_map, scale_map, stream);
  return LaunchKernel<F, T, RowTiles, 1>(p, weight_map, scale_map, stream);
}

template <WeightFormat F, typename T>
bool LaunchTyped(const Params& p, int num_sms, cudaStream_t stream) {
  if (p.m <= 8) return LaunchRows<F, T, 1>(p, num_sms, stream);
  if (p.m <= 16) return LaunchRows<F, T, 2>(p, num_sms, stream);
  return LaunchRows<F, T, 4>(p, num_sms, stream);
}

}  // namespace

bool IsSupported(const Params& p, int device_sm) {
  // 9 bytes hold 16 weights with their scales in both formats.
  constexpr int64_t kMinWeightBytes = 14'000'000;
  const auto aligned = [](const void* ptr, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(ptr) % bytes == 0; };
  return device_sm / 10 == 12 && p.m >= 1 && p.m <= kMaxRows && p.k % kChunk == 0 && p.n % 64 == 0 &&
         static_cast<int64_t>(p.n) * p.k / 16 * 9 >= kMinWeightBytes &&
         aligned(p.act, 16) && aligned(p.weights, 16) && aligned(p.weight_scales, 16);
}

bool Launch(const Params& p, cudaStream_t stream) {
  int device = 0;
  int num_sms = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  if (p.format == WeightFormat::kNvfp4) {
    return p.is_bf16 ? LaunchTyped<WeightFormat::kNvfp4, __nv_bfloat16>(p, num_sms, stream)
                     : LaunchTyped<WeightFormat::kNvfp4, half>(p, num_sms, stream);
  }
  return p.is_bf16 ? LaunchTyped<WeightFormat::kInt4, __nv_bfloat16>(p, num_sms, stream)
                   : LaunchTyped<WeightFormat::kInt4, half>(p, num_sms, stream);
}

}  // namespace onnxruntime::llm::kernels::tma_gemv
