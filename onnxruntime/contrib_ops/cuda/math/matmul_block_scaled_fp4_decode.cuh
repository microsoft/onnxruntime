// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Tensor-core GEMV of decode and speculative-verify steps: 1..32 rows of BF16 or FP16 activations x NVFP4 weights with
// [N, K / 16] E4M3 block scales. The weights are [N, K / 2] bytes with two E2M1 codes each (low nibble first), or the same codes
// in the order of weight_prepacked = 1 (PrepackedCodes), which takes fewer instructions to decode and longer reads.
//
// It has the structure of the INT4 kernel (llm/fpA_intB_gemv/int4_tc_gemv.cuh): weights are in flight while a step computes,
// 16 ColTiles output columns share every activation load, K can be split over warps and over a thread block cluster, and the
// first weights stream in while the producer of the activations finishes. Products are summed in FP32; a weight times its
// block scale is exact in the activation type, and the global scale multiplies the sums, so the weights are not rounded at
// all.
#pragma once

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "contrib_ops/cuda/math/fp4_prepacked_codes.cuh"
#include "contrib_ops/cuda/math/matmul_block_scaled_fp4_decode.h"
#include "contrib_ops/cuda/math/swiglu_activation.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::contrib::cuda::fp4_decode {

#if defined(__CUDACC__)

__device__ __forceinline__ uint32_t Prmt(uint32_t a, uint32_t b, uint32_t selector) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(selector));
  return d;
}

template <uint32_t Selector>
__device__ __forceinline__ uint32_t PrmtImm(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "n"(Selector));
  return d;
}

__device__ __forceinline__ uint4 LoadWeights(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 LoadActivations(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
}

// The scales of two consecutive blocks.
__device__ __forceinline__ uint32_t LoadScalePair(const void* ptr) {
  unsigned short v;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
  return v;
}

// Arithmetic of one activation type.
template <typename T>
struct Ops;

template <>
struct Ops<nv_bfloat16> {
  static __device__ __forceinline__ uint32_t Fma(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
  }
  static __device__ __forceinline__ void Mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
  }
  static __device__ __forceinline__ nv_bfloat16 Out(float v) { return __float2bfloat16_rn(v); }
  static __device__ __forceinline__ float Round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
};

template <>
struct Ops<half> {
  static __device__ __forceinline__ uint32_t Fma(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
  }
  static __device__ __forceinline__ void Mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
  }
  static __device__ __forceinline__ half Out(float v) { return __float2half_rn(v); }
  static __device__ __forceinline__ float Round(float v) { return __half2float(__float2half_rn(v)); }
};

// The operator's own order: column after column, two codes per byte.
//
// DecodeWord adds the bytes 4 (12 + v) of its codes to the significand of kBase = 32 (BF16) or 256 (FP16): their low byte
// then stands for the number kBase + 12 + v, and fma(kBase + 12 + v, s, -(kBase + 12) s) is exactly v s. The offset is exact
// too: s has 4 significant bits, 44 has 4 and 268 has 7.
//
// The low seven bits of an E4M3 scale, shifted, are the exponent and significand of an activation type number that is the scale
// times 2^-120 (BF16) or 2^-8 (FP16), subnormal scales included. The sign bit moves farther up.
template <typename T>
struct PlainCodes {
  static constexpr bool kBf16 = std::is_same_v<T, nv_bfloat16>;
  static constexpr int kColumns = 1;
  static constexpr uint32_t kHighByte = kBf16 ? 0x42424242u : 0x5C5C5C5Cu;
  // Decoded over actual weight. The FP16 scales are divided by 16: 268 * 448 is not an FP16 number.
  static constexpr float kProductScale = kBf16 ? 2.0f : 2.0f / 16.0f;

  // A block scale s, times a power of two that keeps the numbers below in range, twice, and the offset of DecodeWord.
  struct Scale {
    uint32_t scale;
    uint32_t offset;
  };

  static __device__ __forceinline__ Scale DecodeScale(uint32_t byte) {
    // 0x7F and 0xFF are the E4M3 NaNs, which the expansion below would turn into 480: a NaN scale, so that every value of
    // the block is NaN as in the dequantized GEMM.
    const bool nan = (byte & 0x7Fu) == 0x7Fu;
    if constexpr (kBf16) {
      uint32_t s = byte * 0x00100010u + (byte & 0x80u) * 0x00F000F0u;
      s = nan ? 0x7FC07FC0u : s;
      return {Ops<T>::Fma(s, 0x7B807B80u, 0x80008000u), Ops<T>::Fma(s, 0xFE30FE30u, 0x80008000u)};  // 2^120 and -44 2^120
    } else {
      uint32_t s = byte * 0x00800080u + (byte & 0x80u) * 0x00800080u;
      s = nan ? 0x7E007E00u : s;
      return {Ops<T>::Fma(s, 0x4C004C00u, 0x80008000u), Ops<T>::Fma(s, 0xEC30EC30u, 0x80008000u)};  // 16 and -268 * 16
    }
  }

  // The eight codes of a weight word times their block scale and 2, as four pairs of neighbors.
  //
  // With v = 2 |value| = 0, 1, 2, 3, 4, 6, 8, 12 of the codes 0..7, one prmt looks up the bytes 4 (12 + v) of four codes, and
  // another the bytes 4 (12 - v). prmt replicates the sign bit of a byte, zero here, where bit 3 of the selector is set. The
  // first lookup therefore ignores negative codes, and the second one, whose selectors have the sign flipped, positive ones.
  static __device__ __forceinline__ void DecodeWord(uint32_t word, Scale s, uint32_t (&out)[4]) {
    constexpr uint32_t kUp0 = 0x3C383430u, kUp1 = 0x60504840u;
    constexpr uint32_t kDown0 = 0x24282C30u, kDown1 = 0x00101820u;
    const uint32_t flipped = word ^ 0x88888888u;
    const uint32_t low = Prmt(kUp0, kUp1, word) | Prmt(kDown0, kDown1, flipped);
    const uint32_t high = Prmt(kUp0, kUp1, word >> 16) | Prmt(kDown0, kDown1, flipped >> 16);
    out[0] = Ops<T>::Fma(PrmtImm<0x4140>(low, kHighByte), s.scale, s.offset);
    out[1] = Ops<T>::Fma(PrmtImm<0x4342>(low, kHighByte), s.scale, s.offset);
    out[2] = Ops<T>::Fma(PrmtImm<0x4140>(high, kHighByte), s.scale, s.offset);
    out[3] = Ops<T>::Fma(PrmtImm<0x4342>(high, kHighByte), s.scale, s.offset);
  }
};

// weight_prepacked = 1 (fp4_prepacked_codes.cuh), BF16 activations only. This order requires scales without a sign.
struct PrepackedCodes {
  using T = nv_bfloat16;
  using Scale = uint32_t;  // the block scale, times what brings the values back, twice
  static constexpr int kColumns = 4;
  static constexpr float kProductScale = 1.0f / 256.0f;  // keeps the largest scale, 448, times 2^126 in range

  static __device__ __forceinline__ Scale DecodeScale(uint32_t byte) {
    // The NaN 0x7F would be 480 below.
    const uint32_t s = (byte & 0x7Fu) == 0x7Fu ? 0x7FC07FC0u : byte * 0x00100010u;           // times 2^-120
    return Ops<T>::Fma(Ops<T>::Fma(s, 0x7B807B80u, 0x80008000u), 0x7A807A80u, 0x80008000u);  // 2^120 and 2^118
  }

  static __device__ __forceinline__ void DecodeWord(uint32_t word, Scale s, uint32_t (&out)[4]) {
    fp4_prepacked::DecodePairs(word, out);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = Ops<T>::Fma(out[i], s, 0x80008000u);
  }
};

// Eight K values of the even (lo) and odd (hi) column against every eight-row tile. x is one 16-byte load per row tile.
template <typename T, typename Codes, int RowTiles>
__device__ __forceinline__ void WordMma(float (&acc)[RowTiles][4], uint32_t lo, uint32_t hi, typename Codes::Scale scale_lo,
                                        typename Codes::Scale scale_hi, const uint4 (&x)[RowTiles]) {
  uint32_t l[4], h[4];
  Codes::DecodeWord(lo, scale_lo, l);
  Codes::DecodeWord(hi, scale_hi, h);
#pragma unroll
  for (int r = 0; r < RowTiles; ++r) Ops<T>::Mma(acc[r], l[0], h[0], l[1], h[1], x[r].x, x[r].y);
#pragma unroll
  for (int r = 0; r < RowTiles; ++r) Ops<T>::Mma(acc[r], l[2], h[2], l[3], h[3], x[r].z, x[r].w);
}

// A lane owns the columns g and g + 8 of every 16-column tile and 32 consecutive K values, two blocks, of a 128-wide K step.
template <int ColTiles>
struct Stage {
  uint4 lo[ColTiles];
  uint4 hi[ColTiles];
  uint32_t sl[ColTiles];
  uint32_t sh[ColTiles];
};

template <typename T, typename Codes, int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks, int Splits = 1>
__global__ void __launch_bounds__(KWarps * 32, MinBlocks) Kernel(
    const T* __restrict__ a, const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale, T* __restrict__ out, int m, int n, int k, bool swiglu) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // The successor reads our output only after its own PdlWait.
  onnxruntime::cuda::PdlLaunchDependents();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int column = blockIdx.x * (16 * ColTiles) + g;
  const int all_steps = k / 128;
  const int split = Splits > 1 ? static_cast<int>(blockIdx.y) : 0;
  const int step_begin = split * all_steps / Splits;
  const int steps = (split + 1) * all_steps / Splits - step_begin;
  const int iters = warp < steps ? (steps - warp + KWarps - 1) / KWarps : 0;
  const int64_t row_bytes = k / 2;
  const int64_t row_scales = k / 16;
  // kColumns columns have their 64 bytes of a K step next to each other.
  constexpr int kColumns = Codes::kColumns;
  const uint8_t* w_base = w + column / kColumns * (kColumns * row_bytes) + column % kColumns * 64 +
                          kColumns * 64LL * (step_begin + warp) + 16 * t;
  const uint8_t* s_base = scales + column * row_scales + 8LL * (step_begin + warp) + 2 * t;
  const T* a_base[RowTiles];
#pragma unroll
  for (int r = 0; r < RowTiles; ++r) {
    a_base[r] = a + static_cast<int64_t>(min(m - 1, 8 * r + g)) * k + 128 * (step_begin + warp) + 32 * t;
  }

  Stage<ColTiles> st[Depth];
  const auto load_weights = [&](Stage<ColTiles>& s, int i) {
    const uint8_t* wp = w_base + static_cast<int64_t>(i) * (KWarps * kColumns * 64);
    const uint8_t* sp = s_base + static_cast<int64_t>(i) * (KWarps * 8);
#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
      s.lo[c] = LoadWeights(wp + (16 * c) * row_bytes);
      s.hi[c] = LoadWeights(wp + (16 * c + 8) * row_bytes);
      s.sl[c] = LoadScalePair(sp + (16 * c) * row_scales);
      s.sh[c] = LoadScalePair(sp + (16 * c + 8) * row_scales);
    }
  };
  float acc[ColTiles][RowTiles][4]{};
  const auto consume = [&](const Stage<ColTiles>& s, int i) {
    uint4 x[4][RowTiles];
#pragma unroll
    for (int r = 0; r < RowTiles; ++r) {
      const T* ptr = a_base[r] + static_cast<int64_t>(i) * (KWarps * 128);
#pragma unroll
      for (int j = 0; j < 4; ++j) x[j][r] = LoadActivations(ptr + 8 * j);
    }
#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
      const auto l0 = Codes::DecodeScale(s.sl[c] & 0xFF), h0 = Codes::DecodeScale(s.sh[c] & 0xFF);
      WordMma<T, Codes, RowTiles>(acc[c], s.lo[c].x, s.hi[c].x, l0, h0, x[0]);
      WordMma<T, Codes, RowTiles>(acc[c], s.lo[c].y, s.hi[c].y, l0, h0, x[1]);
      const auto l1 = Codes::DecodeScale(s.sl[c] >> 8), h1 = Codes::DecodeScale(s.sh[c] >> 8);
      WordMma<T, Codes, RowTiles>(acc[c], s.lo[c].z, s.hi[c].z, l1, h1, x[2]);
      WordMma<T, Codes, RowTiles>(acc[c], s.lo[c].w, s.hi[c].w, l1, h1, x[3]);
    }
  };

  // The first weights stream in while the producer of the activations finishes (Params::constant_weights).
#pragma unroll
  for (int s = 0; s < Depth; ++s) {
    if (s < iters) load_weights(st[s], s);
  }
  onnxruntime::cuda::PdlWait();
  // The main loop reloads every stage without a bound check, so that its loads start while it still computes. The last
  // steps only consume.
  int i = 0;
  for (; i + 2 * Depth - 1 < iters; i += Depth) {
#pragma unroll
    for (int s = 0; s < Depth; ++s) {
      consume(st[s], i + s);
      load_weights(st[s], i + s + Depth);
    }
  }
#pragma unroll
  for (int s = 0; s < 2 * Depth - 1; ++s) {
    if (i + s < iters) {
      consume(st[s % Depth], i + s);
      if (s < Depth - 1 && i + s + Depth < iters) load_weights(st[s], i + s + Depth);
    }
  }

  // The sums of the warps, in rounds of as many tiles as fit into 32 KB: a block has 48 KB on most devices.
  constexpr int kTiles = ColTiles * RowTiles;
  constexpr int kRound = Splits > 1 || kTiles <= 64 / KWarps ? kTiles : 64 / KWarps;
  __shared__ float4 partial[kRound][KWarps][32];
  // The sums are the products times kProductScale. Applying 1 / kProductScale, a power of two, after the global scale when it
  // enlarges and before it when it shrinks keeps intermediate values in range whenever the product is.
  const float global = *global_scale;
  constexpr float kUnscale = 1.0f / Codes::kProductScale;
  const auto rescale = [global](float v) { return kUnscale > 1.0f ? v * global * kUnscale : v * kUnscale * global; };
#pragma unroll
  for (int first = 0; first < kTiles; first += kRound) {
    if (first > 0) __syncthreads();
#pragma unroll
    for (int i = first; i < first + kRound && i < kTiles; ++i) {
      const float* v = acc[i / RowTiles][i % RowTiles];
      partial[i - first][warp][lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const auto block_sum = [&](int slot) {
      float4 sum = partial[slot][0][lane];
#pragma unroll
      for (int j = 1; j < KWarps; ++j) {
        const float4 p = partial[slot][j][lane];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
      return sum;
    };
#if __CUDA_ARCH__ >= 900
    if constexpr (Splits > 1) {
      // Rank 0 reads the sums of the other ranks after the first cluster barrier; they stay until it is done.
      for (int i = warp; i < kRound; i += KWarps) partial[i][0][lane] = block_sum(i);
      cooperative_groups::this_cluster().sync();
      if (cooperative_groups::this_cluster().block_rank() != 0) {
        cooperative_groups::this_cluster().sync();
        return;
      }
    }
#endif
    for (int i = warp; i < kRound && first + i < kTiles; i += KWarps) {
      const int tile = first + i;
      float4 sum;
      if constexpr (Splits > 1) {
        sum = partial[i][0][lane];
#if __CUDA_ARCH__ >= 900
#pragma unroll
        for (int r = 1; r < Splits; ++r) {
          const float4 p = *cooperative_groups::this_cluster().map_shared_rank(&partial[i][0][lane], r);
          sum.x += p.x;
          sum.y += p.y;
          sum.z += p.z;
          sum.w += p.w;
        }
#endif
      } else {
        sum = block_sum(i);
      }
      sum = make_float4(rescale(sum.x), rescale(sum.y), rescale(sum.z), rescale(sum.w));
      const int col = column + 16 * (tile / RowTiles);
      const int row = (tile % RowTiles) * 8 + 2 * t;
      if (swiglu) {
        // Lane g < 4 holds the gate columns g and g + 8 of a 16-column tile, and lane g + 4 the matching up columns.
        const float up_x = __shfl_xor_sync(0xffffffffu, sum.x, 16);
        const float up_y = __shfl_xor_sync(0xffffffffu, sum.y, 16);
        const float up_z = __shfl_xor_sync(0xffffffffu, sum.z, 16);
        const float up_w = __shfl_xor_sync(0xffffffffu, sum.w, 16);
        if (g < 4) {
          const int half_n = n / 2;
          const int ocol = (col - g) / 2 + g;
          const auto act = [](float gate, float up) {
            return Ops<T>::Out(SwiGluActivation<T>(Ops<T>::Round(gate), Ops<T>::Round(up), 0.f, 1.f, 0.f));
          };
          if (row < m) {
            out[static_cast<int64_t>(row) * half_n + ocol] = act(sum.x, up_x);
            out[static_cast<int64_t>(row) * half_n + ocol + 4] = act(sum.z, up_z);
          }
          if (row + 1 < m) {
            out[static_cast<int64_t>(row + 1) * half_n + ocol] = act(sum.y, up_y);
            out[static_cast<int64_t>(row + 1) * half_n + ocol + 4] = act(sum.w, up_w);
          }
        }
        continue;
      }
      if (row < m) {
        out[static_cast<int64_t>(row) * n + col] = Ops<T>::Out(sum.x);
        out[static_cast<int64_t>(row) * n + col + 8] = Ops<T>::Out(sum.z);
      }
      if (row + 1 < m) {
        out[static_cast<int64_t>(row + 1) * n + col] = Ops<T>::Out(sum.y);
        out[static_cast<int64_t>(row + 1) * n + col + 8] = Ops<T>::Out(sum.w);
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  if constexpr (Splits > 1) cooperative_groups::this_cluster().sync();
#endif
#endif
}

// False without launching when the device or the kernel image cannot run it.
template <typename T, typename Codes, int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks, int Splits = 1>
bool Launch(const Params& p, cudaStream_t stream) {
  if (p.n % (16 * ColTiles)) return false;
  auto* const kernel = &Kernel<T, Codes, KWarps, RowTiles, ColTiles, Depth, MinBlocks, Splits>;
  const auto* act = static_cast<const T*>(p.act);
  auto* out = static_cast<T*>(p.out);
  static onnxruntime::cuda::CudaPerDeviceFlag image_flag;
  if constexpr (Splits > 1) {
    if (p.device_sm < 90 ||
        !image_flag.Get([kernel](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, kernel); })) {
      return false;
    }
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(p.n / (16 * ColTiles), Splits);
    config.blockDim = dim3(KWarps * 32);
    config.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = Splits;
    attr[0].val.clusterDim.z = 1;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = onnxruntime::cuda::DensePdlEnabled() && p.constant_weights ? 2 : 1;
    if (cudaLaunchKernelEx(&config, kernel, act, p.weight, p.scales, p.global_scale, out, p.m, p.n, p.k, p.swiglu) !=
        cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    return true;
  } else {
    static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
    if (!sm80_image.Get([kernel](int /*device*/) { return onnxruntime::cuda::KernelImagesAtLeast(80, kernel); })) {
      return false;
    }
    const dim3 grid(p.n / (16 * ColTiles));
    const dim3 block(KWarps * 32);
    if (!p.constant_weights) {  // a runtime weight must not be read before its producer has finished
      kernel<<<grid, block, 0, stream>>>(act, p.weight, p.scales, p.global_scale, out, p.m, p.n, p.k, p.swiglu);
      return cudaGetLastError() == cudaSuccess;
    }
    return onnxruntime::cuda::LaunchKernelPdl(image_flag, kernel, grid, block, 0, stream, act, p.weight, p.scales,
                                              p.global_scale, out, p.m, p.n, p.k, p.swiglu) == cudaSuccess;
  }
}

#endif  // __CUDACC__

}  // namespace onnxruntime::contrib::cuda::fp4_decode
