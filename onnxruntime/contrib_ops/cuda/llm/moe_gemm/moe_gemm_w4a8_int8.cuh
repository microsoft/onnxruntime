// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// SM80+/SM120 W4A8 INT8xINT8 (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) grouped-GEMM prefill
// engine for symmetric block_size=32 SM80-prepacked INT4 QMoE (BF16 activations/outputs/scales).
//
// Key design properties:
//   1. Because weight group_size == 32 == MMA K == 32, every m16n8k32 instruction maps 1:1 to a single
//      weight scale group. Unpacking 8 SM80-interleaved INT4 nibbles (uint32_t w) into two signed INT8
//      MMA B operands (b0, b1 in [-8, +7]) takes 7 integer ALU ops with zero FP/BF16 conversion.
//   2. Activation quantization writes each 32-element group directly in the SM80 nibble permutation order,
//      eliminating all bit shuffling from the GEMM inner loop.
//   3. Integer accumulator magnitude per K=32 group is bounded by 32 * 127 * 8 = 32,512 < 2^15, so
//      int32 -> float conversion uses exact IEEE-754 magic-bias addition (IADD3 + FADD on full-rate
//      INT32/FP32 pipes, bypassing the slower XU I2F pipe).
//   4. FC1 fuses interleaved [gate, up] SwiGLU directly in registers (each thread holds both even=gate
//      and odd=up columns of its MMA D fragment), eliminating the separate doGatedActivation pass.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdlib>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace onnxruntime::llm::kernels::fpA_intB_gemv {
namespace moe_w4a8 {

constexpr int kBM = 64;
constexpr int kBN = 128;
constexpr int kBK = 64;        // two K=32 weight scale groups per pipeline stage
constexpr int kStages = 4;     // circular buffers for the prior, current, and two queued tiles
constexpr int kThreads = 256;  // 8 warps: 2 along M (WM=32) x 4 along N (WN=32)

struct TileDesc {
  int expert;
  int row_start;
  int row_count;
};

#if defined(__CUDACC__)

__device__ __forceinline__ uint32_t SmemPtr32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void CpAsync16(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t dst = SmemPtr32(smem_dst);
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem_src), "r"(src_bytes));
#else
  (void)smem_dst;
  (void)gmem_src;
  (void)pred;
#endif
}

__device__ __forceinline__ void CpAsyncCommit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kKeep>
__device__ __forceinline__ void CpAsyncWait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kKeep) : "memory");
#endif
}

__device__ __forceinline__ void LdMatrixX4(uint32_t (&dst)[4], const void* smem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = SmemPtr32(smem_src);
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
               : "r"(addr));
#else
  (void)dst;
  (void)smem_src;
#endif
}

__device__ __forceinline__ void MmaM16N8K32S8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(0), "r"(0), "r"(0), "r"(0));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
#endif
}

// Unpacks 8 unsigned 4-bit nibbles (in [0..15]) from SM80 weight word `w` into two packed int8x4
// MMA B registers (in [-8..+7]) using fused lop3.b32 (5 ALU ops, zero carry across byte lanes).
__device__ __forceinline__ void UnpackInt4WordToInt8Pair(uint32_t w, uint32_t& b0, uint32_t& b1) {
  uint32_t e, o;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(e) : "r"(w), "n"(0x0F0F0F0Fu), "n"(0x80808080u));
  b0 = (e - 0x08080808u) ^ 0x80808080u;
  const uint32_t wh = w >> 4;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(o) : "r"(wh), "n"(0x0F0F0F0Fu), "n"(0x80808080u));
  b1 = (o - 0x08080808u) ^ 0x80808080u;
}

// On SM120, I2F runs on the XU pipe in parallel with FMA/INT32 pipes; on older arches use exact magic-bias add.
__device__ __forceinline__ float FastSmallIntToFloat(int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  return static_cast<float>(c);
#else
  return __uint_as_float(static_cast<uint32_t>(c) + 0x4B400000u) - 12582912.0f;
#endif
}

__device__ __forceinline__ int8_t QuantizeElemInt8(float v, float inv_scale) {
  const int qi = __float2int_rn(v * inv_scale);
  return static_cast<int8_t>(qi > 127 ? 127 : (qi < -127 ? -127 : qi));
}

__device__ __forceinline__ uint32_t Pack4Int8(int8_t a, int8_t b, int8_t c, int8_t d) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

// Quantizes one 32-element BF16 activation group into the exact SM80-matched 32-byte permuted INT8 layout:
//   bytes  0..15: for t=0..3 -> {2t, 16+2t, 2t+1, 16+2t+1}
//   bytes 16..31: for t=0..3 -> {8+2t, 24+2t, 8+2t+1, 24+2t+1}
// kPreScale multiplies each value by an exact 2^64 before applying inv_scale (see StorePermutedGroup32Safe).
template <bool kPreScale = false>
__device__ __forceinline__ void StorePermutedGroup32(const __nv_bfloat16* src, float inv_scale, int8_t* dst) {
  const uint4 v0 = *reinterpret_cast<const uint4*>(src);       // 0..7
  const uint4 v1 = *reinterpret_cast<const uint4*>(src + 8);   // 8..15
  const uint4 v2 = *reinterpret_cast<const uint4*>(src + 16);  // 16..23
  const uint4 v3 = *reinterpret_cast<const uint4*>(src + 24);  // 24..31

  auto unpack_pair = [](uint32_t raw, float& lo, float& hi) {
    const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f = __bfloat1622float2(p);
    lo = f.x;
    hi = f.y;
  };

  uint4 out0, out1;
  auto pack_t = [&](uint32_t r_lo, uint32_t r_hi) -> uint32_t {
    float a0, a1, b0, b1;
    unpack_pair(r_lo, a0, a1);
    unpack_pair(r_hi, b0, b1);
    if constexpr (kPreScale) {
      a0 *= 0x1p64f;
      a1 *= 0x1p64f;
      b0 *= 0x1p64f;
      b1 *= 0x1p64f;
    }
    return Pack4Int8(QuantizeElemInt8(a0, inv_scale), QuantizeElemInt8(b0, inv_scale),
                     QuantizeElemInt8(a1, inv_scale), QuantizeElemInt8(b1, inv_scale));
  };

  out0.x = pack_t(v0.x, v2.x);
  out0.y = pack_t(v0.y, v2.y);
  out0.z = pack_t(v0.z, v2.z);
  out0.w = pack_t(v0.w, v2.w);

  out1.x = pack_t(v1.x, v3.x);
  out1.y = pack_t(v1.y, v3.y);
  out1.z = pack_t(v1.z, v3.z);
  out1.w = pack_t(v1.w, v3.w);

  *reinterpret_cast<uint4*>(dst) = out0;
  *reinterpret_cast<uint4*>(dst + 16) = out1;
}

// Quantizes a group with codes round(127 * v / max_abs). When 127 / max_abs overflows FP32 (max_abs below about
// 3.7e-37, which BF16 can represent), the values and max_abs are first scaled by an exact 2^64. A non-finite
// max_abs stores zero codes; its NaN scale marks the row for FixNonFiniteW4A8RowsKernel.
__device__ __forceinline__ void StorePermutedGroup32Safe(const __nv_bfloat16* src, float max_abs, int8_t* dst) {
  const float inv_scale = (max_abs > 0.0f && isfinite(max_abs)) ? 127.0f / max_abs : 0.0f;
  if (isfinite(inv_scale)) {
    StorePermutedGroup32(src, inv_scale, dst);
  } else {
    StorePermutedGroup32<true>(src, 127.0f / (max_abs * 0x1p64f), dst);
  }
}

// Scale stored for a group or row: NaN when it holds a non-finite value (fmaxf would drop a NaN from max_abs). The
// INT8 GEMM output of such a row is non-finite, and FixNonFiniteW4A8RowsKernel recomputes it from the BF16 inputs.
__device__ __forceinline__ float RowInt8Scale(float max_abs, bool nonfinite) {
  if (nonfinite) return __int_as_float(0x7fffffff);
  return (max_abs > 0.0f) ? (max_abs * (1.0f / 127.0f)) : 0.0f;
}

// Quantizes [num_rows, K] BF16 -> [num_rows, K] permuted INT8 + per-row FP32 scales [num_rows].
// One CTA per row; K must be a multiple of 32.
template <bool kPerGroupScale>
__global__ void QuantizeRowsInt8PermutedKernel(const __nv_bfloat16* __restrict__ src,
                                               int8_t* __restrict__ dst,
                                               float* __restrict__ scales,
                                               int64_t num_rows, int K) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= num_rows) return;
  const int num_groups = K >> 5;
  const __nv_bfloat16* srow = src + row * K;
  int8_t* drow = dst + row * K;

  if constexpr (kPerGroupScale) {
    float* sc_row = scales + row * num_groups;
    for (int g = static_cast<int>(threadIdx.x); g < num_groups; g += static_cast<int>(blockDim.x)) {
      const __nv_bfloat16* gp = srow + g * 32;
      float mx = 0.0f;
      bool nonfinite = false;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 v = *reinterpret_cast<const uint4*>(gp + u * 8);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
          mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
          nonfinite |= !isfinite(f.x) || !isfinite(f.y);
        }
      }
      sc_row[g] = RowInt8Scale(mx, nonfinite);
      StorePermutedGroup32Safe(gp, nonfinite ? 0.0f : mx, drow + g * 32);
    }
  } else {
    float mx = 0.0f;
    bool nonfinite = false;
    for (int g = static_cast<int>(threadIdx.x); g < num_groups; g += static_cast<int>(blockDim.x)) {
      const __nv_bfloat16* gp = srow + g * 32;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 v = *reinterpret_cast<const uint4*>(gp + u * 8);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
          mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
          nonfinite |= !isfinite(f.x) || !isfinite(f.y);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    __shared__ float smem_max[8];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    if (lane == 0) smem_max[warp] = mx;
    const bool row_nonfinite = __syncthreads_or(nonfinite) != 0;
    if (warp == 0) {
      float v = (lane < nwarps) ? smem_max[lane] : 0.0f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
      }
      if (lane == 0) smem_max[0] = v;
    }
    __syncthreads();
    const float row_max = row_nonfinite ? 0.0f : smem_max[0];
    if (threadIdx.x == 0) scales[row] = RowInt8Scale(row_max, row_nonfinite);
    for (int g = static_cast<int>(threadIdx.x); g < num_groups; g += static_cast<int>(blockDim.x)) {
      StorePermutedGroup32Safe(srow + g * 32, row_max, drow + g * 32);
    }
  }
}

// Single-CTA (< 1.5 us) tile table builder mapping each M-tile index to (expert, row_start, row_count).
__global__ void BuildMoeTilesKernel(const int64_t* __restrict__ expert_first_token_offset,
                                    int num_experts,
                                    TileDesc* __restrict__ tiles,
                                    int* __restrict__ d_num_tiles) {
  __shared__ int s_counts[512];
  __shared__ int s_offsets[512];
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < num_experts; e += static_cast<int>(blockDim.x)) {
    const int64_t s0 = expert_first_token_offset[e];
    const int64_t s1 = expert_first_token_offset[e + 1];
    const int m = static_cast<int>(s1 - s0);
    s_counts[e] = (m > 0) ? ((m + kBM - 1) / kBM) : 0;
  }
  __syncthreads();
  if (tid == 0) {
    int total = 0;
    for (int e = 0; e < num_experts; ++e) {
      s_offsets[e] = total;
      total += s_counts[e];
    }
    *d_num_tiles = total;
  }
  __syncthreads();
  for (int e = tid; e < num_experts; e += static_cast<int>(blockDim.x)) {
    const int nt = s_counts[e];
    if (nt > 0) {
      const int base = s_offsets[e];
      const int start = static_cast<int>(expert_first_token_offset[e]);
      const int end = static_cast<int>(expert_first_token_offset[e + 1]);
      for (int t = 0; t < nt; ++t) {
        const int r0 = start + t * kBM;
        const int rem = end - r0;
        tiles[base + t] = TileDesc{e, r0, rem < kBM ? rem : kBM};
      }
    }
  }
}

__device__ __forceinline__ __nv_bfloat16 ApplyW4A8Swiglu(float gate, float linear, float swiglu_alpha,
                                                         float swiglu_beta, float swiglu_limit,
                                                         bool swiglu_limit_after_activation, bool is_situ) {
  if (is_situ) {
    const float act_g = (swiglu_alpha * tanhf(gate / swiglu_alpha)) * (1.0f / (1.0f + expf(-gate)));
    const float act_u = (swiglu_beta > 0.0f) ? (swiglu_beta * tanhf(linear / swiglu_beta)) : linear;
    return __float2bfloat16_rn(act_g * act_u);
  }
  if (isfinite(swiglu_limit)) {
    if (!swiglu_limit_after_activation) {
      gate = fminf(gate, swiglu_limit);
    }
    linear = fminf(fmaxf(linear, -swiglu_limit), swiglu_limit);
  }
  linear += swiglu_beta;
  const float sig = 1.0f / (1.0f + expf(-swiglu_alpha * gate));
  // SiLU's limit is zero where exp(-alpha * gate) overflows, as on the BF16 path.
  const bool silu_limit_is_zero =
      (swiglu_alpha > 0.0f && gate == -CUDART_INF_F) || (swiglu_alpha < 0.0f && gate == CUDART_INF_F);
  float act = silu_limit_is_zero ? 0.0f : gate * sig;
  if (swiglu_limit_after_activation) {
    act = fminf(act, swiglu_limit);
  }
  return __float2bfloat16_rn(act * linear);
}

// Logical element of a 32-element activation group stored at permuted byte p (see StorePermutedGroup32).
__device__ __forceinline__ int PermutedGroup32Element(int p) {
  return ((p >> 4) << 3) + ((p & 1) << 4) + 2 * ((p & 15) >> 2) + ((p >> 1) & 1);
}

// Recomputes rows whose INT8 activations carry a NaN scale (a non-finite input) from their BF16 inputs with the
// BF16 path's dequantized weights, so infinities keep their signs through the projections and the SwiGLU clamps
// instead of becoming NaN. A block looks at kFixRowsPerBlock expanded rows and usually finds nothing to do.
//   src and A_scales rows are src_row_map[row] % num_src_rows when src_row_map is set, else the expanded row itself.
constexpr int kFixRowsPerBlock = 64;

template <bool kSwiglu, bool kPerGroupScale>
__global__ void FixNonFiniteW4A8RowsKernel(const __nv_bfloat16* __restrict__ src,
                                           const int* __restrict__ src_row_map,
                                           int64_t num_src_rows,
                                           const float* __restrict__ A_scales,
                                           const int64_t* __restrict__ expert_first_token_offset,
                                           int num_experts,
                                           const uint8_t* __restrict__ W_u4,
                                           const __nv_bfloat16* __restrict__ W_scales,
                                           const __nv_bfloat16* __restrict__ bias,
                                           __nv_bfloat16* __restrict__ out,
                                           int64_t num_rows, int N, int K,
                                           int64_t weight_expert_stride,
                                           int64_t scale_expert_stride,
                                           float swiglu_alpha, float swiglu_beta, float swiglu_limit,
                                           bool swiglu_limit_after_activation, bool row_parallel_fixup,
                                           bool is_situ) {
  const int num_groups = K >> 5;
  const auto source_row = [&](int64_t row) {
    return (src_row_map != nullptr) ? static_cast<int64_t>(src_row_map[row]) % num_src_rows : row;
  };
  const auto is_nonfinite = [&](int64_t row) {
    if constexpr (kPerGroupScale) {
      const float* row_scales = A_scales + source_row(row) * num_groups;
      bool found = false;
      for (int g = 0; g < num_groups; ++g) found |= isnan(row_scales[g]);
      return found;
    } else {
      return static_cast<bool>(isnan(A_scales[source_row(row)]));
    }
  };
  const int rows_per_block = row_parallel_fixup ? 1 : kFixRowsPerBlock;
  const int64_t first_row = static_cast<int64_t>(blockIdx.x) * rows_per_block;
  __shared__ bool s_nonfinite[kFixRowsPerBlock];
  bool any = false;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < rows_per_block) {
    const int64_t row = first_row + tid;
    any = row < num_rows && is_nonfinite(row);
    s_nonfinite[tid] = any;
  }
  if (__syncthreads_or(any) == 0) return;

  for (int r = 0; r < rows_per_block; ++r) {
    if (!s_nonfinite[r]) continue;
    const int64_t row = first_row + r;
    int lo = 0;
    int hi = num_experts;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (expert_first_token_offset[mid] <= row) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int expert = lo;
    const int64_t src_row = source_row(row);
    const __nv_bfloat16* x = src + src_row * K;
    const uint8_t* w_exp = W_u4 + static_cast<int64_t>(expert) * weight_expert_stride;
    const __nv_bfloat16* sw_exp = W_scales + static_cast<int64_t>(expert) * scale_expert_stride;
    const __nv_bfloat16* b_exp = (bias != nullptr) ? bias + static_cast<int64_t>(expert) * N : nullptr;
    const int64_t row_bytes = 2 * static_cast<int64_t>(K);

    auto project = [&](int n) -> float {
      // SM80 layout: four interleaved columns per 2K-byte row; within each 64-element K tile, column n & 3 owns two
      // 16-byte halves. Byte b of a half holds the low (k_mma = b) and high (k_mma = 16 + b) nibbles.
      const uint8_t* w_col = w_exp + static_cast<int64_t>(n >> 2) * row_bytes + (n & 3) * 32;
      float acc = 0.0f;
      for (int g = 0; g < num_groups; ++g) {
        const uint8_t* w_half = w_col + (g >> 1) * 128 + (g & 1) * 16;
        const float scale = __bfloat162float(sw_exp[static_cast<int64_t>(g) * N + n]);
        const __nv_bfloat16* xg = x + g * 32;
#pragma unroll 4
        for (int p = 0; p < 32; ++p) {
          const uint8_t byte = w_half[p & 15];
          const int q = static_cast<int>((p < 16) ? (byte & 0xF) : (byte >> 4)) - 8;
          const float w = __bfloat162float(__float2bfloat16_rn(static_cast<float>(q) * scale));
          acc = fmaf(w, __bfloat162float(xg[PermutedGroup32Element(p)]), acc);
        }
      }
      return acc + ((b_exp != nullptr) ? __bfloat162float(b_exp[n]) : 0.0f);
    };

    if constexpr (kSwiglu) {
      for (int c = static_cast<int>(threadIdx.x); c < N / 2; c += static_cast<int>(blockDim.x)) {
        out[row * (N / 2) + c] = ApplyW4A8Swiglu(project(2 * c), project(2 * c + 1), swiglu_alpha, swiglu_beta,
                                                 swiglu_limit, swiglu_limit_after_activation, is_situ);
      }
    } else {
      for (int n = static_cast<int>(threadIdx.x); n < N; n += static_cast<int>(blockDim.x)) {
        out[row * N + n] = __float2bfloat16_rn(project(n));
      }
    }
  }
}

// Grouped W4A8 INT8xINT8 (m16n8k32.s32.s8.s8.s32) GEMM kernel for SM80+/SM120.
// Grid: (N / kBN, max_m_tiles), Block: 256 threads (2x4 warps).
//   kSwiglu == true : FC1 with interleaved [gate, up] columns -> writes BF16 [M, N/2] directly.
//   kSwiglu == false: FC2 -> writes BF16 [M, N].
// Half of the tiles of a prompt of 2,000 tokens are not full. A warp skips the 16-row groups without routes, and as the
// warps take turns with these groups, both have work until the tile has less than 17 routes.
// With a row_map, row r of an expert is row row_map[r] % num_src_rows of A_i8 and A_scales. A prompt has top-k times
// fewer rows than routes, so FC1 reads its activations from the L2 cache instead of from a copy per route.
template <bool kSwiglu, bool kPerGroupScale>
__global__ void __launch_bounds__(kThreads, 2) MoeGemmW4A8Int8Kernel(
    const int8_t* __restrict__ A_i8,
    const float* __restrict__ A_scales,
    const int* __restrict__ row_map, int num_src_rows,
    const uint8_t* __restrict__ W_u4,
    const __nv_bfloat16* __restrict__ W_scales,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    const TileDesc* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    int N, int K,
    int64_t weight_expert_stride,
    int64_t scale_expert_stride,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit,
    bool swiglu_limit_after_activation, bool is_situ) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int m_tile_idx = static_cast<int>(blockIdx.y);
  if (m_tile_idx >= *d_num_tiles) return;

  const TileDesc td = tiles[m_tile_idx];
  const int expert = td.expert;
  const int row0 = td.row_start;
  const int row_count = td.row_count;
  const int col0 = static_cast<int>(blockIdx.x) * kBN;

  const auto source_row = [&](int row) { return row_map != nullptr ? row_map[row] % num_src_rows : row; };

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // 0..7
  const int t = lane & 3;    // 0..3
  const int wm = warp >> 2;  // 0..1 (owns rows 16 wm .. 16 wm + 15 of both halves of the tile)
  const int wn = warp & 3;   // 0..3 (each owns 32 cols = 4 x 8)

  // Shared memory layout (~37 KB for 4 stages, allowing 2 CTAs/SM):
  //   smem_a : [4][64][64] int8 (XOR-swizzled on 16B chunks: phys_c16 = c16 ^ (row & 3))
  //   smem_w : [4][128][32] uint8 (half_k XOR-swizzled by (col >> 2) & 1 for 0 bank conflicts)
  //   smem_sw: [4][2][128] bf16
  //   smem_sa: [4][64][2] float (only when kPerGroupScale == true)
  __shared__ __align__(16) int8_t smem_a[kStages][kBM][kBK];
  __shared__ __align__(16) uint8_t smem_w[kStages][kBN][kBK / 2];
  __shared__ __align__(16) __nv_bfloat16 smem_sw[kStages][2][kBN];
  __shared__ __align__(16) float smem_sa[kPerGroupScale ? kStages : 1][kPerGroupScale ? kBM : 1][2];

  const int64_t row_bytes = 2 * static_cast<int64_t>(K);
  const uint8_t* w_exp = W_u4 + static_cast<int64_t>(expert) * weight_expert_stride;
  const __nv_bfloat16* sw_exp = W_scales + static_cast<int64_t>(expert) * scale_expert_stride + col0;
  const int num_k_tiles = K / kBK;
  const int num_groups = K >> 5;

  // Thread mapping for A_i8 cp.async: 256 threads -> 64 rows x 4 chunks of 16B.
  const int a_row = tid >> 2;  // 0..63
  const int a_c16 = tid & 3;   // 0..3 (16B chunk along K=64)
  const int a_c16_phys = a_c16 ^ (a_row & 3);
  const bool a_valid = a_row < row_count;
  const int8_t* a_gmem_base = A_i8 + static_cast<int64_t>(source_row(row0 + (a_valid ? a_row : 0))) * K + a_c16 * 16;

  // Thread mapping for W_u4 cp.async: 256 threads -> 32 interleaved rows x 8 chunks of 16B (= 4 cols x 2 halves).
  const int w_irow = tid >> 3;  // 0..31 (interleaved 4-col row inside BN=128)
  const int w_sub = tid & 7;    // 0..7 (col_in_row = w_sub >> 1, half_k = w_sub & 1)
  const int w_col_local = (w_irow << 2) + (w_sub >> 1);
  const int w_hk = w_sub & 1;
  const int w_hk_phys = w_hk ^ (w_irow & 1);
  const uint8_t* w_gmem_base = w_exp + static_cast<int64_t>((col0 >> 2) + w_irow) * row_bytes + w_sub * 16;

  // Thread mapping for W_scales cp.async: 32 threads load 2 groups x 128 bf16 (= 32 x 16B).
  const int sw_hk = tid >> 4;        // 0..1 (for tid < 32)
  const int sw_c8 = (tid & 15) * 8;  // 0..120

  const float* sa_row = nullptr;
  if constexpr (kPerGroupScale) {
    if (tid < row_count) sa_row = A_scales + static_cast<int64_t>(source_row(row0 + tid)) * num_groups;
  }

  auto issue_stage = [&](int kt, int stage) {
    CpAsync16(&smem_a[stage][a_row][a_c16_phys * 16], a_gmem_base + kt * kBK, a_valid);
    CpAsync16(&smem_w[stage][w_col_local][w_hk_phys * 16], w_gmem_base + kt * 128, true);
    if (tid < 32) {
      CpAsync16(&smem_sw[stage][sw_hk][sw_c8], sw_exp + static_cast<int64_t>(kt * 2 + sw_hk) * N + sw_c8, true);
    }
    if constexpr (kPerGroupScale) {
      if (tid < kBM) {
        if (tid < row_count) {
          const float* sp = sa_row + kt * 2;
          smem_sa[stage][tid][0] = sp[0];
          smem_sa[stage][tid][1] = sp[1];
        } else {
          smem_sa[stage][tid][0] = 0.0f;
          smem_sa[stage][tid][1] = 0.0f;
        }
      }
    }
    CpAsyncCommit();
  };

  constexpr int kPendingStages = 2;
#pragma unroll
  for (int s = 0; s < kPendingStages; ++s) {
    if (s < num_k_tiles) {
      issue_stage(s, s);
    }
  }

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc[mi][ni][e] = 0.0f;
      }
    }
  }

  // Precompute ldmatrix addresses for the two M-tiles (16x32 int8 each) and two K-halves.
  // For ldmatrix.x4.m8n8: lane 0..15 load matrix 0,1 (bytes 0..15 of rows 0..15);
  //                       lane 16..31 load matrix 2,3 (bytes 16..31 of rows 0..15).
  const int ldm_row_off = lane & 15;
  const int ldm_half16 = lane >> 4;  // 0 or 1 (which 16B half within the 32B group)

#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int stage = kt % kStages;
    const int next_kt = kt + kPendingStages;
    if (next_kt < num_k_tiles) {
      issue_stage(next_kt, next_kt % kStages);
      // Drain this tile and the next, leaving at most the newest load pending.
      CpAsyncWait<kPendingStages - 1>();
    } else {
      CpAsyncWait<0>();
    }
    // Also keeps the stage that the next iteration overwrites until every warp has read it.
    __syncthreads();

    const auto multiply = [&](auto active_m_tiles) {
      constexpr int kMTiles = decltype(active_m_tiles)::value;
#pragma unroll
      for (int hk = 0; hk < 2; ++hk) {
        // Load the A fragments (each 16x32 int8) via ldmatrix.x4.
        uint32_t a_frag[kMTiles][4];
        const int c16_logical = hk * 2 + ldm_half16;
#pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
          const int r = wm * 16 + mi * 32 + ldm_row_off;
          const int c16_phys = c16_logical ^ (r & 3);
          LdMatrixX4(a_frag[mi], &smem_a[stage][r][c16_phys * 16]);
        }

        float sa0[kMTiles], sa1[kMTiles];
        if constexpr (kPerGroupScale) {
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            const int r0 = wm * 16 + mi * 32 + g;
            sa0[mi] = smem_sa[stage][r0][hk];
            sa1[mi] = smem_sa[stage][r0 + 8][hk];
          }
        }

        // Preload and unpack all 4 N-tile B operands & scales so MMA issues stay back-to-back
        // and overlap Tensor Core latency with FP32 scale-accumulate.
        uint32_t b0_all[4], b1_all[4];
        float2 sw_all[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int col_g = wn * 32 + ni * 8 + g;
          const int hk_phys = hk ^ ((col_g >> 2) & 1);
          const uint32_t w_word = *reinterpret_cast<const uint32_t*>(&smem_w[stage][col_g][hk_phys * 16 + t * 4]);
          UnpackInt4WordToInt8Pair(w_word, b0_all[ni], b1_all[ni]);
          const int col_d0 = wn * 32 + ni * 8 + 2 * t;
          const __nv_bfloat162 sw_pair = *reinterpret_cast<const __nv_bfloat162*>(&smem_sw[stage][hk][col_d0]);
          sw_all[ni] = __bfloat1622float2(sw_pair);
        }

        // Issue all MMAs of this K=32 group first so their latency hides behind each other and scaling.
        int32_t c_buf[4][kMTiles][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) MmaM16N8K32S8(c_buf[ni][mi], a_frag[mi], b0_all[ni], b1_all[ni]);
        }

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const float2 sw = sw_all[ni];
#pragma unroll
          for (int mi = 0; mi < kMTiles; ++mi) {
            const float f0 = FastSmallIntToFloat(c_buf[ni][mi][0]);
            const float f1 = FastSmallIntToFloat(c_buf[ni][mi][1]);
            const float f2 = FastSmallIntToFloat(c_buf[ni][mi][2]);
            const float f3 = FastSmallIntToFloat(c_buf[ni][mi][3]);
            if constexpr (kPerGroupScale) {
              const float s00 = sa0[mi] * sw.x;
              const float s01 = sa0[mi] * sw.y;
              const float s10 = sa1[mi] * sw.x;
              const float s11 = sa1[mi] * sw.y;
              acc[mi][ni][0] = fmaf(f0, s00, acc[mi][ni][0]);
              acc[mi][ni][1] = fmaf(f1, s01, acc[mi][ni][1]);
              acc[mi][ni][2] = fmaf(f2, s10, acc[mi][ni][2]);
              acc[mi][ni][3] = fmaf(f3, s11, acc[mi][ni][3]);
            } else {
              acc[mi][ni][0] = fmaf(f0, sw.x, acc[mi][ni][0]);
              acc[mi][ni][1] = fmaf(f1, sw.y, acc[mi][ni][1]);
              acc[mi][ni][2] = fmaf(f2, sw.x, acc[mi][ni][2]);
              acc[mi][ni][3] = fmaf(f3, sw.y, acc[mi][ni][3]);
            }
          }
        }
      }
    };
    if (row_count > wm * 16 + 32) {
      multiply(std::integral_constant<int, 2>{});
    } else if (row_count > wm * 16) {
      multiply(std::integral_constant<int, 1>{});
    }
  }

  CpAsyncWait<0>();

  // Epilogue: apply per-row activation scale (if !kPerGroupScale), optional bias, optional fused SwiGLU.
  const __nv_bfloat16* b_exp = (bias != nullptr) ? (bias + static_cast<int64_t>(expert) * N + col0) : nullptr;
  auto apply_swiglu = [&](float gate, float linear) -> __nv_bfloat16 {
    return ApplyW4A8Swiglu(gate, linear, swiglu_alpha, swiglu_beta, swiglu_limit, swiglu_limit_after_activation,
                           is_situ);
  };

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r_lo = wm * 16 + mi * 32 + g;
    const int r_hi = r_lo + 8;
    const float sc_lo = (!kPerGroupScale && r_lo < row_count) ? A_scales[source_row(row0 + r_lo)] : 1.0f;
    const float sc_hi = (!kPerGroupScale && r_hi < row_count) ? A_scales[source_row(row0 + r_hi)] : 1.0f;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c_local = wn * 32 + ni * 8 + 2 * t;
      const int c_global = col0 + c_local;
      float b0_val = 0.0f, b1_val = 0.0f;
      if (b_exp != nullptr) {
        const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(b_exp + c_local));
        b0_val = bf.x;
        b1_val = bf.y;
      }

      if (r_lo < row_count) {
        const float v0 = acc[mi][ni][0] * sc_lo + b0_val;
        const float v1 = acc[mi][ni][1] * sc_lo + b1_val;
        if constexpr (kSwiglu) {
          out[static_cast<int64_t>(row0 + r_lo) * (N / 2) + (c_global / 2)] = apply_swiglu(v0, v1);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(row0 + r_lo) * N + c_global) =
              __floats2bfloat162_rn(v0, v1);
        }
      }
      if (r_hi < row_count) {
        const float v2 = acc[mi][ni][2] * sc_hi + b0_val;
        const float v3 = acc[mi][ni][3] * sc_hi + b1_val;
        if constexpr (kSwiglu) {
          out[static_cast<int64_t>(row0 + r_hi) * (N / 2) + (c_global / 2)] = apply_swiglu(v2, v3);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(row0 + r_hi) * N + c_global) =
              __floats2bfloat162_rn(v2, v3);
        }
      }
    }
  }
#endif
}

template <bool kFc1PerGroup, bool kFc2PerGroup>
inline void LaunchW4A8PrefillPipeline(
    const __nv_bfloat16* input_activations,
    const int* permuted_row_to_unpermuted_row,
    const int64_t* expert_first_token_offset,
    const uint8_t* fc1_weights, const __nv_bfloat16* fc1_scales, const __nv_bfloat16* fc1_bias,
    const uint8_t* fc2_weights, const __nv_bfloat16* fc2_scales,
    void* permuted_data_ws,  // >= expanded_num_rows * hidden_size * 2 bytes
    void* fc1_result_ws,     // >= expanded_num_rows * inter_size * 2 bytes
    void* glu_inter_ws,      // unused (aliases fc2_out in CutlassMoeFCRunner)
    __nv_bfloat16* fc2_out,
    int64_t num_rows, int64_t expanded_num_rows,
    int hidden_size, int inter_size, int num_experts,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit,
    bool swiglu_limit_after_activation, bool is_situ,
    cudaStream_t stream) {
  auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t{255u}; };

  const int max_m_tiles = static_cast<int>((expanded_num_rows + kBM - 1) / kBM) + num_experts;
  const int fc1_groups = hidden_size >> 5;
  const int fc2_groups = inter_size >> 5;

  // Carve permuted_data_ws (size >= expanded_num_rows * hidden_size * 2 bytes):
  //   [0] reserved            : expanded_num_rows * hidden_size bytes
  //   [1] reserved            : expanded_num_rows * (kFc1PerGroup ? fc1_groups : 1) * sizeof(float)
  //   [2] a1_i8               : num_rows * hidden_size bytes
  //   [3] a1_scales           : num_rows * (kFc1PerGroup ? fc1_groups : 1) * 4 bytes
  //   [4] tiles               : max_m_tiles * sizeof(TileDesc)
  //   [5] d_num_tiles         : sizeof(int)
  // Keep the reserved prefix in sync with tiles_off and needed_fc2_prefix in moe_kernels.cu.
  uint8_t* ws1 = static_cast<uint8_t*>(permuted_data_ws);
  size_t off = 0;
  off += align256(static_cast<size_t>(expanded_num_rows) * hidden_size);
  off += align256(static_cast<size_t>(expanded_num_rows) * (kFc1PerGroup ? fc1_groups : 1) * sizeof(float));
  int8_t* a1_i8 = reinterpret_cast<int8_t*>(ws1 + off);
  off += align256(static_cast<size_t>(num_rows) * hidden_size);
  float* a1_sc = reinterpret_cast<float*>(ws1 + off);
  off += align256(static_cast<size_t>(num_rows) * (kFc1PerGroup ? fc1_groups : 1) * sizeof(float));
  TileDesc* tiles = reinterpret_cast<TileDesc*>(ws1 + off);
  off += align256(static_cast<size_t>(max_m_tiles) * sizeof(TileDesc));
  int* d_num_tiles = reinterpret_cast<int*>(ws1 + off);

  // Reuse the front of permuted_data_ws (a1_i8 and a1_sc are dead after FC1; caller verifies exp_a2_i8 + exp_a2_sc
  // fit before tiles/d_num_tiles, and this buffer is disjoint from fc2_out == overlapped_gemm1_gemm2_outputs).
  int8_t* exp_a2_i8 = reinterpret_cast<int8_t*>(ws1);
  float* exp_a2_sc = reinterpret_cast<float*>(ws1 + align256(static_cast<size_t>(expanded_num_rows) * inter_size));
  (void)glu_inter_ws;

  // 1. Build expert M-tile descriptors (1 CTA, < 1.5 us).
  BuildMoeTilesKernel<<<1, 256, 0, stream>>>(expert_first_token_offset, num_experts, tiles, d_num_tiles);

  // 2. Quantize every token once; FC1 reads the rows of its routes through the row map.
  const int q1_threads = (fc1_groups >= 64) ? 64 : 32;
  QuantizeRowsInt8PermutedKernel<kFc1PerGroup><<<static_cast<unsigned>(num_rows), q1_threads, 0, stream>>>(
      input_activations, a1_i8, a1_sc, num_rows, hidden_size);

  // 3. FC1 W4A8 grouped GEMM with fused interleaved SwiGLU -> BF16 [expanded_num_rows, inter_size].
  const int fc1_n = 2 * inter_size;
  const int64_t fc1_w_stride = static_cast<int64_t>(fc1_n) * hidden_size / 2;
  const int64_t fc1_s_stride = static_cast<int64_t>(hidden_size / 32) * fc1_n;
  const dim3 fc1_grid(static_cast<unsigned>(fc1_n / kBN), static_cast<unsigned>(max_m_tiles));
  MoeGemmW4A8Int8Kernel<true, kFc1PerGroup><<<fc1_grid, kThreads, 0, stream>>>(
      a1_i8, a1_sc, permuted_row_to_unpermuted_row, static_cast<int>(num_rows), fc1_weights, fc1_scales, fc1_bias,
      static_cast<__nv_bfloat16*>(fc1_result_ws), tiles, d_num_tiles,
      fc1_n, hidden_size, fc1_w_stride, fc1_s_stride,
      swiglu_alpha, swiglu_beta, swiglu_limit, swiglu_limit_after_activation, is_situ);
  const char* row_parallel_setting = std::getenv("ORT_QMOE_W4A8_NONFINITE_FIXUP_ROW_PARALLEL");
  const bool row_parallel_fixup = row_parallel_setting != nullptr && row_parallel_setting[0] == '1' &&
                                  row_parallel_setting[1] == '\0';
  const unsigned fix_blocks =
      static_cast<unsigned>(row_parallel_fixup ? expanded_num_rows
                                               : (expanded_num_rows + kFixRowsPerBlock - 1) / kFixRowsPerBlock);
  FixNonFiniteW4A8RowsKernel<true, kFc1PerGroup><<<fix_blocks, 128, 0, stream>>>(
      input_activations, permuted_row_to_unpermuted_row, num_rows, a1_sc, expert_first_token_offset,
      num_experts, fc1_weights, fc1_scales, fc1_bias, static_cast<__nv_bfloat16*>(fc1_result_ws),
      expanded_num_rows, fc1_n, hidden_size, fc1_w_stride, fc1_s_stride,
      swiglu_alpha, swiglu_beta, swiglu_limit, swiglu_limit_after_activation, row_parallel_fixup, is_situ);

  // 4. Quantize FC1 SwiGLU output [expanded_num_rows, inter_size] -> permuted INT8.
  const int q2_threads = (fc2_groups >= 32) ? 64 : 32;
  QuantizeRowsInt8PermutedKernel<kFc2PerGroup><<<static_cast<unsigned>(expanded_num_rows), q2_threads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(fc1_result_ws), exp_a2_i8, exp_a2_sc, expanded_num_rows, inter_size);

  // 5. FC2 W4A8 grouped GEMM -> BF16 [expanded_num_rows, hidden_size].
  const int64_t fc2_w_stride = static_cast<int64_t>(hidden_size) * inter_size / 2;
  const int64_t fc2_s_stride = static_cast<int64_t>(inter_size / 32) * hidden_size;
  const dim3 fc2_grid(static_cast<unsigned>(hidden_size / kBN), static_cast<unsigned>(max_m_tiles));
  MoeGemmW4A8Int8Kernel<false, kFc2PerGroup><<<fc2_grid, kThreads, 0, stream>>>(
      exp_a2_i8, exp_a2_sc, nullptr, 0, fc2_weights, fc2_scales, nullptr,
      fc2_out, tiles, d_num_tiles,
      hidden_size, inter_size, fc2_w_stride, fc2_s_stride,
      1.0f, 0.0f, std::numeric_limits<float>::infinity(), false, false);
  FixNonFiniteW4A8RowsKernel<false, kFc2PerGroup><<<fix_blocks, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(fc1_result_ws), nullptr, expanded_num_rows, exp_a2_sc,
      expert_first_token_offset, num_experts, fc2_weights, fc2_scales, nullptr, fc2_out,
      expanded_num_rows, hidden_size, inter_size, fc2_w_stride, fc2_s_stride,
      1.0f, 0.0f, std::numeric_limits<float>::infinity(), false, row_parallel_fixup, false);
}

#endif  // defined(__CUDACC__)

}  // namespace moe_w4a8
}  // namespace onnxruntime::llm::kernels::fpA_intB_gemv
