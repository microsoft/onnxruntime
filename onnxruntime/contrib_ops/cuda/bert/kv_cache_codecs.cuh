// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// CUDA device codecs for runtime KV cache formats (Design §2.1 & §3.5):
//   - Normalized Sylvester Hadamard rotation for power-of-2 head_dim in {32, 64, 128, 256}
//   - int8_g64 (FP16 RNE per-64 scale, symmetric [-127, 127], rotated K / unrotated V)
//   - fp8_token_head (one FP16 RNE scale per (token, kv_head), rotated K / unrotated V)
//   - nvfp4_g16 (FP8 E4M3 per-16 scale in u8, packed 2x FP4 E2M1 in u8, rotated K & V)
//   - k8v4 (rotated FP8 K + rotated NVFP4 V)
//   - Per-(token, kv_head) dynamic FP32 scales for INT8 and INT4

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace onnxruntime {
namespace contrib {
namespace cuda {

// ---- Normalized Sylvester Hadamard (self-inverse: forward == inverse) -------

template <int Columns>
__device__ __forceinline__ void KvHadamardD32ColumnsInplace(float (&v)[Columns], int lane) {
  constexpr unsigned kFullMask = 0xffffffffu;
#pragma unroll
  for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
      const float val = v[c];
      const float peer = __shfl_xor_sync(kFullMask, val, stride);
      v[c] = (lane & stride) == 0 ? __fadd_rn(val, peer) : __fsub_rn(peer, val);
    }
  }
}

// Warp-cooperative normalized Hadamard on one row of length HeadDim in {32, 64, 128, 256}.
// Element at coordinate (lane + 32 * r) resides in v[r].
template <int HeadDim>
__device__ __forceinline__ void KvNormalizedHadamardWarp(float (&v)[HeadDim / 32], int lane) {
  constexpr int R = HeadDim / 32;
  KvHadamardD32ColumnsInplace<R>(v, lane);
  if constexpr (R == 1) {
    // 1 / sqrt(32)
    v[0] = __fmul_rn(v[0], 0.17677669529663688f);
  } else if constexpr (R == 2) {
    const float a = v[0], b = v[1];
    v[0] = __fmul_rn(__fadd_rn(a, b), 0.125f);
    v[1] = __fmul_rn(__fsub_rn(a, b), 0.125f);
  } else if constexpr (R == 4) {
    const float a0 = __fadd_rn(v[0], v[1]), a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]), a3 = __fsub_rn(v[2], v[3]);
    constexpr float kNorm = 0.08838834764831844f;  // 1 / sqrt(128)
    v[0] = __fmul_rn(__fadd_rn(a0, a2), kNorm);
    v[1] = __fmul_rn(__fadd_rn(a1, a3), kNorm);
    v[2] = __fmul_rn(__fsub_rn(a0, a2), kNorm);
    v[3] = __fmul_rn(__fsub_rn(a1, a3), kNorm);
  } else if constexpr (R == 8) {
    // Fixed butterfly order; the rotated values must be bit-exact across kernels.
    float t0 = __fadd_rn(v[0], v[1]), t1 = __fsub_rn(v[0], v[1]);
    float t2 = __fadd_rn(v[2], v[3]), t3 = __fsub_rn(v[2], v[3]);
    float t4 = __fadd_rn(v[4], v[5]), t5 = __fsub_rn(v[4], v[5]);
    float t6 = __fadd_rn(v[6], v[7]), t7 = __fsub_rn(v[6], v[7]);

    float u0 = __fadd_rn(t0, t2), u2 = __fsub_rn(t0, t2);
    float u1 = __fadd_rn(t1, t3), u3 = __fsub_rn(t1, t3);
    float u4 = __fadd_rn(t4, t6), u6 = __fsub_rn(t4, t6);
    float u5 = __fadd_rn(t5, t7), u7 = __fsub_rn(t5, t7);

    constexpr float kNorm = 0.0625f;  // 1 / sqrt(256)
    v[0] = __fmul_rn(__fadd_rn(u0, u4), kNorm);
    v[1] = __fmul_rn(__fadd_rn(u1, u5), kNorm);
    v[2] = __fmul_rn(__fadd_rn(u2, u6), kNorm);
    v[3] = __fmul_rn(__fadd_rn(u3, u7), kNorm);
    v[4] = __fmul_rn(__fsub_rn(u0, u4), kNorm);
    v[5] = __fmul_rn(__fsub_rn(u1, u5), kNorm);
    v[6] = __fmul_rn(__fsub_rn(u2, u6), kNorm);
    v[7] = __fmul_rn(__fsub_rn(u3, u7), kNorm);
  }
}

__device__ __forceinline__ float KvWarpMax(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
  }
  return val;
}

// ---- FP8 E4M3FN <-> float (architecture-independent, exact IEEE/OCP E4M3FN) --
// Uses the cuda_fp8.h conversions directly (bit-identical to onnxruntime::Float8E4M3FN on CUDA >= 11.8), so the
// codecs also build with DISABLE_FLOAT8_TYPES; formats with FP8 tensors are then reported unavailable instead.

__device__ __forceinline__ float KvDecodeFp8E4M3(uint8_t bits) {
  return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3));
}

__device__ __forceinline__ uint8_t KvEncodeFp8E4M3(float x) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(fmaxf(-448.0f, fminf(448.0f, x)), __NV_SATFINITE, __NV_E4M3));
}

// ---- FP4 E2M1 <-> float (exact OCP E2M1: {0, 0.5, 1, 1.5, 2, 3, 4, 6}) -------

__device__ __forceinline__ float KvDecodeFp4E2M1(uint8_t nibble) {
  constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float m = kMag[nibble & 7u];
  return (nibble & 8u) ? -m : m;
}

// Round-to-nearest-even to signed FP4 E2M1 nibble (sign in bit 3, magnitude index in bits 0..2).
// Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
//   0.25 (even=0), 0.75 (even=2 -> 1.0), 1.25 (even=2 -> 1.0), 1.75 (even=4 -> 2.0),
//   2.5 (even=4 -> 2.0), 3.5 (even=6 -> 4.0), 5.0 (even=6 -> 4.0).
__device__ __forceinline__ uint8_t KvEncodeFp4E2M1(float x) {
  const uint8_t sign = (x < 0.0f) ? 8u : 0u;
  const float a = fabsf(x);
  uint8_t idx = 0;
  if (a <= 0.25f) {
    idx = 0;
  } else if (a < 0.75f) {
    idx = 1;
  } else if (a <= 1.25f) {
    idx = 2;
  } else if (a < 1.75f) {
    idx = 3;
  } else if (a <= 2.5f) {
    idx = 4;
  } else if (a < 3.5f) {
    idx = 5;
  } else if (a <= 5.0f) {
    idx = 6;
  } else {
    idx = 7;
  }
  return sign | idx;
}

// ---- Exact scale-formation rules -------------------------------------------

struct KvFp16ScaleParams {
  __half scale;
  float inv_scale;
};

__device__ __forceinline__ __half KvCptcFp16Scale(float scale) {
  return __float2half_rn(fminf(scale, 65504.0f));
}

template <int Columns>
__device__ __forceinline__ KvFp16ScaleParams KvCptcResidualScale(const float (&residual)[Columns]) {
  // The decoder has no per-row mean, so the scale must include any DC component of the residual.
  float sum_squares = 0.0f;
#pragma unroll
  for (int r = 0; r < Columns; ++r) sum_squares = fmaf(residual[r], residual[r], sum_squares);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_squares += __shfl_xor_sync(0xffffffffu, sum_squares, offset);
  }
  const __half scale = KvCptcFp16Scale(0.5f * sqrtf(sum_squares * (1.0f / (32 * Columns))));
  const float rounded = __half2float(scale);
  return {scale, rounded > 0.0f ? 1.0f / rounded : 0.0f};
}

__device__ __forceinline__ int KvCptcQuantizeMean(float mean, float inv_scale) {
  return inv_scale > 0.0f ? __float2int_rn(fminf(7.0f, fmaxf(-8.0f, mean * inv_scale))) + 8 : 8;
}

__device__ __forceinline__ __half KvCptcNormalizeResidual(float value, float inv_scale) {
  // Keep the half-precision Viterbi costs finite when the stored scale saturates.
  return __float2half_rn(inv_scale > 0.0f ? fminf(6.75f, fmaxf(-6.75f, value * inv_scale)) : 0.0f);
}

__device__ __forceinline__ KvFp16ScaleParams KvMakeInt8G64Scale(float absmax) {
  if (absmax <= 0.0f) {
    return {__float2half_rn(0.0f), 0.0f};
  }
  // Bound the scale to the finite FP16 range so very large (but finite) BF16/FP32 groups saturate instead of
  // producing an infinite scale, which would decode as 0 * inf = NaN. Tiny groups clamp to the smallest FP16
  // subnormal so a nonzero group never rounds to a zero scale and decodes as all zeros.
  constexpr float kMinScale = 0x1p-24f;
  constexpr float kMaxScale = 65504.0f;
  const __half s = __float2half_rn(fminf(kMaxScale, fmaxf(kMinScale, absmax / 127.0f)));
  const float rep = __half2float(s);
  return {s, rep > 0.0f ? (1.0f / rep) : 0.0f};
}

__device__ __forceinline__ KvFp16ScaleParams KvMakeFp8RowScale(float absmax) {
  if (absmax <= 0.0f) {
    return {__float2half_rn(0.0f), 0.0f};
  }
  constexpr float kMinScale = 0x1p-24f;
  constexpr float kMaxScale = 65504.0f;
  const float bounded = fminf(kMaxScale, fmaxf(kMinScale, absmax / 448.0f));
  const __half s = __float2half_rn(bounded);
  const float rep = __half2float(s);
  return {s, rep > 0.0f ? (1.0f / rep) : 0.0f};
}

struct KvNvfp4ScaleParams {
  uint8_t scale_e4m3;
  float inv_scale;
};

__device__ __forceinline__ KvNvfp4ScaleParams KvMakeNvfp4G16Scale(float absmax) {
  if (absmax <= 0.0f) {
    return {0u, 0.0f};
  }
  constexpr float kMinScale = 0x1p-9f;
  constexpr float kMaxScale = 448.0f;
  const float bounded = fminf(kMaxScale, fmaxf(kMinScale, absmax / 6.0f));
  const uint8_t code = KvEncodeFp8E4M3(bounded);
  const float rep = KvDecodeFp8E4M3(code);
  return {code, rep > 0.0f ? (1.0f / rep) : 0.0f};
}

// ---- Warp-cooperative row encoders shared by the generic append and the fused relative prologue ----
// One warp encodes one (slot, kv_head) row; v[r] holds coordinate (lane + 32 * r).

template <int HeadDim>
__device__ __forceinline__ void KvEncodeInt8G64RowWarp(const float (&v)[HeadDim / 32], int lane,
                                                       int8_t* __restrict__ dst, __half* __restrict__ s_dst) {
  // Each 64-element group spans two consecutive R indices (2 * g, 2 * g + 1), 32 lanes each.
  constexpr int kGroups = HeadDim / 64;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const float v0 = v[2 * g];
    const float v1 = v[2 * g + 1];
    const KvFp16ScaleParams qp = KvMakeInt8G64Scale(KvWarpMax(fmaxf(fabsf(v0), fabsf(v1))));
    const int q0 = qp.inv_scale == 0.0f ? 0 : __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v0 * qp.inv_scale)));
    const int q1 = qp.inv_scale == 0.0f ? 0 : __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v1 * qp.inv_scale)));
    dst[g * 64 + lane] = static_cast<int8_t>(q0);
    dst[g * 64 + lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
      s_dst[g] = qp.scale;
    }
  }
}

template <int HeadDim>
__device__ __forceinline__ void KvEncodeInt8PerTokenHeadRowWarp(
    const float (&v)[HeadDim / 32], int lane, int8_t* __restrict__ dst, float* __restrict__ s_dst) {
  constexpr int R = HeadDim / 32;
  float local_max = 0.0f;
#pragma unroll
  for (int r = 0; r < R; ++r) local_max = fmaxf(local_max, fabsf(v[r]));
  const float amax = KvWarpMax(local_max);
  const float s = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  const float inv = s > 0.0f ? (1.0f / s) : 0.0f;
  // A tiny scale can be finite while its reciprocal overflows, so 0 * inv would be NaN: divide by the scale instead.
  const bool divide = !isfinite(inv);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float scaled = divide ? v[r] / s : v[r] * inv;
    const int q = inv == 0.0f ? 0 : __float2int_rn(fmaxf(-127.0f, fminf(127.0f, scaled)));
    dst[lane + 32 * r] = static_cast<int8_t>(q);
  }
  if (lane == 0) s_dst[0] = s;
}

template <int HeadDim>
__device__ __forceinline__ void KvEncodeFp8RowWarp(const float (&v)[HeadDim / 32], int lane,
                                                   uint8_t* __restrict__ dst, __half* __restrict__ s_dst) {
  constexpr int R = HeadDim / 32;
  float local_max = 0.0f;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    local_max = fmaxf(local_max, fabsf(v[r]));
  }
  const KvFp16ScaleParams qp = KvMakeFp8RowScale(KvWarpMax(local_max));
#pragma unroll
  for (int r = 0; r < R; ++r) {
    dst[lane + 32 * r] = qp.inv_scale == 0.0f ? 0u : KvEncodeFp8E4M3(v[r] * qp.inv_scale);
  }
  if (lane == 0) {
    s_dst[0] = qp.scale;
  }
}

// row_s is warp-private scratch of HeadDim floats; contiguous 16-element groups pack two codes a byte.
template <int HeadDim>
__device__ __forceinline__ void KvEncodeNvfp4G16RowWarp(const float (&v)[HeadDim / 32], int lane,
                                                        float* __restrict__ row_s, uint8_t* __restrict__ dst,
                                                        uint8_t* __restrict__ s_dst) {
  constexpr int R = HeadDim / 32;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    row_s[lane + 32 * r] = v[r];
  }
  __syncwarp();
  constexpr int kGroups = HeadDim / 16;
  if (lane < kGroups) {
    const float* gptr = row_s + lane * 16;
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(gptr[i]));
    const KvNvfp4ScaleParams qp = KvMakeNvfp4G16Scale(amax);
    s_dst[lane] = qp.scale_e4m3;
    uint8_t* out_g = dst + lane * 8;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      const uint8_t lo = qp.inv_scale == 0.0f ? 0u : KvEncodeFp4E2M1(gptr[2 * pair] * qp.inv_scale);
      const uint8_t hi = qp.inv_scale == 0.0f ? 0u : KvEncodeFp4E2M1(gptr[2 * pair + 1] * qp.inv_scale);
      out_g[pair] = static_cast<uint8_t>((lo & 0x0fu) | ((hi & 0x0fu) << 4));
    }
  }
  __syncwarp();
}

// ---- In-place or out-of-place warp Hadamard kernel for Q (forward) or O (inverse) ----

template <typename T, int HeadDim>
__global__ void KvRotateHeadsKernel(const T* src,
                                    T* dst,
                                    int64_t total_heads) {
  const int64_t head_idx = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
  if (head_idx >= total_heads) return;
  const int lane = threadIdx.x & 31;
  constexpr int R = HeadDim / 32;
  const T* row_in = src + head_idx * HeadDim;
  T* row_out = dst + head_idx * HeadDim;
  float vals[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    vals[r] = static_cast<float>(row_in[lane + 32 * r]);
  }
  KvNormalizedHadamardWarp<HeadDim>(vals, lane);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    row_out[lane + 32 * r] = static_cast<T>(vals[r]);
  }
}

template <typename T>
inline cudaError_t LaunchKvRotateHeads(const T* src, T* dst, int64_t total_heads, int head_dim, cudaStream_t stream) {
  if (total_heads <= 0) return cudaSuccess;
  constexpr int kWarpsPerBlock = 8;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int blocks = static_cast<int>((total_heads + kWarpsPerBlock - 1) / kWarpsPerBlock);
  switch (head_dim) {
    case 32:
      KvRotateHeadsKernel<T, 32><<<blocks, kThreads, 0, stream>>>(src, dst, total_heads);
      break;
    case 64:
      KvRotateHeadsKernel<T, 64><<<blocks, kThreads, 0, stream>>>(src, dst, total_heads);
      break;
    case 128:
      KvRotateHeadsKernel<T, 128><<<blocks, kThreads, 0, stream>>>(src, dst, total_heads);
      break;
    case 256:
      KvRotateHeadsKernel<T, 256><<<blocks, kThreads, 0, stream>>>(src, dst, total_heads);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

// ---- SealKV RHT (seed-0 balanced +-1 signs + normalized Sylvester Hadamard) & L=10 CPTC codebook ----
//
// Each 32-bit word has popcount == 16 so every prefix of D in {32, 64, 128, 256} has exactly D/2 +1s and D/2 -1s.
// Forward: x' = H_D (diag(s) x). Inverse: x = diag(s) (H_D x'). Orthogonal: (H_D S)^T (H_D S) = I.

template <int HeadDim>
__device__ __forceinline__ void KvApplyRhtSignsWarp(float (&v)[HeadDim / 32], int lane) {
  static constexpr uint32_t kMasks[8] = {
      0x9B452DCCu, 0xF6895C94u, 0x7C254F61u, 0x256D31DCu,
      0x88255FD3u, 0x92BD70E1u, 0xD8E42DE1u, 0xAE1B855Cu};
  constexpr int R = HeadDim / 32;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const uint32_t flip = ((kMasks[r] >> lane) & 1u) << 31;
    v[r] = __uint_as_float(__float_as_uint(v[r]) ^ flip);
  }
}

template <int HeadDim>
__device__ __forceinline__ void KvRhtForwardWarp(float (&v)[HeadDim / 32], int lane) {
  KvApplyRhtSignsWarp<HeadDim>(v, lane);
  KvNormalizedHadamardWarp<HeadDim>(v, lane);
}

template <int HeadDim>
__device__ __forceinline__ void KvRhtInverseWarp(float (&v)[HeadDim / 32], int lane) {
  KvNormalizedHadamardWarp<HeadDim>(v, lane);
  KvApplyRhtSignsWarp<HeadDim>(v, lane);
}

template <typename T, typename U, int HeadDim, bool kInverse>
__global__ void KvRhtHeadsKernel(const T* src, U* dst, int64_t total_heads,
                                 int heads_per_token, int src_stride) {
  constexpr int R = HeadDim / 32;
  const int64_t head = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (head >= total_heads) return;

  const T* s = src + (src_stride == 0 ? head * HeadDim
                                      : (head / heads_per_token) * src_stride + (head % heads_per_token) * HeadDim);
  U* d = dst + head * HeadDim;
  float v[R];
#pragma unroll
  for (int r = 0; r < R; ++r) v[r] = static_cast<float>(s[lane + 32 * r]);
  if constexpr (kInverse) {
    KvRhtInverseWarp<HeadDim>(v, lane);
  } else {
    KvRhtForwardWarp<HeadDim>(v, lane);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) d[lane + 32 * r] = static_cast<U>(v[r]);
}

template <typename T, typename U>
inline cudaError_t LaunchKvRhtHeads(const T* src, U* dst, int64_t total_heads, int32_t head_dim,
                                    bool inverse, cudaStream_t stream, int heads_per_token = 0, int src_stride = 0) {
  if (total_heads <= 0) return cudaSuccess;
  constexpr int kWarpsPerBlock = 8;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int blocks = static_cast<int>((total_heads + kWarpsPerBlock - 1) / kWarpsPerBlock);
  auto launch = [&](auto hd_tag) {
    constexpr int kHD = decltype(hd_tag)::value;
    if (inverse) {
      KvRhtHeadsKernel<T, U, kHD, true><<<blocks, kThreads, 0, stream>>>(src, dst, total_heads, heads_per_token, src_stride);
    } else {
      KvRhtHeadsKernel<T, U, kHD, false><<<blocks, kThreads, 0, stream>>>(src, dst, total_heads, heads_per_token, src_stride);
    }
  };
  switch (head_dim) {
    case 32:
      launch(std::integral_constant<int, 32>{});
      break;
    case 64:
      launch(std::integral_constant<int, 64>{});
      break;
    case 128:
      launch(std::integral_constant<int, 128>{});
      break;
    case 256:
      launch(std::integral_constant<int, 256>{});
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

// SealKV L=10 CPTC reconstruction codebook (arXiv:2612.02036v1 Appendix E & G):
// a0 = 0x39C0, a1 = 0x4E00, 127 distinct E2M5 (bias=1) entries targeting N(0, 4) (std = 2.0008, range +-6.75).
// All 64 entries are exact in IEEE FP16.
__device__ __forceinline__ float KvSealKvCptcL10Value(uint32_t w) {
  // clang-format off
  static constexpr float kDown64[64] = {
      -6.750000f, -6.000000f, -5.625000f, -5.375000f, -5.125000f, -4.875000f, -4.750000f, -4.625000f,
      -4.500000f, -4.375000f, -4.250000f, -4.125000f, -3.937500f, -3.812500f, -3.750000f, -3.625000f,
      -3.500000f, -3.437500f, -3.312500f, -3.250000f, -3.187500f, -3.062500f, -3.000000f, -2.875000f,
      -2.812500f, -2.750000f, -2.687500f, -2.625000f, -2.500000f, -2.437500f, -2.375000f, -2.312500f,
      -2.250000f, -2.125000f, -2.062500f, -2.000000f, -1.906250f, -1.843750f, -1.781250f, -1.687500f,
      -1.625000f, -1.562500f, -1.468750f, -1.406250f, -1.343750f, -1.281250f, -1.218750f, -1.125000f,
      -1.062500f, -1.000000f, -0.937500f, -0.875000f, -0.781250f, -0.718750f, -0.656250f, -0.593750f,
      -0.500000f, -0.437500f, -0.375000f, -0.312500f, -0.218750f, -0.156250f, -0.062500f,  0.000000f,
  };
  // clang-format on
  const uint32_t wu = w & 0x3FFu;
  const uint32_t x0 = ((0x39C0u * wu) & 0xFFFFu) >> 10;
  const uint32_t x1 = ((0x4E00u * wu) & 0xFFFFu) >> 10;
  const uint32_t h = x0 + x1;
  return h < 64u ? kDown64[h] : -kDown64[126u - h];
}

__device__ __forceinline__ void KvInitSealKvCptcL10Bf16Lut(__nv_bfloat16* s_lut) {
  for (int w = static_cast<int>(threadIdx.x); w < 1024; w += static_cast<int>(blockDim.x)) {
    s_lut[w] = __float2bfloat16_rn(KvSealKvCptcL10Value(static_cast<uint32_t>(w)));
  }
}

__device__ __forceinline__ void KvInitSealKvCptcL10HalfLut(__half* s_lut) {
  for (int w = static_cast<int>(threadIdx.x); w < 1024; w += static_cast<int>(blockDim.x)) {
    s_lut[w] = __float2half_rn(KvSealKvCptcL10Value(static_cast<uint32_t>(w)));
  }
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
