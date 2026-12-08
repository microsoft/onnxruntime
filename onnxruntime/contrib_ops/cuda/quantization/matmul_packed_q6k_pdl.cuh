// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Q6_K decode GEMV (M <= 8 bfloat16 rows) for narrow outputs: the <20 warps, one 16-row tile> warp-K-split launch of
// MatMulPackedBf16TcWarpKSplitKernel with every weight load issued up front and a programmatic dependent launch.
//
// The narrow launch gives every CTA one 16-row tile and all of K, split over 20 warps: warp w sums the 128-weight
// halves w, w + 20, w + 40. The original kernel loads, decodes and multiplies one half at a time, so a warp waits for
// its loads two or three times in a row. Here each warp loads all of its halves first; the weights do not depend on
// the producer kernel, so those loads are issued before griddepcontrol.wait and overlap the producer's tail when it
// triggers its dependents early. The halves are decoded and multiplied in the same order and the warp partials are
// added in the same order, so the outputs are bit-identical to the original kernel.
//
// This header only depends on the CUDA runtime and the GGUF decoders so it can be benchmarked standalone.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"

namespace onnxruntime::contrib::cuda::matmul_packed_q6k_pdl {

constexpr int kWarps = 20;  // the K split of the <20, 1> launch this reproduces
constexpr int kThreads = kWarps * 32;
constexpr int kMaxHalves = 3;  // halves per warp held in registers: K <= 3 * 20 * 128

struct Params {
  const uint8_t* b_data;
  const float* global_scale;
  int64_t row_bytes;
  int k;
  int n;
  int activation_type;  // as ApplyMatMulPackedActivation: 0 none, 1 relu^2, 2 silu, 3 softcap
  float softcap{0.0f};
};

inline bool Supports(int k, int n) {
  return k > 0 && k % 128 == 0 && (k >> 7) <= kMaxHalves * kWarps && n > 0;
}

template <typename OutT>
__device__ __forceinline__ OutT Finalize(float sum, const float* global_scale, int activation_type, float softcap) {
  const float scaled = global_scale ? (sum * *global_scale) : sum;
  if (activation_type == 0) {
    if constexpr (std::is_same_v<OutT, float>) {
      return scaled;
    } else {
      return gguf_cuda::FloatToCudaType<OutT>(scaled);
    }
  }
  const float v = __bfloat162float(__float2bfloat16_rn(scaled));
  float res = v;
  if (activation_type == 1) {
    const float pos = v < 0.0f ? 0.0f : v;
    res = pos * pos;
  } else if (activation_type == 2) {
    res = v / (1.0f + expf(-v));
  } else if (activation_type == 3 && softcap > 0.0f) {
    res = softcap * tanhf(v / softcap);
  }
  if constexpr (std::is_same_v<OutT, float>) {
    return res;
  } else {
    return gguf_cuda::FloatToCudaType<OutT>(res);
  }
}

template <bool kAlignedRows, typename OutT = __nv_bfloat16>
__global__ void __launch_bounds__(kThreads, 1)
    Q6KNarrowKernel(const __nv_bfloat16* __restrict__ a, Params p, OutT* __restrict__ y, int m_rt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using Stage = gguf_cuda::Q6KHalf128Stage<kAlignedRows>;
  __shared__ float s_red[kWarps][16][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_out_base = static_cast<int>(blockIdx.x) * 16;
  const int r_lo = n_out_base + g;
  const int r_hi = r_lo + 8;
  const bool valid_lo = r_lo < p.n;
  const bool valid_hi = r_hi < p.n;
  const uint8_t* row_lo = p.b_data + static_cast<int64_t>(valid_lo ? r_lo : 0) * p.row_bytes;
  const uint8_t* row_hi = p.b_data + static_cast<int64_t>(valid_hi ? r_hi : 0) * p.row_bytes;
  const int num_halves = p.k >> 7;

  Stage st_lo[kMaxHalves], st_hi[kMaxHalves];
#pragma unroll
  for (int i = 0; i < kMaxHalves; ++i) {
    const int half_idx = warp + i * kWarps;
    if (half_idx < num_halves) {
      if (valid_lo) gguf_cuda::LoadQ6KHalf128Stage<kAlignedRows>(row_lo, half_idx, t, st_lo[i]);
      if (valid_hi) gguf_cuda::LoadQ6KHalf128Stage<kAlignedRows>(row_hi, half_idx, t, st_hi[i]);
    }
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");

  const bool a_valid = g < m_rt;
  const bool a_aligned = (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
  const __nv_bfloat16* a_row = a + static_cast<int64_t>(a_valid ? g : 0) * p.k;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < kMaxHalves; ++i) {
    const int half_idx = warp + i * kWarps;
    if (half_idx >= num_halves) break;
#pragma unroll
    for (int q_grp = 0; q_grp < 4; ++q_grp) {
      const __nv_bfloat16* a_ptr = a_row + half_idx * 128 + q_grp * 32 + t * 8;
      const uint4 b_vec = a_valid ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr))
                                               : gguf_cuda::LoadU4Dev(a_ptr))
                                  : make_uint4(0u, 0u, 0u, 0u);
      const uint4 e_vec = valid_lo ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAlignedRows>(st_lo[i], q_grp, t)
                                   : make_uint4(0u, 0u, 0u, 0u);
      const uint4 o_vec = valid_hi ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAlignedRows>(st_hi[i], q_grp, t)
                                   : make_uint4(0u, 0u, 0u, 0u);
      gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
      gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
    }
  }

  s_red[warp][g][2 * t + 0] = acc[0];
  s_red[warp][g][2 * t + 1] = acc[1];
  s_red[warp][g + 8][2 * t + 0] = acc[2];
  s_red[warp][g + 8][2 * t + 1] = acc[3];
  __syncthreads();
  // The dependent kernel (the hyper-connection after the projection) may start its weight loads now.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  if (tid < 16 * 8) {
    const int row_m = tid / 16;
    const int rl = tid % 16;
    const int col = n_out_base + rl;
    if (row_m < m_rt && col < p.n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) sum += s_red[w][rl][row_m];
      y[static_cast<int64_t>(row_m) * p.n + col] =
          Finalize<OutT>(sum, p.global_scale, p.activation_type, p.softcap);
    }
  }
#else
  (void)a;
  (void)p;
  (void)y;
  (void)m_rt;
#endif
}

// Wide Q6_K decode GEMV (e.g., qkv_gate / qkv / lm_head): requires constant B weights
// (params.b_is_constant, proven independent of any preceding producer) so each warp can safely preload its first
// 128-weight half before griddepcontrol.wait to overlap weight streaming with the producer's tail, then stream the
// remaining halves.
template <bool kAlignedRows, int kWarpCount, int MT, typename OutT = __nv_bfloat16>
__global__ void __launch_bounds__(kWarpCount * 32, 2)
    Q6KWidePdlKernel(const __nv_bfloat16* __restrict__ a, Params p, OutT* __restrict__ y, int m_rt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using Stage = gguf_cuda::Q6KHalf128Stage<kAlignedRows>;
  __shared__ float s_red[kWarpCount][MT][16][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_out_base = static_cast<int>(blockIdx.x) * (MT * 16);
  const int num_halves = p.k >> 7;

  bool valid_lo[MT], valid_hi[MT];
  const uint8_t* row_lo[MT];
  const uint8_t* row_hi[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int r_lo = n_out_base + m * 16 + g;
    const int r_hi = r_lo + 8;
    valid_lo[m] = r_lo < p.n;
    valid_hi[m] = r_hi < p.n;
    row_lo[m] = p.b_data + static_cast<int64_t>(valid_lo[m] ? r_lo : 0) * p.row_bytes;
    row_hi[m] = p.b_data + static_cast<int64_t>(valid_hi[m] ? r_hi : 0) * p.row_bytes;
  }

  Stage st_lo[MT], st_hi[MT];
  if (warp < num_halves) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (valid_lo[m]) gguf_cuda::LoadQ6KHalf128Stage<kAlignedRows>(row_lo[m], warp, t, st_lo[m]);
      if (valid_hi[m]) gguf_cuda::LoadQ6KHalf128Stage<kAlignedRows>(row_hi[m], warp, t, st_hi[m]);
    }
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");

  const bool a_valid = g < m_rt;
  const bool a_aligned = (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
  const __nv_bfloat16* a_row = a + static_cast<int64_t>(a_valid ? g : 0) * p.k;
  float acc[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
  }

  if (warp < num_halves) {
    for (int half_idx = warp; half_idx < num_halves; half_idx += kWarpCount) {
      if (half_idx != warp) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (valid_lo[m]) gguf_cuda::LoadQ6KHalf128Stage<kAlignedRows>(row_lo[m], half_idx, t, st_lo[m]);
          if (valid_hi[m]) gguf_cuda::LoadQ6KHalf128Stage<kAlignedRows>(row_hi[m], half_idx, t, st_hi[m]);
        }
      }
#pragma unroll
      for (int q_grp = 0; q_grp < 4; ++q_grp) {
        const __nv_bfloat16* a_ptr = a_row + half_idx * 128 + q_grp * 32 + t * 8;
        const uint4 b_vec = a_valid ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr))
                                                 : gguf_cuda::LoadU4Dev(a_ptr))
                                    : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          const uint4 e_vec = valid_lo[m] ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAlignedRows>(st_lo[m], q_grp, t)
                                          : make_uint4(0u, 0u, 0u, 0u);
          const uint4 o_vec = valid_hi[m] ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAlignedRows>(st_hi[m], q_grp, t)
                                          : make_uint4(0u, 0u, 0u, 0u);
          gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
          gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MT; ++m) {
    s_red[warp][m][g][2 * t + 0] = acc[m][0];
    s_red[warp][m][g][2 * t + 1] = acc[m][1];
    s_red[warp][m][g + 8][2 * t + 0] = acc[m][2];
    s_red[warp][m][g + 8][2 * t + 1] = acc[m][3];
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  for (int idx = tid; idx < MT * 16 * 8; idx += kWarpCount * 32) {
    const int row_m = idx / (MT * 16);
    const int rem = idx - row_m * (MT * 16);
    const int m = rem >> 4;
    const int rl = rem & 15;
    const int col = n_out_base + rem;
    if (row_m < m_rt && col < p.n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarpCount; ++w) sum += s_red[w][m][rl][row_m];
      y[static_cast<int64_t>(row_m) * p.n + col] =
          Finalize<OutT>(sum, p.global_scale, p.activation_type, p.softcap);
    }
  }
#else
  (void)a;
  (void)p;
  (void)y;
  (void)m_rt;
#endif
}

// Launches the kernel with programmatic dependent launch, or without it when the driver rejects the attribute.
template <typename OutT = __nv_bfloat16>
inline cudaError_t Launch(cudaStream_t stream, const __nv_bfloat16* a, const Params& p, OutT* y, int rows,
                          bool aligned_rows) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned int>((p.n + 15) / 16));
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  for (int pdl = 1; pdl >= 0; --pdl) {
    config.numAttrs = pdl;
    const cudaError_t err = aligned_rows ? cudaLaunchKernelEx(&config, Q6KNarrowKernel<true, OutT>, a, p, y, rows)
                                         : cudaLaunchKernelEx(&config, Q6KNarrowKernel<false, OutT>, a, p, y, rows);
    if (err == cudaSuccess || pdl == 0) return err;
    static_cast<void>(cudaGetLastError());
  }
  return cudaErrorUnknown;
}

template <int kWarpCount, int MT, typename OutT = __nv_bfloat16>
inline cudaError_t LaunchWide(cudaStream_t stream, const __nv_bfloat16* a, const Params& p, OutT* y, int rows,
                              bool aligned_rows) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned int>((p.n + MT * 16 - 1) / (MT * 16)));
  config.blockDim = dim3(kWarpCount * 32);
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  for (int pdl = 1; pdl >= 0; --pdl) {
    config.numAttrs = pdl;
    const cudaError_t err =
        aligned_rows ? cudaLaunchKernelEx(&config, Q6KWidePdlKernel<true, kWarpCount, MT, OutT>, a, p, y, rows)
                     : cudaLaunchKernelEx(&config, Q6KWidePdlKernel<false, kWarpCount, MT, OutT>, a, p, y, rows);
    if (err == cudaSuccess || pdl == 0) return err;
    static_cast<void>(cudaGetLastError());
  }
  return cudaErrorUnknown;
}

}  // namespace onnxruntime::contrib::cuda::matmul_packed_q6k_pdl
