// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef DISABLE_CONTRIB_OPS

#include "contrib_ops/cuda/bert/inkling_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gsl/util>

#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"
#include "core/common/safeint.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"
#include "core/providers/cuda/shared_inc/cuda_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

__device__ __forceinline__ float RoundBf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float WarpReduceSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ void StoreU4Dev(__nv_bfloat16* ptr, const uint4& v) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0) {
    *reinterpret_cast<uint4*>(ptr) = v;
  } else {
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      *reinterpret_cast<__nv_bfloat162*>(ptr + 2 * w) = *reinterpret_cast<const __nv_bfloat162*>(&words[w]);
    }
  }
}

// ============================================================================
// 1. InklingAttnRes
// ============================================================================

struct InklingAttnResPtrs {
  const __nv_bfloat16* s[5];
  __nv_bfloat16* o[4];
};

__global__ __launch_bounds__(288) void InklingAttnRes2304Kernel(
    const float* __restrict__ query,
    const float* __restrict__ norm_weight,
    bool norm_broadcast,
    bool static_weights,
    InklingAttnResPtrs ptrs,
    int num_srcs,
    float eps) {
  constexpr int D = 2304;
  constexpr int kWarps = 9;  // 288 * 8 == 2304 (1 uint4 = 8 BF16 elements per thread!)
  const int tok = static_cast<int>(blockIdx.x);
  const int q_idx = static_cast<int>(blockIdx.y);
  if (ptrs.o[q_idx] == nullptr) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col8 = tid << 3;

  __shared__ float s_warp_sq[5][kWarps];
  __shared__ float s_warp_dot[5][kWarps];
  __shared__ float s_weights[5];
  __shared__ float s_out_inv_rms;

  uint4 x_u4[5];
  if (static_weights) {
    if (tid < num_srcs) {
      s_weights[tid] = __ldg(query + static_cast<int64_t>(q_idx) * num_srcs + tid);
    }
#pragma unroll
    for (int n = 0; n < 5; ++n) {
      if (n < num_srcs) {
        const __nv_bfloat16* src_row = ptrs.s[n] + static_cast<int64_t>(tok) * D + col8;
        x_u4[n] = gguf_cuda::LoadU4Dev(src_row);
      } else {
        x_u4[n] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();
  } else {
    const float* q_ptr = query + static_cast<int64_t>(q_idx) * D + col8;
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr));
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr + 4));
    const float q_reg[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

#pragma unroll
    for (int n = 0; n < 5; ++n) {
      if (n < num_srcs) {
        const __nv_bfloat16* src_row = ptrs.s[n] + static_cast<int64_t>(tok) * D + col8;
        const uint4 u4 = gguf_cuda::LoadU4Dev(src_row);
        x_u4[n] = u4;
        const uint32_t words[4] = {u4.x, u4.y, u4.z, u4.w};
        float sq = 0.0f;
        float dot = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[w]);
          const float x0 = __bfloat162float(b2.x);
          const float x1 = __bfloat162float(b2.y);
          sq += x0 * x0 + x1 * x1;
          dot += x0 * q_reg[2 * w] + x1 * q_reg[2 * w + 1];
        }
        sq = WarpReduceSum(sq);
        dot = WarpReduceSum(dot);
        if (lane == 0) {
          s_warp_sq[n][warp] = sq;
          s_warp_dot[n][warp] = dot;
        }
      } else {
        x_u4[n] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    if (tid == 0) {
      float logits[5] = {};
      float inv_rms_arr[5] = {};
      float max_l = -INFINITY;
#pragma unroll
      for (int n = 0; n < 5; ++n) {
        if (n < num_srcs) {
          float tot_sq = 0.0f;
          float tot_dot = 0.0f;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) {
            tot_sq += s_warp_sq[n][w];
            tot_dot += s_warp_dot[n][w];
          }
          const float rstd = rsqrtf(tot_sq * (1.0f / static_cast<float>(D)) + eps);
          inv_rms_arr[n] = rstd;
          logits[n] = (tot_dot * rstd) * rsqrtf(static_cast<float>(D));
          max_l = fmaxf(max_l, logits[n]);
        }
      }
      float sum_p = 0.0f;
      float probs[5] = {};
#pragma unroll
      for (int n = 0; n < 5; ++n) {
        if (n < num_srcs) {
          probs[n] = expf(logits[n] - max_l);
          sum_p += probs[n];
        }
      }
      const float inv_sum = 1.0f / sum_p;
#pragma unroll
      for (int n = 0; n < 5; ++n) {
        if (n < num_srcs) {
          s_weights[n] = (probs[n] * inv_sum) * inv_rms_arr[n];
        }
      }
    }
    __syncthreads();
  }

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int n = 0; n < 5; ++n) {
    if (n < num_srcs) {
      const float wn = s_weights[n];
      const uint32_t words[4] = {x_u4[n].x, x_u4[n].y, x_u4[n].z, x_u4[n].w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[w]);
        acc[2 * w] += wn * __bfloat162float(b2.x);
        acc[2 * w + 1] += wn * __bfloat162float(b2.y);
      }
    }
  }

  __nv_bfloat16* out_ptr = ptrs.o[q_idx] + static_cast<int64_t>(tok) * D + col8;
  if (norm_weight != nullptr) {
    float out_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = RoundBf16(acc[i]);
      out_sq += acc[i] * acc[i];
    }
    out_sq = WarpReduceSum(out_sq);
    if (lane == 0) s_warp_sq[0][warp] = out_sq;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += s_warp_sq[0][w];
      s_out_inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);
    }
    __syncthreads();
    const float out_rstd = s_out_inv_rms;
    const float* nw_ptr = norm_weight + static_cast<int64_t>(norm_broadcast ? 0 : q_idx) * D + col8;
    const float4 nw0 = __ldg(reinterpret_cast<const float4*>(nw_ptr));
    const float4 nw1 = __ldg(reinterpret_cast<const float4*>(nw_ptr + 4));
    acc[0] *= out_rstd * nw0.x;
    acc[1] *= out_rstd * nw0.y;
    acc[2] *= out_rstd * nw0.z;
    acc[3] *= out_rstd * nw0.w;
    acc[4] *= out_rstd * nw1.x;
    acc[5] *= out_rstd * nw1.y;
    acc[6] *= out_rstd * nw1.z;
    acc[7] *= out_rstd * nw1.w;
  }

  const uint4 out_u4 = gguf_cuda::PackFloat8ToBf16x2(acc);
  if ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0) {
    *reinterpret_cast<uint4*>(out_ptr) = out_u4;
  } else {
    const uint32_t ow[4] = {out_u4.x, out_u4.y, out_u4.z, out_u4.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      *reinterpret_cast<__nv_bfloat162*>(out_ptr + 2 * w) = *reinterpret_cast<const __nv_bfloat162*>(&ow[w]);
    }
  }
}

__global__ __launch_bounds__(256) void InklingAttnResGenericKernel(
    const float* __restrict__ query,
    const float* __restrict__ norm_weight,
    bool norm_broadcast,
    bool static_weights,
    InklingAttnResPtrs ptrs,
    int num_srcs,
    int hidden_size,
    float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int q_idx = static_cast<int>(blockIdx.y);
  if (ptrs.o[q_idx] == nullptr) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float s_warp_sq[8];
  __shared__ float s_warp_dot[8];
  __shared__ float s_weights[5];
  __shared__ float s_out_inv_rms;

  if (static_weights) {
    if (tid < num_srcs) {
      s_weights[tid] = __ldg(query + static_cast<int64_t>(q_idx) * num_srcs + tid);
    }
    __syncthreads();
  } else {
    const float* q_row = query + static_cast<int64_t>(q_idx) * hidden_size;
    float logits[5];
    float inv_rms_arr[5];

    for (int n = 0; n < num_srcs; ++n) {
      const __nv_bfloat16* src_row = ptrs.s[n] + static_cast<int64_t>(tok) * hidden_size;
      float sq = 0.0f;
      float dot = 0.0f;
      for (int c = tid; c < hidden_size; c += 256) {
        const float xv = __bfloat162float(__ldg(src_row + c));
        sq += xv * xv;
        dot += xv * __ldg(q_row + c);
      }
      sq = WarpReduceSum(sq);
      dot = WarpReduceSum(dot);
      if (lane == 0) {
        s_warp_sq[warp] = sq;
        s_warp_dot[warp] = dot;
      }
      __syncthreads();
      if (tid == 0) {
        float tot_sq = 0.0f, tot_dot = 0.0f;
        for (int w = 0; w < 8; ++w) {
          tot_sq += s_warp_sq[w];
          tot_dot += s_warp_dot[w];
        }
        const float rstd = rsqrtf(tot_sq / static_cast<float>(hidden_size) + eps);
        inv_rms_arr[n] = rstd;
        logits[n] = (tot_dot * rstd) * rsqrtf(static_cast<float>(hidden_size));
      }
      __syncthreads();
    }

    if (tid == 0) {
      float max_l = logits[0];
      for (int n = 1; n < num_srcs; ++n) max_l = fmaxf(max_l, logits[n]);
      float sum_p = 0.0f;
      float probs[5];
      for (int n = 0; n < num_srcs; ++n) {
        probs[n] = expf(logits[n] - max_l);
        sum_p += probs[n];
      }
      const float inv_sum = 1.0f / sum_p;
      for (int n = 0; n < num_srcs; ++n) {
        s_weights[n] = (probs[n] * inv_sum) * inv_rms_arr[n];
      }
    }
    __syncthreads();
  }

  __nv_bfloat16* out_row = ptrs.o[q_idx] + static_cast<int64_t>(tok) * hidden_size;
  float out_sq = 0.0f;
  for (int c = tid; c < hidden_size; c += 256) {
    float acc = 0.0f;
    for (int n = 0; n < num_srcs; ++n) {
      acc += s_weights[n] * __bfloat162float(__ldg(ptrs.s[n] + static_cast<int64_t>(tok) * hidden_size + c));
    }
    const __nv_bfloat16 bf = __float2bfloat16_rn(acc);
    out_row[c] = bf;
    if (norm_weight != nullptr) {
      const float v = __bfloat162float(bf);
      out_sq += v * v;
    }
  }
  if (norm_weight != nullptr) {
    out_sq = WarpReduceSum(out_sq);
    if (lane == 0) s_warp_sq[warp] = out_sq;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_warp_sq[w];
      s_out_inv_rms = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float out_rstd = s_out_inv_rms;
    const float* nw_row = norm_weight + static_cast<int64_t>(norm_broadcast ? 0 : q_idx) * hidden_size;
    for (int c = tid; c < hidden_size; c += 256) {
      const float v = __bfloat162float(out_row[c]);
      out_row[c] = __float2bfloat16_rn(v * out_rstd * __ldg(nw_row + c));
    }
  }
}

// ============================================================================
// 2. InklingLoopControl
// ============================================================================

__global__ __launch_bounds__(288) void InklingDualRmsNorm2304Kernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ msg,
    __nv_bfloat16* __restrict__ gate_in,
    float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  constexpr int D = 2304;
  constexpr int kWarps = 9;
  const int tok = static_cast<int>(blockIdx.x);
  const int side = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col8 = tid << 3;
  __shared__ float s_sq[kWarps];
  __shared__ float s_rstd;

  const __nv_bfloat16* src = (side == 0 ? cur : msg) + static_cast<int64_t>(tok) * D + col8;
  const uint4 u4 = gguf_cuda::LoadU4Dev(src);
  const uint32_t words[4] = {u4.x, u4.y, u4.z, u4.w};
  float vals[8];
  float sq = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[w]);
    vals[2 * w] = __bfloat162float(b2.x);
    vals[2 * w + 1] = __bfloat162float(b2.y);
    sq += vals[2 * w] * vals[2 * w] + vals[2 * w + 1] * vals[2 * w + 1];
  }
  sq = WarpReduceSum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += s_sq[w];
    s_rstd = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;
#pragma unroll
  for (int i = 0; i < 8; ++i) vals[i] *= rstd;
  __nv_bfloat16* dst = gate_in + static_cast<int64_t>(tok) * (2 * D) + side * D + col8;
  *reinterpret_cast<uint4*>(dst) = gguf_cuda::PackFloat8ToBf16x2(vals);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

__global__ __launch_bounds__(256) void InklingDualRmsNormKernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ msg,
    __nv_bfloat16* __restrict__ gate_in,
    int hidden_size,
    float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int side = static_cast<int>(blockIdx.y);  // 0 = cur, 1 = msg
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_sq[8];
  __shared__ float s_rstd;

  const __nv_bfloat16* src = (side == 0 ? cur : msg) + static_cast<int64_t>(tok) * hidden_size;
  float sq = 0.0f;
  for (int c = tid; c < hidden_size; c += 256) {
    const float v = __bfloat162float(__ldg(src + c));
    sq += v * v;
  }
  sq = WarpReduceSum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_sq[w];
    s_rstd = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;
  __nv_bfloat16* dst = gate_in + static_cast<int64_t>(tok) * (2 * hidden_size) + side * hidden_size;
  for (int c = tid; c < hidden_size; c += 256) {
    dst[c] = __float2bfloat16_rn(__bfloat162float(__ldg(src + c)) * rstd);
  }
}

// Fused Tensor-Core UpMix ([T, 64] @ w_gf [64, 4608]) + tanh gating + RMSNorm for prefill (D=2304, rank=64).
// Eliminates global materialization and readback of the [T, 4608] FP32 scratch_gf tensor (~7.25 GB DRAM per 2K chunk).
__global__ __launch_bounds__(288, 2) void InklingLoopUpMixGateNormPrefillTcKernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ msg,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ w_gf,
    const float* __restrict__ out_norm_w,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int D = 2304;
  constexpr int kWarps = 9;
  const int tok_base = static_cast<int>(blockIdx.x) * 8;
  const int rem_toks = min(8, num_tokens - tok_base);
  if (rem_toks <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col8 = tid << 3;

  __shared__ __align__(16) __nv_bfloat16 s_out[8][D];
  __shared__ __align__(16) __nv_bfloat16 s_gate[8][72];
  __shared__ __align__(16) __nv_bfloat16 s_w[kWarps][16][24];
  __shared__ float s_sq[8][kWarps];
  __shared__ float s_rstd[8];

  if (tid < 64) {
    const int m = tid >> 3;
    const int k8 = (tid & 7) << 3;
    uint4 gv = make_uint4(0u, 0u, 0u, 0u);
    if (m < rem_toks) {
      const __nv_bfloat16* gp = gate + static_cast<int64_t>(tok_base + m) * 64 + k8;
      gv = ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0) ? __ldg(reinterpret_cast<const uint4*>(gp))
                                                          : gguf_cuda::LoadU4Dev(gp);
    }
    *reinterpret_cast<uint4*>(&s_gate[m][k8]) = gv;
  }
  __syncthreads();

  uint32_t b_frag[4][2];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    b_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&s_gate[g][ks * 16 + 2 * t]);
    b_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&s_gate[g][ks * 16 + 8 + 2 * t]);
  }

  const int dk = lane >> 1;
  const int h8 = (lane & 1) << 3;
  auto accum_proj = [&](const __nv_bfloat16* w_col_base, float (&acc)[4]) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const __nv_bfloat16* wp = w_col_base + static_cast<int64_t>(ks * 16 + dk) * (2 * D) + h8;
      *reinterpret_cast<uint4*>(&s_w[warp][dk][h8]) =
          ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0) ? __ldg(reinterpret_cast<const uint4*>(wp))
                                                         : gguf_cuda::LoadU4Dev(wp);
      __syncwarp();
      const __nv_bfloat162 p0 = __halves2bfloat162(s_w[warp][2 * t][g], s_w[warp][2 * t + 1][g]);
      const __nv_bfloat162 p1 = __halves2bfloat162(s_w[warp][2 * t][g + 8], s_w[warp][2 * t + 1][g + 8]);
      const __nv_bfloat162 p2 = __halves2bfloat162(s_w[warp][2 * t + 8][g], s_w[warp][2 * t + 9][g]);
      const __nv_bfloat162 p3 = __halves2bfloat162(s_w[warp][2 * t + 8][g + 8], s_w[warp][2 * t + 9][g + 8]);
      gguf_cuda::MmaBf16(acc,
                         *reinterpret_cast<const uint32_t*>(&p0),
                         *reinterpret_cast<const uint32_t*>(&p1),
                         *reinterpret_cast<const uint32_t*>(&p2),
                         *reinterpret_cast<const uint32_t*>(&p3),
                         b_frag[ks][0], b_frag[ks][1]);
      __syncwarp();
    }
  };

  for (int pass = 0; pass < 16; ++pass) {
    const int ch0 = (pass * kWarps + warp) * 16;
    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    accum_proj(w_gf + ch0, acc_g);
    accum_proj(w_gf + D + ch0, acc_f);

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int m = 2 * t + sub;
      if (m < rem_toks) {
        const int64_t row_off = static_cast<int64_t>(tok_base + m) * D + ch0;
        const float cv0 = __bfloat162float(__ldg(cur + row_off + g));
        const float mv0 = __bfloat162float(__ldg(msg + row_off + g));
        const float cv1 = __bfloat162float(__ldg(cur + row_off + g + 8));
        const float mv1 = __bfloat162float(__ldg(msg + row_off + g + 8));
        s_out[m][ch0 + g] = __float2bfloat16_rn((1.0f - tanhf(acc_f[sub])) * cv0 + tanhf(acc_g[sub]) * mv0);
        s_out[m][ch0 + g + 8] = __float2bfloat16_rn((1.0f - tanhf(acc_f[2 + sub])) * cv1 + tanhf(acc_g[2 + sub]) * mv1);
      }
    }
  }
  __syncthreads();

  float nw[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    nw[j] = __ldg(out_norm_w + col8 + j);
  }

  for (int m = 0; m < rem_toks; ++m) {
    const uint4 u4 = *reinterpret_cast<const uint4*>(&s_out[m][col8]);
    const uint32_t w4[4] = {u4.x, u4.y, u4.z, u4.w};
    float sq = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[w]));
      sq += f2.x * f2.x + f2.y * f2.y;
    }
    sq = WarpReduceSum(sq);
    if (lane == 0) s_sq[m][warp] = sq;
  }
  __syncthreads();

  if (tid < rem_toks) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += s_sq[tid][w];
    s_rstd[tid] = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);
  }
  __syncthreads();

  for (int m = 0; m < rem_toks; ++m) {
    const float rstd = s_rstd[m];
    const uint4 u4 = *reinterpret_cast<const uint4*>(&s_out[m][col8]);
    const uint32_t w4[4] = {u4.x, u4.y, u4.z, u4.w};
    float vals[8];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[w]));
      vals[2 * w] = f2.x * rstd * nw[2 * w];
      vals[2 * w + 1] = f2.y * rstd * nw[2 * w + 1];
    }
    StoreU4Dev(out + static_cast<int64_t>(tok_base + m) * D + col8, gguf_cuda::PackFloat8ToBf16x2(vals));
  }
#else
  (void)cur;
  (void)msg;
  (void)gate;
  (void)w_gf;
  (void)out_norm_w;
  (void)out;
  (void)num_tokens;
  (void)eps;
#endif
}

__global__ __launch_bounds__(288) void InklingLoopGateNorm2304Kernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ msg,
    const float* __restrict__ gf,
    const float* __restrict__ out_norm_w,
    __nv_bfloat16* __restrict__ out,
    float eps) {
  constexpr int D = 2304;
  constexpr int kWarps = 9;
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col8 = tid << 3;
  __shared__ float s_sq[kWarps];
  __shared__ float s_rstd;

  const uint4 cu4 = gguf_cuda::LoadU4Dev(cur + static_cast<int64_t>(tok) * D + col8);
  const uint4 mu4 = gguf_cuda::LoadU4Dev(msg + static_cast<int64_t>(tok) * D + col8);
  const float* g_ptr = gf + static_cast<int64_t>(tok) * (2 * D) + col8;
  const float* f_ptr = g_ptr + D;
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr));
  const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 4));
  const float4 f0 = __ldg(reinterpret_cast<const float4*>(f_ptr));
  const float4 f1 = __ldg(reinterpret_cast<const float4*>(f_ptr + 4));
  const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  const float fv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
  const uint32_t cw[4] = {cu4.x, cu4.y, cu4.z, cu4.w};
  const uint32_t mw[4] = {mu4.x, mu4.y, mu4.z, mu4.w};

  float mixed[8];
  float sq = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const __nv_bfloat162 cb2 = *reinterpret_cast<const __nv_bfloat162*>(&cw[w]);
    const __nv_bfloat162 mb2 = *reinterpret_cast<const __nv_bfloat162*>(&mw[w]);
    const float m0 = RoundBf16((1.0f - tanhf(fv[2 * w])) * __bfloat162float(cb2.x) +
                               tanhf(gv[2 * w]) * __bfloat162float(mb2.x));
    const float m1 = RoundBf16((1.0f - tanhf(fv[2 * w + 1])) * __bfloat162float(cb2.y) +
                               tanhf(gv[2 * w + 1]) * __bfloat162float(mb2.y));
    mixed[2 * w] = m0;
    mixed[2 * w + 1] = m1;
    sq += m0 * m0 + m1 * m1;
  }

  sq = WarpReduceSum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += s_sq[w];
    s_rstd = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);
  }
  __syncthreads();

  const float rstd = s_rstd;
  const float4 nw0 = __ldg(reinterpret_cast<const float4*>(out_norm_w + col8));
  const float4 nw1 = __ldg(reinterpret_cast<const float4*>(out_norm_w + col8 + 4));
  mixed[0] *= rstd * nw0.x;
  mixed[1] *= rstd * nw0.y;
  mixed[2] *= rstd * nw0.z;
  mixed[3] *= rstd * nw0.w;
  mixed[4] *= rstd * nw1.x;
  mixed[5] *= rstd * nw1.y;
  mixed[6] *= rstd * nw1.z;
  mixed[7] *= rstd * nw1.w;

  __nv_bfloat16* o_ptr = out + static_cast<int64_t>(tok) * D + col8;
  const uint4 out_u4 = gguf_cuda::PackFloat8ToBf16x2(mixed);
  if ((reinterpret_cast<uintptr_t>(o_ptr) & 15u) == 0) {
    *reinterpret_cast<uint4*>(o_ptr) = out_u4;
  } else {
    const uint32_t ow[4] = {out_u4.x, out_u4.y, out_u4.z, out_u4.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      *reinterpret_cast<__nv_bfloat162*>(o_ptr + 2 * w) = *reinterpret_cast<const __nv_bfloat162*>(&ow[w]);
    }
  }
}

__global__ __launch_bounds__(256) void InklingLoopGateNormKernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ msg,
    const float* __restrict__ gf,
    const float* __restrict__ out_norm_w,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_sq[8];
  __shared__ float s_rstd;

  const __nv_bfloat16* c_row = cur + static_cast<int64_t>(tok) * hidden_size;
  const __nv_bfloat16* m_row = msg + static_cast<int64_t>(tok) * hidden_size;
  const float* g_row = gf + static_cast<int64_t>(tok) * (2 * hidden_size);
  const float* f_row = g_row + hidden_size;
  __nv_bfloat16* o_row = out + static_cast<int64_t>(tok) * hidden_size;

  float sq = 0.0f;
  for (int c = tid; c < hidden_size; c += 256) {
    const float cv = __bfloat162float(__ldg(c_row + c));
    const float mv = __bfloat162float(__ldg(m_row + c));
    const float gain = tanhf(__ldg(g_row + c));
    const float forget = tanhf(__ldg(f_row + c));
    const float mixed = RoundBf16((1.0f - forget) * cv + gain * mv);
    o_row[c] = __float2bfloat16_rn(mixed);
    sq += mixed * mixed;
  }
  sq = WarpReduceSum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_sq[w];
    s_rstd = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;
  for (int c = tid; c < hidden_size; c += 256) {
    o_row[c] = __float2bfloat16_rn(__bfloat162float(o_row[c]) * rstd * __ldg(out_norm_w + c));
  }
}

// High-occupancy K-split decode fast path for InklingLoopControl (num_tokens <= 8, hidden_size == 2304, rank == 64).
// Fuses DualRmsNorm inline and reads w_down [4608, 64] ONCE across all num_tokens <= 8.
// Grid: (8, 18) = 144 CTAs (8 col-blocks of 8 cols x 18 K-splits of 256 K-elements = 4608), Block: 256 (8 warps).
// Writes deterministic FP32 partials [num_tokens, 18, 64] into partial_out (inside scratch_gf).
template <int kMaxToks>
__global__ __launch_bounds__(256) void InklingLoopDownKsplitDecodeKernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ msg,
    const __nv_bfloat16* __restrict__ w_down,
    float* __restrict__ partial_out,
    int num_tokens,
    float eps) {
  constexpr int D = 2304;
  constexpr int kSplits = 18;
  const int c8 = static_cast<int>(blockIdx.x) << 3;  // 0..56
  const int split = static_cast<int>(blockIdx.y);    // 0..17
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const bool is_msg = (split >= 9);
  const __nv_bfloat16* src_base = is_msg ? msg : cur;
  const int k_local = (split - (is_msg ? 9 : 0)) * 256 + tid;  // 0..2303
  const int k_global = split * 256 + tid;                      // 0..4607

  __shared__ float s_sq[8];
  __shared__ float s_rstd[kMaxToks];
  __shared__ float s_sum[8][8];

  // 1. Inline RMSNorm denominator for this CTA's half (cur or msg) from L2.
  const bool src_aligned = (reinterpret_cast<uintptr_t>(src_base) & 15u) == 0;
#pragma unroll
  for (int t = 0; t < kMaxToks; ++t) {
    if (t >= num_tokens) break;
    const __nv_bfloat16* row = src_base + static_cast<int64_t>(t) * D;
    float sq = 0.0f;
    for (int i = tid; i < D / 8; i += 256) {
      const __nv_bfloat16* p = row + (i << 3);
      const uint4 u4 = src_aligned ? __ldg(reinterpret_cast<const uint4*>(p)) : gguf_cuda::LoadU4Dev(p);
      const uint32_t words[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[w]);
        const float v0 = __bfloat162float(b2.x);
        const float v1 = __bfloat162float(b2.y);
        sq += v0 * v0 + v1 * v1;
      }
    }
    sq = WarpReduceSum(sq);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += s_sq[w];
      s_rstd[t] = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);
    }
    __syncthreads();
  }

  // 2. Load this thread's 8 weights from w_down[k_global, c8..c8+7] ONCE and reuse across all tokens.
  const uint4 w_u4 = gguf_cuda::LoadU4Dev(w_down + static_cast<int64_t>(k_global) * 64 + c8);
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.y);
  const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.z);
  const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.w);
  const float wv[8] = {
      __bfloat162float(b0.x),
      __bfloat162float(b0.y),
      __bfloat162float(b1.x),
      __bfloat162float(b1.y),
      __bfloat162float(b2.x),
      __bfloat162float(b2.y),
      __bfloat162float(b3.x),
      __bfloat162float(b3.y),
  };

#pragma unroll
  for (int t = 0; t < kMaxToks; ++t) {
    if (t >= num_tokens) break;
    const float xv = RoundBf16(__bfloat162float(__ldg(src_base + static_cast<int64_t>(t) * D + k_local)) * s_rstd[t]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = WarpReduceSum(xv * wv[j]);
      if (lane == 0) s_sum[warp][j] = v;
    }
    __syncthreads();
    if (tid < 8) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += s_sum[w][tid];
      partial_out[(t * kSplits + split) * 64 + c8 + tid] = tot;
    }
    if constexpr (kMaxToks > 1) {
      if (t + 1 < num_tokens) __syncthreads();
    }
  }
}

// High-occupancy fused K-split gate reduction + gate @ w_gain_forget [64, 4608] + tanh mix + last-CTA RmsNormInplace!
// Grid: (72, 1) = 72 CTAs (32 output channels per CTA, 72 * 32 == 2304), Block: 256 (8 warps split r=0..63).
// Reads w_gf [64, 4608] ONCE across all num_tokens <= 8, and finishes RmsNormInplace in the last CTA (0 extra launch).
template <int kMaxToks>
__global__ __launch_bounds__(256) void InklingLoopUpMixFusedNormDecodeKernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ msg,
    const float* __restrict__ partial_in,
    const __nv_bfloat16* __restrict__ w_gf,
    const float* __restrict__ out_norm_w,
    float* __restrict__ cta_sq_buf,
    int32_t* __restrict__ d_done_counter,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    float eps) {
  constexpr int D = 2304;
  constexpr int kSplits = 18;
  constexpr int kGridX = 72;
  const int c32 = static_cast<int>(blockIdx.x) * 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;  // 0..31
  const int ch = c32 + lane;

  __shared__ float s_gate[kMaxToks][64];
  __shared__ float s_red[2][8][32];
  __shared__ float s_sq[8];
  __shared__ float s_rstd;
  __shared__ int s_is_last;

  // 1. Deterministically reduce 18 K-splits into BF16-rounded gate[t][0..63].
  const int total_gate = num_tokens * 64;
  for (int idx = tid; idx < total_gate; idx += 256) {
    const int t = idx >> 6;
    const int r = idx & 63;
    float tot = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      tot += __ldg(partial_in + (t * kSplits + s) * 64 + r);
    }
    s_gate[t][r] = RoundBf16(tot);
  }
  __syncthreads();

  // 2. Each warp processes 8 rows of r=0..63, reading w_gf ONCE and reusing across all num_tokens.
  float acc_g[kMaxToks] = {};
  float acc_f[kMaxToks] = {};
  const int r_base = warp * 8;
#pragma unroll
  for (int dr = 0; dr < 8; ++dr) {
    const int r = r_base + dr;
    const __nv_bfloat16* w_row = w_gf + static_cast<int64_t>(r) * (2 * D) + ch;
    const float wg = __bfloat162float(__ldg(w_row));
    const float wf = __bfloat162float(__ldg(w_row + D));
#pragma unroll
    for (int t = 0; t < kMaxToks; ++t) {
      if (t < num_tokens) {
        const float gv = s_gate[t][r];
        acc_g[t] += gv * wg;
        acc_f[t] += gv * wf;
      }
    }
  }

  // 3. Reduce across 8 warps, apply tanh mix, store unnormalized out, and record per-CTA sum-of-squares.
#pragma unroll
  for (int t = 0; t < kMaxToks; ++t) {
    if (t >= num_tokens) break;
    s_red[0][warp][lane] = acc_g[t];
    s_red[1][warp][lane] = acc_f[t];
    __syncthreads();
    if (warp == 0) {
      float g_tot = 0.0f;
      float f_tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        g_tot += s_red[0][w][lane];
        f_tot += s_red[1][w][lane];
      }
      const float cv = __bfloat162float(__ldg(cur + static_cast<int64_t>(t) * D + ch));
      const float mv = __bfloat162float(__ldg(msg + static_cast<int64_t>(t) * D + ch));
      const float mixed = RoundBf16((1.0f - tanhf(f_tot)) * cv + tanhf(g_tot) * mv);
      out[static_cast<int64_t>(t) * D + ch] = __float2bfloat16_rn(mixed);
      const float blk_sq = WarpReduceSum(mixed * mixed);
      if (lane == 0) {
        cta_sq_buf[t * kGridX + static_cast<int>(blockIdx.x)] = blk_sq;
      }
    }
    if constexpr (kMaxToks > 1) {
      if (t + 1 < num_tokens) __syncthreads();
    }
  }

  // 4. Last-CTA fused RmsNormInplace (L2-coherent via __threadfence + __ldcg, self-resetting counter).
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    const int old = atomicAdd(d_done_counter, 1);
    s_is_last = (old == kGridX - 1) ? 1 : 0;
    if (s_is_last) {
      *d_done_counter = 0;
    }
  }
  __syncthreads();
  if (!s_is_last) return;

  const bool out_aligned = (reinterpret_cast<uintptr_t>(out) & 15u) == 0;
  const bool nw_aligned = (reinterpret_cast<uintptr_t>(out_norm_w) & 15u) == 0;
#pragma unroll
  for (int t = 0; t < kMaxToks; ++t) {
    if (t >= num_tokens) break;
    float sq = (tid < kGridX) ? __ldcg(cta_sq_buf + t * kGridX + tid) : 0.0f;
    sq = WarpReduceSum(sq);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) {
      const float tot = s_sq[0] + s_sq[1] + s_sq[2];  // Only warps 0..2 hold tid < 72.
      s_rstd = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);
    }
    __syncthreads();
    const float rstd = s_rstd;
    __nv_bfloat16* row = out + static_cast<int64_t>(t) * D;
    for (int i = tid; i < D / 8; i += 256) {
      const int col8 = i << 3;
      uint4 u4;
      if (out_aligned) {
        u4 = __ldcg(reinterpret_cast<const uint4*>(row + col8));
      } else {
        uint16_t tmp[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) tmp[j] = __ldcg(reinterpret_cast<const uint16_t*>(row + col8 + j));
        u4 = *reinterpret_cast<const uint4*>(tmp);
      }
      const uint32_t words[4] = {u4.x, u4.y, u4.z, u4.w};
      float vals[8];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[w]);
        vals[2 * w] = __bfloat162float(b2.x);
        vals[2 * w + 1] = __bfloat162float(b2.y);
      }
      if (nw_aligned) {
        const float4 nw0 = __ldg(reinterpret_cast<const float4*>(out_norm_w + col8));
        const float4 nw1 = __ldg(reinterpret_cast<const float4*>(out_norm_w + col8 + 4));
        vals[0] *= rstd * nw0.x;
        vals[1] *= rstd * nw0.y;
        vals[2] *= rstd * nw0.z;
        vals[3] *= rstd * nw0.w;
        vals[4] *= rstd * nw1.x;
        vals[5] *= rstd * nw1.y;
        vals[6] *= rstd * nw1.z;
        vals[7] *= rstd * nw1.w;
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) vals[j] *= rstd * __ldg(out_norm_w + col8 + j);
      }
      const uint4 out_u4 = gguf_cuda::PackFloat8ToBf16x2(vals);
      if (out_aligned) {
        *reinterpret_cast<uint4*>(row + col8) = out_u4;
      } else {
        const uint32_t ow[4] = {out_u4.x, out_u4.y, out_u4.z, out_u4.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          *reinterpret_cast<__nv_bfloat162*>(row + col8 + 2 * w) = *reinterpret_cast<const __nv_bfloat162*>(&ow[w]);
        }
      }
    }
    if constexpr (kMaxToks > 1) {
      if (t + 1 < num_tokens) __syncthreads();
    }
  }
}

// High-occupancy K-split decode fast path for M=2..8 (hidden_size == 2304, rank == 64):
// Reads pre-normalized gate_in [M, 4608] (from InklingDualRmsNorm2304Kernel) and loads w_down [4608, 64] ONCE
// across all M <= 8 tokens with only ONE CTA barrier.
// Grid: (8, 18) = 144 CTAs, Block: 256 (8 warps).
template <bool kPreloadWeights = false>
__global__ __launch_bounds__(256) void InklingLoopDownKsplitMultiDecodeKernel(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ w_down,
    float* __restrict__ partial_out,
    int num_tokens) {
  constexpr int kSplits = 18;
  const int c8 = static_cast<int>(blockIdx.x) << 3;  // 0..56
  const int split = static_cast<int>(blockIdx.y);    // 0..17
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7 (each warp owns 1 token!)
  const int lane = tid & 31;  // 0..31
  const int k0 = split * 256;

  // Stage w_down[k0..k0+255, c8..c8+7] (4 KB) and gate_in[0..M-1, k0..k0+255] (4 KB) into SMEM once.
  __shared__ uint4 s_w[256];
  __shared__ __nv_bfloat16 s_x[8][256];

  if constexpr (kPreloadWeights) {
    s_w[tid] = gguf_cuda::LoadU4Dev(w_down + static_cast<int64_t>(k0 + tid) * 64 + c8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    s_w[tid] = gguf_cuda::LoadU4Dev(w_down + static_cast<int64_t>(k0 + tid) * 64 + c8);
  }
  for (int t = 0; t < num_tokens; ++t) {
    s_x[t][tid] = __ldg(gate_in + static_cast<int64_t>(t) * 4608 + k0 + tid);
  }
  __syncthreads();

  if (warp < num_tokens) {
    const int t = warp;
    float acc[8] = {};
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int k = step * 32 + lane;
      const float xv = __bfloat162float(s_x[t][k]);
      const uint4 w_u4 = s_w[k];
      const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.x);
      const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.y);
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.z);
      const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.w);
      acc[0] += xv * __bfloat162float(b0.x);
      acc[1] += xv * __bfloat162float(b0.y);
      acc[2] += xv * __bfloat162float(b1.x);
      acc[3] += xv * __bfloat162float(b1.y);
      acc[4] += xv * __bfloat162float(b2.x);
      acc[5] += xv * __bfloat162float(b2.y);
      acc[6] += xv * __bfloat162float(b3.x);
      acc[7] += xv * __bfloat162float(b3.y);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float tot = WarpReduceSum(acc[j]);
      if (lane == 0) {
        partial_out[(t * kSplits + split) * 64 + c8 + j] = tot;
      }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

// Decode fast path for InklingLoopControl (fallback when d_done_counter is unavailable):
// Grid: (8, num_tokens), Block: 256 (8 warps). Each CTA computes 8 cols (1 uint4) of gate = gate_in @ w_down [4608, 64].
__global__ __launch_bounds__(256) void InklingLoopDownDecodeKernel(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ w_down,
    __nv_bfloat16* __restrict__ gate_out) {
  const int c8 = static_cast<int>(blockIdx.x) << 3;  // 0..56
  const int tok = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __nv_bfloat16* x_row = gate_in + static_cast<int64_t>(tok) * 4608;
  float acc[8] = {};
  for (int k = tid; k < 4608; k += 256) {
    const float xv = __bfloat162float(__ldg(x_row + k));
    const uint4 w_u4 = gguf_cuda::LoadU4Dev(w_down + static_cast<int64_t>(k) * 64 + c8);
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.y);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.z);
    const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&w_u4.w);
    acc[0] += xv * __bfloat162float(b0.x);
    acc[1] += xv * __bfloat162float(b0.y);
    acc[2] += xv * __bfloat162float(b1.x);
    acc[3] += xv * __bfloat162float(b1.y);
    acc[4] += xv * __bfloat162float(b2.x);
    acc[5] += xv * __bfloat162float(b2.y);
    acc[6] += xv * __bfloat162float(b3.x);
    acc[7] += xv * __bfloat162float(b3.y);
  }

  __shared__ float s_sum[8][8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float v = WarpReduceSum(acc[j]);
    if (lane == 0) s_sum[warp][j] = v;
  }
  __syncthreads();

  if (tid < 8) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_sum[w][tid];
    gate_out[tok * 64 + c8 + tid] = __float2bfloat16_rn(tot);
  }
}

// Fused gate @ w_gain_forget [64, 4608] + tanh + (1 - forget)*cur + gain*msg!
// Grid: (36, num_tokens), Block: 64 (1 thread per output dim, 36 * 64 == 2304!).
__global__ __launch_bounds__(64) void InklingLoopUpMixDecodeKernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ msg,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ w_gf,
    __nv_bfloat16* __restrict__ out) {
  const int c = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ float s_g[64];
  s_g[tid] = __bfloat162float(__ldg(gate + tok * 64 + tid));
  __syncthreads();

  float acc_g = 0.0f;
  float acc_f = 0.0f;
#pragma unroll 8
  for (int r = 0; r < 64; ++r) {
    const float gv = s_g[r];
    const __nv_bfloat16* w_row = w_gf + static_cast<int64_t>(r) * 4608 + c;
    acc_g += gv * __bfloat162float(__ldg(w_row));
    acc_f += gv * __bfloat162float(__ldg(w_row + 2304));
  }

  const float cv = __bfloat162float(__ldg(cur + static_cast<int64_t>(tok) * 2304 + c));
  const float mv = __bfloat162float(__ldg(msg + static_cast<int64_t>(tok) * 2304 + c));
  const float mixed = (1.0f - tanhf(acc_f)) * cv + tanhf(acc_g) * mv;
  out[static_cast<int64_t>(tok) * 2304 + c] = __float2bfloat16_rn(mixed);
}

// High-occupancy 144-CTA UpMix for M=2..8 decode (16 channels/CTA, zero inter-CTA fence/atomic):
// Each CTA reads its 16 columns of w_gf ONCE and reuses across all M<=8 tokens.
// Paired with InklingRmsNormInplace2304Kernel<<<M, 288>>> so all M tokens normalize in parallel on M SMs.
template <bool kPreloadWeights = false>
__global__ __launch_bounds__(256) void InklingLoopUpMixMultiDecodeKernel(
    const __nv_bfloat16* __restrict__ cur,
    const __nv_bfloat16* __restrict__ msg,
    const float* __restrict__ partial_in,
    const __nv_bfloat16* __restrict__ w_gf,
    __nv_bfloat16* __restrict__ out,
    int num_tokens) {
  constexpr int D = 2304;
  constexpr int kSplits = 18;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int half = lane >> 4;   // 0 or 1
  const int c_loc = lane & 15;  // 0..15
  const int ch = static_cast<int>(blockIdx.x) * 16 + c_loc;
  const int r_base = (warp * 2 + half) * 4;

  float wg_reg[4];
  float wf_reg[4];
  if constexpr (kPreloadWeights) {
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const __nv_bfloat16* w_row = w_gf + static_cast<int64_t>(r_base + dr) * (2 * D) + ch;
      wg_reg[dr] = __bfloat162float(__ldg(w_row));
      wf_reg[dr] = __bfloat162float(__ldg(w_row + D));
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const __nv_bfloat16* w_row = w_gf + static_cast<int64_t>(r_base + dr) * (2 * D) + ch;
      wg_reg[dr] = __bfloat162float(__ldg(w_row));
      wf_reg[dr] = __bfloat162float(__ldg(w_row + D));
    }
  }

  __shared__ float s_gate[8][64];
  __shared__ float s_red[8][2][8][16];  // 8 KB total

  const int total_gate = num_tokens * 64;
  for (int idx = tid; idx < total_gate; idx += 256) {
    const int t = idx >> 6;
    const int r = idx & 63;
    float tot = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      tot += __ldg(partial_in + (t * kSplits + s) * 64 + r);
    }
    s_gate[t][r] = RoundBf16(tot);
  }
  __syncthreads();

  float acc_g[8] = {};
  float acc_f[8] = {};
#pragma unroll
  for (int dr = 0; dr < 4; ++dr) {
    const int r = r_base + dr;
    const float wg = wg_reg[dr];
    const float wf = wf_reg[dr];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < num_tokens) {
        const float gv = s_gate[t][r];
        acc_g[t] += gv * wg;
        acc_f[t] += gv * wf;
      }
    }
  }

  // Reduce the two 16-lane halves within each warp before writing 8 KB SMEM.
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < num_tokens) {
      const float g_pair = acc_g[t] + __shfl_xor_sync(0xffffffffu, acc_g[t], 16);
      const float f_pair = acc_f[t] + __shfl_xor_sync(0xffffffffu, acc_f[t], 16);
      if (half == 0) {
        s_red[t][0][warp][c_loc] = g_pair;
        s_red[t][1][warp][c_loc] = f_pair;
      }
    }
  }
  __syncthreads();

  if (warp < num_tokens && half == 0) {
    const int t = warp;
    float g_tot = 0.0f;
    float f_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      g_tot += s_red[t][0][w][c_loc];
      f_tot += s_red[t][1][w][c_loc];
    }
    const float cv = __bfloat162float(__ldg(cur + static_cast<int64_t>(t) * D + ch));
    const float mv = __bfloat162float(__ldg(msg + static_cast<int64_t>(t) * D + ch));
    const float mixed = (1.0f - tanhf(f_tot)) * cv + tanhf(g_tot) * mv;
    out[static_cast<int64_t>(t) * D + ch] = __float2bfloat16_rn(mixed);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

// Fast vectorized 288-thread (8 elems/thread = 2304) in-place RMSNorm for D=2304 (1 CTA per token).
template <bool kPreloadWeights = false>
__global__ __launch_bounds__(288) void InklingRmsNormInplace2304Kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ out_norm_w,
    float eps) {
  constexpr int D = 2304;
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col8 = tid << 3;
  __shared__ float s_sq[9];
  __shared__ float s_rstd;

  float nw_vals[8];
  const bool nw_aligned = (reinterpret_cast<uintptr_t>(out_norm_w) & 15u) == 0;
  auto load_nw = [&]() {
    if (nw_aligned) {
      const float4 nw0 = __ldg(reinterpret_cast<const float4*>(out_norm_w + col8));
      const float4 nw1 = __ldg(reinterpret_cast<const float4*>(out_norm_w + col8 + 4));
      nw_vals[0] = nw0.x;
      nw_vals[1] = nw0.y;
      nw_vals[2] = nw0.z;
      nw_vals[3] = nw0.w;
      nw_vals[4] = nw1.x;
      nw_vals[5] = nw1.y;
      nw_vals[6] = nw1.z;
      nw_vals[7] = nw1.w;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) nw_vals[j] = __ldg(out_norm_w + col8 + j);
    }
  };
  if constexpr (kPreloadWeights) {
    load_nw();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    load_nw();
  }

  __nv_bfloat16* row = out + static_cast<int64_t>(tok) * D;
  const uint4 u4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0)
                       ? *reinterpret_cast<const uint4*>(row + col8)
                       : gguf_cuda::LoadU4Dev(row + col8);
  const uint32_t words[4] = {u4.x, u4.y, u4.z, u4.w};
  float vals[8];
  float sq = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[w]));
    vals[2 * w] = f2.x;
    vals[2 * w + 1] = f2.y;
    sq += f2.x * f2.x + f2.y * f2.y;
  }
  sq = WarpReduceSum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) tot += s_sq[w];
    s_rstd = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;
#pragma unroll
  for (int j = 0; j < 8; ++j) vals[j] *= rstd * nw_vals[j];
  const uint4 out_u4 = gguf_cuda::PackFloat8ToBf16x2(vals);
  if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0) {
    *reinterpret_cast<uint4*>(row + col8) = out_u4;
  } else {
    StoreU4Dev(row + col8, out_u4);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n");
#endif
}

__global__ __launch_bounds__(256) void InklingRmsNormInplaceKernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ out_norm_w,
    int hidden_size,
    float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_sq[8];
  __shared__ float s_rstd;

  __nv_bfloat16* row = out + static_cast<int64_t>(tok) * hidden_size;
  float sq = 0.0f;
  for (int c = tid; c < hidden_size; c += 256) {
    const float v = __bfloat162float(row[c]);
    sq += v * v;
  }
  sq = WarpReduceSum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_sq[w];
    s_rstd = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;
  for (int c = tid; c < hidden_size; c += 256) {
    row[c] = __float2bfloat16_rn(__bfloat162float(row[c]) * rstd * __ldg(out_norm_w + c));
  }
}

// ============================================================================
// 5. InklingMarkovHead
// ============================================================================

constexpr int kMarkovPartBlocks = 256;
constexpr int kMarkovMaxTopK = 16;

// Parallel 48-CTA coalesced warp-row GEMV: [B, 512] @ [768, 512]^T -> [B, 768]
// Grid: (48, batch_size), Block: 128 (4 warps, 4 rows per warp = 16 rows per CTA).
// On step == 0, fuses initial anchor token lookup and zero state (eliminating cudaMemsetAsync + init kernel
// and skipping the zero-state half of rnn_w_sp).
__global__ __launch_bounds__(128) void InklingMarkovRnnLinearKernel(
    const float* __restrict__ state,
    const int64_t* __restrict__ input_ids,
    const int32_t* __restrict__ prev_tok,
    const __nv_bfloat16* __restrict__ markov_w1,
    const float* __restrict__ rnn_w_sp,
    float* __restrict__ proj_out,
    int step,
    int block_size,
    int markov_w1_rows) {
  constexpr int R = 256;
  const int cta_row_base = static_cast<int>(blockIdx.x) * 16;
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;  // 0..31

  __shared__ float s_in[2 * R];
  int32_t prev = 0;
  if (step == 0) {
    const int64_t id0 = __ldg(input_ids + static_cast<int64_t>(b) * block_size);
    prev = (id0 >= 0 && id0 < markov_w1_rows) ? static_cast<int32_t>(id0) : 0;
  } else {
    prev = __ldg(prev_tok + b);
    if (prev < 0 || prev >= markov_w1_rows) prev = 0;
  }

  for (int idx = tid; idx < R; idx += 128) {
    s_in[idx] = (step == 0) ? 0.0f : __ldg(state + b * R + idx);
    s_in[R + idx] = __bfloat162float(__ldg(markov_w1 + static_cast<int64_t>(prev) * R + idx));
  }
  __syncthreads();

  const int row0 = cta_row_base + warp * 4;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int col4_begin = (step == 0) ? ((R / 4) + lane) : lane;
  for (int col4 = col4_begin; col4 < (2 * R) / 4; col4 += 32) {
    const float4 x4 = *reinterpret_cast<const float4*>(s_in + col4 * 4);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float4 w4 = __ldg(reinterpret_cast<const float4*>(rnn_w_sp + static_cast<int64_t>(row0 + r) * (2 * R) + col4 * 4));
      acc[r] += w4.x * x4.x + w4.y * x4.y + w4.z * x4.z + w4.w * x4.w;
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    acc[r] = WarpReduceSum(acc[r]);
    if (lane == 0) {
      proj_out[static_cast<int64_t>(b) * (3 * R) + row0 + r] = acc[r];
    }
  }
}

__global__ __launch_bounds__(256) void InklingMarkovRnnGateKernel(
    const float* __restrict__ ctx_proj,
    const float* __restrict__ proj_sp,
    float* __restrict__ state,
    float* __restrict__ latent,
    int step,
    int num_draft_tokens) {
  constexpr int R = 256;
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);  // 0..255

  const float st_v = (step == 0) ? 0.0f : state[b * R + tid];
  const float* ctx_row = ctx_proj + (static_cast<int64_t>(b) * num_draft_tokens + step) * (3 * R);
  const float* sp_row = proj_sp + static_cast<int64_t>(b) * (3 * R);

  const float raw_g = __ldg(ctx_row + tid) + __ldg(sp_row + tid);
  const float raw_c = __ldg(ctx_row + R + tid) + __ldg(sp_row + R + tid);
  const float raw_o = __ldg(ctx_row + 2 * R + tid) + __ldg(sp_row + 2 * R + tid);

  const float g_bf = RoundBf16(1.0f / (1.0f + expf(-RoundBf16(raw_g))));
  const float c_bf = RoundBf16(tanhf(RoundBf16(raw_c)));
  const float new_st = RoundBf16(RoundBf16(g_bf * st_v) + RoundBf16(RoundBf16(1.0f - g_bf) * c_bf));
  const float lat_v = RoundBf16(tanhf(RoundBf16(raw_o)));

  state[b * R + tid] = new_st;
  latent[b * R + tid] = lat_v;
}

template <int kFoldType>
__global__ __launch_bounds__(256) void InklingMarkovFoldTopKStage1Kernel(
    const __nv_bfloat16* __restrict__ base_logits,
    const float* __restrict__ latent,
    const uint8_t* __restrict__ fold_weight,
    const float* __restrict__ fold_bias,
    InklingMarkovHeadParams p,
    int step,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids) {
  constexpr int R = 256;
  // Bidirectional CTA sweep across odd/even steps keeps ~77% of the 54.4 MB fold_weight hot in L2.
  const int cta = (step & 1) ? (kMarkovPartBlocks - 1 - static_cast<int>(blockIdx.x))
                             : static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;  // 0..31

  __shared__ float s_lat[R];
  __shared__ float s_cand_v[1024];
  __shared__ int32_t s_cand_i[1024];
  __shared__ float s_wmax_v[8];
  __shared__ int32_t s_wmax_i[8];
  __shared__ int32_t s_winner_i;

  s_lat[tid] = __ldg(latent + b * R + tid);
  __syncthreads();

  const int vocab_per_cta = (p.unpadded_vocab_size + kMarkovPartBlocks - 1) / kMarkovPartBlocks;
  const int v_begin = cta * vocab_per_cta;
  const int v_end = min(p.unpadded_vocab_size, v_begin + vocab_per_cta);
  const int local_count = max(0, v_end - v_begin);

  const __nv_bfloat16* base_row =
      base_logits + (static_cast<int64_t>(b) * p.num_draft_tokens + step) * p.padded_vocab_size;
  const bool w_aligned4 = ((reinterpret_cast<uintptr_t>(fold_weight) & 3u) == 0) && ((p.fold_row_bytes & 3) == 0);

  for (int idx = warp; idx < local_count; idx += 8) {
    const int v = v_begin + idx;
    const uint8_t* w_row = fold_weight + static_cast<int64_t>(v) * p.fold_row_bytes;
    float dot = 0.0f;
    if constexpr (kFoldType == gguf_quant::kGgmlTypeQ8_0) {
      const int blk_idx = lane >> 2;
      const int sub = lane & 3;
      const float* lat8 = s_lat + blk_idx * 32 + sub * 8;
      float d = 0.0f;
      uint32_t q0 = 0u, q1 = 0u;
      if (w_aligned4) {
        const int pair_idx = lane >> 3;
        const int pl = lane & 7;
        const int pair_base_lane = pair_idx << 3;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(w_row + pair_idx * 68);
        const uint32_t w_lo = __ldg(p32 + 2 * pl);
        const uint32_t w_hi = __ldg(p32 + 2 * pl + 1);
        const uint32_t w_tail = (pl == 7) ? __ldg(p32 + 16) : 0u;
        const uint32_t next_lo = __shfl_down_sync(0xffffffffu, w_lo, 1);
        const uint32_t h0 = __shfl_sync(0xffffffffu, w_lo, pair_base_lane);
        const uint32_t h8 = __shfl_sync(0xffffffffu, w_lo, pair_base_lane + 4);
        if (pl < 4) {
          d = gguf_cuda::Fp16ToFloatDev(static_cast<uint16_t>(h0 & 0xFFFFu));
          q0 = __funnelshift_r(w_lo, w_hi, 16);
          q1 = __funnelshift_r(w_hi, next_lo, 16);
        } else {
          d = gguf_cuda::Fp16ToFloatDev(static_cast<uint16_t>(h8 >> 16));
          q0 = w_hi;
          q1 = (pl == 7) ? w_tail : next_lo;
        }
      } else {
        const uint8_t* blk = w_row + blk_idx * 34;
        d = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(blk));
        q0 = gguf_cuda::ReadU32Unaligned2BDev(blk + 2 + sub * 8);
        q1 = gguf_cuda::ReadU32Unaligned2BDev(blk + 6 + sub * 8);
      }
      const float4 l0 = *reinterpret_cast<const float4*>(lat8);
      const float4 l1 = *reinterpret_cast<const float4*>(lat8 + 4);
      float s_acc = static_cast<float>(static_cast<int8_t>(q0 & 0xFFu)) * l0.x +
                    static_cast<float>(static_cast<int8_t>((q0 >> 8) & 0xFFu)) * l0.y +
                    static_cast<float>(static_cast<int8_t>((q0 >> 16) & 0xFFu)) * l0.z +
                    static_cast<float>(static_cast<int8_t>((q0 >> 24) & 0xFFu)) * l0.w +
                    static_cast<float>(static_cast<int8_t>(q1 & 0xFFu)) * l1.x +
                    static_cast<float>(static_cast<int8_t>((q1 >> 8) & 0xFFu)) * l1.y +
                    static_cast<float>(static_cast<int8_t>((q1 >> 16) & 0xFFu)) * l1.z +
                    static_cast<float>(static_cast<int8_t>((q1 >> 24) & 0xFFu)) * l1.w;
      dot += d * s_acc;
    } else {
      const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(w_row);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = lane * 8 + j;
        dot += __bfloat162float(__ldg(w_bf + col)) * s_lat[col];
      }
    }
    dot = WarpReduceSum(dot);
    if (lane == 0) {
      const float bias_l = RoundBf16(dot + __ldg(fold_bias + v));
      const float base_l = __bfloat162float(__ldg(base_row + v));
      // softcap * tanhf(x / softcap) is strictly monotonic in x; defer tanhf to the top_k winners below.
      s_cand_v[idx] = RoundBf16(base_l + bias_l);
      s_cand_i[idx] = v;
    }
  }
  __syncthreads();

  // Load up to 4 candidates per thread into registers (`vocab_per_cta = 782 <= 1024`)!
  float rv[4];
  int32_t ri[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int idx = tid + c * 256;
    if (idx < local_count) {
      rv[c] = s_cand_v[idx];
      ri[c] = s_cand_i[idx];
    } else {
      rv[c] = -INFINITY;
      ri[c] = INT32_MAX;
    }
  }

  float* out_v = part_vals + (static_cast<int64_t>(b) * kMarkovPartBlocks + cta) * p.top_k;
  int32_t* out_i = part_ids + (static_cast<int64_t>(b) * kMarkovPartBlocks + cta) * p.top_k;

  for (int k = 0; k < p.top_k; ++k) {
    float best_v = rv[0];
    int32_t best_i = ri[0];
#pragma unroll
    for (int c = 1; c < 4; ++c) {
      if (rv[c] > best_v || (rv[c] == best_v && ri[c] < best_i)) {
        best_v = rv[c];
        best_i = ri[c];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_wmax_v[warp] = best_v;
      s_wmax_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
      float fv = (lane < 8) ? s_wmax_v[lane] : -INFINITY;
      int32_t fi = (lane < 8) ? s_wmax_i[lane] : INT32_MAX;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, fv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, fi, off);
        if (ov > fv || (ov == fv && oi < fi)) {
          fv = ov;
          fi = oi;
        }
      }
      if (lane == 0) {
        out_v[k] = (fv > -INFINITY) ? (p.softcap * tanhf(fv / p.softcap)) : -INFINITY;
        out_i[k] = fi;
        s_winner_i = fi;
      }
    }
    __syncthreads();
    const int32_t win = s_winner_i;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (win < INT32_MAX && ri[c] == win) {
        rv[c] = -INFINITY;
        ri[c] = INT32_MAX;
      }
    }
  }
}

__global__ __launch_bounds__(256) void InklingMarkovFoldTopKStage2Kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    const int32_t* __restrict__ vocab_map,
    int32_t* __restrict__ prev_tok,
    int32_t* __restrict__ candidate_ids,
    float* __restrict__ scores,
    int step,
    int num_draft_tokens,
    int top_k) {
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int total_cands = kMarkovPartBlocks * top_k;  // <= 4096 (1 sorted partition of top_k per thread!)
  __shared__ float s_wmax_v[8];
  __shared__ int32_t s_wmax_i[8];
  __shared__ float s_top_v[kMarkovMaxTopK];
  __shared__ int32_t s_winner_i;

  // Each Stage1 partition (cta == tid) wrote its top_k entries in descending order; merge via per-thread head cursor.
  const float* pv = part_vals + static_cast<int64_t>(b) * total_cands + tid * top_k;
  const int32_t* pi = part_ids + static_cast<int64_t>(b) * total_cands + tid * top_k;
  int pos = 0;
  float cur_v = (top_k > 0) ? __ldg(pv) : -INFINITY;
  int32_t cur_i = (top_k > 0) ? __ldg(pi) : INT32_MAX;

  int32_t* dst_ids = candidate_ids + (static_cast<int64_t>(b) * num_draft_tokens + step) * top_k;
  float* dst_scores = scores + (static_cast<int64_t>(b) * num_draft_tokens + step) * top_k * top_k;

  for (int k = 0; k < top_k; ++k) {
    float best_v = cur_v;
    int32_t best_i = cur_i;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_wmax_v[warp] = best_v;
      s_wmax_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
      float fv = (lane < 8) ? s_wmax_v[lane] : -INFINITY;
      int32_t fi = (lane < 8) ? s_wmax_i[lane] : INT32_MAX;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, fv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, fi, off);
        if (ov > fv || (ov == fv && oi < fi)) {
          fv = ov;
          fi = oi;
        }
      }
      if (lane == 0) {
        const int32_t safe_i = (fi < INT32_MAX) ? fi : 0;
        const int32_t out_tok_id =
            (vocab_map != nullptr && fi < INT32_MAX) ? __ldg(vocab_map + safe_i) : safe_i;
        dst_ids[k] = out_tok_id;
        s_top_v[k] = fv;
        if (k == 0) prev_tok[b] = out_tok_id;
        s_winner_i = fi;
      }
    }
    __syncthreads();
    const int32_t win = s_winner_i;
    if (win < INT32_MAX && cur_i == win) {
      ++pos;
      if (pos < top_k) {
        cur_v = __ldg(pv + pos);
        cur_i = __ldg(pi + pos);
      } else {
        cur_v = -INFINITY;
        cur_i = INT32_MAX;
      }
    }
  }

  for (int idx = tid; idx < top_k * top_k; idx += 256) {
    dst_scores[idx] = s_top_v[idx % top_k];
  }
}

size_t Align256(size_t v) {
  return (v + 255u) & ~size_t{255u};
}

// ============================================================================
// 4. InklingAttnProj
// ============================================================================

__device__ __forceinline__ void DecodeInklingProjSubBlock8(
    const uint8_t* row_ptr, int ggml_type, int sb32_idx, int t, float (&out)[8]) {
  switch (ggml_type) {
    case gguf_quant::kGgmlTypeQ8_0:
      gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ8_0>(row_ptr, sb32_idx, t, out);
      return;
    case gguf_quant::kGgmlTypeQ6_K:
      gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ6_K>(row_ptr, sb32_idx, t, out);
      return;
    case gguf_quant::kGgmlTypeQ5_K:
      gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ5_K>(row_ptr, sb32_idx, t, out);
      return;
    case gguf_quant::kGgmlTypeQ4_K:
      gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ4_K>(row_ptr, sb32_idx, t, out);
      return;
    case gguf_quant::kGgmlTypeIQ3_XXS:
      gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeIQ3_XXS>(row_ptr, sb32_idx, t, out);
      return;
    case gguf_quant::kGgmlTypeIQ4_XS:
      gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeIQ4_XS>(row_ptr, sb32_idx, t, out);
      return;
    case gguf_quant::kGgmlTypeBF16:
      gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeBF16>(row_ptr, sb32_idx, t, out);
      return;
    default:
      gguf_cuda::DecodeGgufSubBlock8(row_ptr, ggml_type, sb32_idx, t, out);
      return;
  }
}

// Fused 6/8-projection Tensor-Core MMA kernel for 1 <= num_tokens <= 8!
// 192 threads (6 warps): 1 16-row tile per CTA x KW=6 K-split warps per tile (exact divisor of K=2304: 36 pairs, 72 sb32, 18 h128).
__global__ __launch_bounds__(192) void InklingAttnProjTcKernel(
    const __nv_bfloat16* __restrict__ in_q,
    const __nv_bfloat16* __restrict__ in_k,
    const __nv_bfloat16* __restrict__ in_v,
    const uint8_t* __restrict__ wq,
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const uint8_t* __restrict__ wr,
    const uint8_t* __restrict__ wgate,
    const uint8_t* __restrict__ wsink,
    const __nv_bfloat16* __restrict__ k_conv_proj,
    const __nv_bfloat16* __restrict__ v_conv_proj,
    InklingAttnProjParams p,
    __nv_bfloat16* __restrict__ q_raw,
    __nv_bfloat16* __restrict__ kv_cat,
    __nv_bfloat16* __restrict__ r_raw,
    __nv_bfloat16* __restrict__ gate_raw,
    __nv_bfloat16* __restrict__ sink_raw,
    __nv_bfloat16* __restrict__ kvd_3d) {
  const int tid = static_cast<int>(threadIdx.x);
  const int k_split = tid >> 5;  // 0..7 (8 warps K-splitting K=2304!)
  const int lane = tid & 31;     // 0..31
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3

  const int t_q = (p.n_q + 15) >> 4;
  const int t_k = (p.n_kv + 15) >> 4;
  const int t_v = t_k;
  const int t_r = (p.n_r + 15) >> 4;
  const int t_gate = (p.n_gate + 15) >> 4;
  const int t_sink = (p.n_sink + 15) >> 4;
  const int t_kd = p.has_dyn_conv ? 2 : 0;
  const int t_vd = p.has_dyn_conv ? 2 : 0;
  const int total_tiles = t_q + t_k + t_v + t_r + t_gate + t_sink + t_kd + t_vd;

  const int tile_id = static_cast<int>(blockIdx.x);

  const __nv_bfloat16* src_act = in_q;
  const uint8_t* w_base = wq;
  int64_t rb = p.rb_q;
  int w_type = p.wq_type;
  int sub_n = p.n_q;
  int sub_row0 = 0;
  __nv_bfloat16* dst_base = q_raw;
  int dst_stride = p.n_q;

  if (tile_id < t_q) {
    sub_row0 = tile_id * 16;
  } else if (tile_id < t_q + t_k) {
    src_act = in_k;
    w_base = wk;
    rb = p.rb_k;
    w_type = p.wk_type;
    sub_n = p.n_kv;
    sub_row0 = (tile_id - t_q) * 16;
    dst_base = kv_cat;
    dst_stride = 2 * p.n_kv;
  } else if (tile_id < t_q + t_k + t_v) {
    src_act = in_v;
    w_base = wv;
    rb = p.rb_v;
    w_type = p.wv_type;
    sub_n = p.n_kv;
    sub_row0 = (tile_id - (t_q + t_k)) * 16;
    dst_base = kv_cat + p.n_kv;
    dst_stride = 2 * p.n_kv;
  } else if (tile_id < t_q + t_k + t_v + t_r) {
    w_base = wr;
    rb = p.rb_r;
    w_type = p.wr_type;
    sub_n = p.n_r;
    sub_row0 = (tile_id - (t_q + t_k + t_v)) * 16;
    dst_base = r_raw;
    dst_stride = p.n_r;
  } else if (tile_id < t_q + t_k + t_v + t_r + t_gate) {
    w_base = wgate;
    rb = p.rb_gate;
    w_type = p.wgate_type;
    sub_n = p.n_gate;
    sub_row0 = (tile_id - (t_q + t_k + t_v + t_r)) * 16;
    dst_base = gate_raw;
    dst_stride = p.n_gate;
  } else if (tile_id < t_q + t_k + t_v + t_r + t_gate + t_sink) {
    w_base = wsink;
    rb = p.rb_sink;
    w_type = p.wsink_type;
    sub_n = p.n_sink;
    sub_row0 = (tile_id - (t_q + t_k + t_v + t_r + t_gate)) * 16;
    dst_base = sink_raw;
    dst_stride = p.n_sink;
  } else if (tile_id < t_q + t_k + t_v + t_r + t_gate + t_sink + t_kd) {
    src_act = in_k;
    w_base = reinterpret_cast<const uint8_t*>(k_conv_proj);
    rb = static_cast<int64_t>(p.k) * sizeof(__nv_bfloat16);
    w_type = gguf_quant::kGgmlTypeBF16;
    sub_n = 32;
    sub_row0 = (tile_id - (t_q + t_k + t_v + t_r + t_gate + t_sink)) * 16;
    dst_base = kvd_3d;
    dst_stride = 64;
  } else {
    src_act = in_v;
    w_base = reinterpret_cast<const uint8_t*>(v_conv_proj);
    rb = static_cast<int64_t>(p.k) * sizeof(__nv_bfloat16);
    w_type = gguf_quant::kGgmlTypeBF16;
    sub_n = 32;
    sub_row0 = (tile_id - (t_q + t_k + t_v + t_r + t_gate + t_sink + t_kd)) * 16;
    dst_base = kvd_3d + 32;
    dst_stride = 64;
  }

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (tile_id < total_tiles) {
    const int r_lo = sub_row0 + g;
    const int r_hi = sub_row0 + 8 + g;
    const bool valid_lo = (r_lo < sub_n);
    const bool valid_hi = (r_hi < sub_n);
    const uint8_t* ptr_lo = w_base + static_cast<int64_t>(valid_lo ? r_lo : 0) * rb;
    const uint8_t* ptr_hi = w_base + static_cast<int64_t>(valid_hi ? r_hi : 0) * rb;

    const bool tok_valid = (g < p.num_tokens);
    const __nv_bfloat16* x_row = src_act + static_cast<int64_t>(tok_valid ? g : 0) * p.k;
    const bool x_aligned = ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0);

    if (w_type == gguf_quant::kGgmlTypeQ6_K) {
      const int num_h128 = p.k >> 7;
      const int full_h128 = (num_h128 / 6) * 6;
      for (int h128 = k_split; h128 < full_h128; h128 += 6) {
        gguf_cuda::Q6KHalf128Stage<false> st_lo{}, st_hi{};
        if (valid_lo) gguf_cuda::LoadQ6KHalf128Stage<false>(ptr_lo, h128, t, st_lo);
        if (valid_hi) gguf_cuda::LoadQ6KHalf128Stage<false>(ptr_hi, h128, t, st_hi);
#pragma unroll
        for (int qg = 0; qg < 4; ++qg) {
          const __nv_bfloat16* xp = x_row + h128 * 128 + qg * 32 + t * 8;
          const uint4 b_vec = tok_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(xp)) : gguf_cuda::LoadU4Dev(xp))
                                        : make_uint4(0u, 0u, 0u, 0u);
          const uint4 e_vec = valid_lo ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<false>(st_lo, qg, t) : make_uint4(0u, 0u, 0u, 0u);
          const uint4 o_vec = valid_hi ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<false>(st_hi, qg, t) : make_uint4(0u, 0u, 0u, 0u);
          gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
          gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
        }
      }
      for (int sb = (full_h128 << 2) + k_split; sb < (p.k >> 5); sb += 6) {
        const __nv_bfloat16* xp = x_row + sb * 32 + t * 8;
        const uint4 b_vec = tok_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(xp)) : gguf_cuda::LoadU4Dev(xp))
                                      : make_uint4(0u, 0u, 0u, 0u);
        float w_lo[8] = {}, w_hi[8] = {};
        if (valid_lo) gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ6_K>(ptr_lo, sb, t, w_lo);
        if (valid_hi) gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ6_K>(ptr_hi, sb, t, w_hi);
        const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
        const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
        gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    } else if (w_type == gguf_quant::kGgmlTypeQ8_0 && (p.k & 63) == 0 &&
               ((reinterpret_cast<uintptr_t>(w_base) | static_cast<uintptr_t>(rb)) & 3u) == 0) {
      const int num_pairs = p.k >> 6;
      for (int pair_idx = k_split; pair_idx < num_pairs; pair_idx += 6) {
        const __nv_bfloat16* xp0 = x_row + pair_idx * 64 + t * 8;
        const uint4 b0 = tok_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(xp0)) : gguf_cuda::LoadU4Dev(xp0))
                                   : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b1 = tok_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(xp0 + 32)) : gguf_cuda::LoadU4Dev(xp0 + 32))
                                   : make_uint4(0u, 0u, 0u, 0u);
        uint4 e0 = make_uint4(0u, 0u, 0u, 0u), e1 = e0, o0 = e0, o1 = e0;
        if (valid_lo) gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(ptr_lo + pair_idx * 68, t, e0, e1);
        if (valid_hi) gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(ptr_hi + pair_idx * 68, t, o0, o1);
        gguf_cuda::MmaBf16(acc, e0.x, o0.x, e0.y, o0.y, b0.x, b0.y);
        gguf_cuda::MmaBf16(acc, e0.z, o0.z, e0.w, o0.w, b0.z, b0.w);
        gguf_cuda::MmaBf16(acc, e1.x, o1.x, e1.y, o1.y, b1.x, b1.y);
        gguf_cuda::MmaBf16(acc, e1.z, o1.z, e1.w, o1.w, b1.z, b1.w);
      }
    } else if (w_type == gguf_quant::kGgmlTypeBF16) {
      const int num_sb32 = p.k >> 5;  // 72 -> 12 per warp!
      const __nv_bfloat16* bf_lo = reinterpret_cast<const __nv_bfloat16*>(ptr_lo);
      const __nv_bfloat16* bf_hi = reinterpret_cast<const __nv_bfloat16*>(ptr_hi);
      for (int sb = k_split; sb < num_sb32; sb += 6) {
        const int k_off = sb * 32 + t * 8;
        const __nv_bfloat16* xp = x_row + k_off;
        const uint4 b_vec = tok_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(xp)) : gguf_cuda::LoadU4Dev(xp))
                                      : make_uint4(0u, 0u, 0u, 0u);
        const uint4 e_vec = valid_lo ? gguf_cuda::LoadU4Dev(bf_lo + k_off) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 o_vec = valid_hi ? gguf_cuda::LoadU4Dev(bf_hi + k_off) : make_uint4(0u, 0u, 0u, 0u);
        gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    } else {
      const int num_sb32 = p.k >> 5;  // 72 -> 12 per warp!
      for (int sb = k_split; sb < num_sb32; sb += 6) {
        const __nv_bfloat16* xp = x_row + sb * 32 + t * 8;
        const uint4 b_vec = tok_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(xp)) : gguf_cuda::LoadU4Dev(xp))
                                      : make_uint4(0u, 0u, 0u, 0u);
        float w_lo[8] = {};
        float w_hi[8] = {};
        if (valid_lo) DecodeInklingProjSubBlock8(ptr_lo, w_type, sb, t, w_lo);
        if (valid_hi) DecodeInklingProjSubBlock8(ptr_hi, w_type, sb, t, w_hi);
        const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
        const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
        gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    }
  }

  __shared__ float s_red[6][16][9];
  s_red[k_split][g][2 * t + 0] = acc[0];
  s_red[k_split][g][2 * t + 1] = acc[1];
  s_red[k_split][8 + g][2 * t + 0] = acc[2];
  s_red[k_split][8 + g][2 * t + 1] = acc[3];
  __syncthreads();

  if (tile_id < total_tiles && tid < 16 * 8) {
    const int m = tid >> 4;
    const int ch = tid & 15;
    const int out_col = sub_row0 + ch;
    if (m < p.num_tokens && out_col < sub_n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 6; ++w) sum += s_red[w][ch][m];
      dst_base[static_cast<int64_t>(m) * dst_stride + out_col] = __float2bfloat16_rn(sum);
    }
  }
}

__device__ __forceinline__ uint4 UnpackInklingMmaPairBf16(const uint4& mma_half) {
  return make_uint4(__byte_perm(mma_half.x, mma_half.y, 0x5410u),
                    __byte_perm(mma_half.z, mma_half.w, 0x5410u),
                    __byte_perm(mma_half.x, mma_half.y, 0x7632u),
                    __byte_perm(mma_half.z, mma_half.w, 0x7632u));
}

template <int kCompileType, bool kAligned>
__global__ __launch_bounds__(256) void InklingFastDequantRowsBf16Kernel(
    const uint8_t* __restrict__ src_u8,
    int64_t row_bytes,
    int num_rows,
    int k,
    __nv_bfloat16* __restrict__ dst_bf16) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= num_rows) return;
  const uint8_t* row_ptr = src_u8 + static_cast<int64_t>(row) * row_bytes;
  __nv_bfloat16* dst_row = dst_bf16 + static_cast<int64_t>(row) * k;

  if constexpr (kCompileType == gguf_quant::kGgmlTypeQ6_K) {
    const int total_half128 = k >> 7;
    const int t = lane & 3;
    for (int h128 = (lane >> 2); h128 < total_half128; h128 += 8) {
      gguf_cuda::Q6KHalf128Stage<kAligned> st;
      gguf_cuda::LoadQ6KHalf128Stage<kAligned>(row_ptr, h128, t, st);
      __nv_bfloat16* base128 = dst_row + h128 * 128;
#pragma unroll
      for (int q_grp = 0; q_grp < 4; ++q_grp) {
        *reinterpret_cast<uint4*>(base128 + q_grp * 32 + t * 8) =
            gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAligned>(st, q_grp, t);
      }
    }
  } else {
    const int total_halves = k >> 4;
    for (int half_idx = lane; half_idx < total_halves; half_idx += 32) {
      const int sb32_idx = half_idx >> 1;
      const int half16 = half_idx & 1;
      uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row + half_idx * 16);
      if constexpr (kCompileType == gguf_quant::kGgmlTypeQ8_0) {
        uint4 raw, low, high;
        float d;
        gguf_cuda::LoadQ8SubBlock16AlignedStage(row_ptr, sb32_idx, half16, raw, d);
        gguf_cuda::DecodeQ8StageToBf16(raw, d, low, high);
        dst_u4[0] = UnpackInklingMmaPairBf16(low);
        dst_u4[1] = UnpackInklingMmaPairBf16(high);
      } else if constexpr (kCompileType == gguf_quant::kGgmlTypeQ5_K) {
        gguf_cuda::Q5KSubBlock16Stage st;
        uint4 low, high;
        gguf_cuda::LoadQ5KSubBlock16Stage<kAligned>(row_ptr, sb32_idx, half16, st);
        gguf_cuda::DecodeQ5KStageToBf16(st, low, high);
        dst_u4[0] = UnpackInklingMmaPairBf16(low);
        dst_u4[1] = UnpackInklingMmaPairBf16(high);
      } else if constexpr (kCompileType == gguf_quant::kGgmlTypeNVFP4) {
        uint4 low, high;
        gguf_cuda::DecodeNvfp4SubBlock16Bf16<kAligned>(row_ptr, sb32_idx, half16, low, high);
        dst_u4[0] = UnpackInklingMmaPairBf16(low);
        dst_u4[1] = UnpackInklingMmaPairBf16(high);
      }
    }
  }
}

// Fast GPU GGUF row dequantizer -> BF16 [num_rows, K] for prefill cuBLAS GEMMs!
// All 32 lanes per warp are active (8 sb32 blocks * 4 sub-blocks per warp = 64 sb32 blocks per 256-thread CTA).
__global__ __launch_bounds__(256) void InklingDequantRowsBf16Kernel(
    const uint8_t* __restrict__ src_u8,
    int64_t row_bytes,
    int ggml_type,
    int num_rows,
    int k,
    __nv_bfloat16* __restrict__ dst_bf16) {
  const int row = static_cast<int>(blockIdx.x);
  const int sb32 = static_cast<int>(blockIdx.y) * 64 + (static_cast<int>(threadIdx.x) >> 2);
  const int l = static_cast<int>(threadIdx.x) & 3;
  if (row >= num_rows || sb32 * 32 >= k) return;

  float vals[8];
  DecodeInklingProjSubBlock8(src_u8 + static_cast<int64_t>(row) * row_bytes, ggml_type, sb32, l, vals);
  uint4 packed = gguf_cuda::PackFloat8ToBf16x2(vals);
  *reinterpret_cast<uint4*>(dst_bf16 + static_cast<int64_t>(row) * k + sb32 * 32 + l * 8) = packed;
}

__global__ __launch_bounds__(256) void InklingUnpackAttnProjKernel(
    const __nv_bfloat16* __restrict__ packed_out,
    __nv_bfloat16* __restrict__ q_raw,
    __nv_bfloat16* __restrict__ kv_cat,
    __nv_bfloat16* __restrict__ r_raw,
    __nv_bfloat16* __restrict__ gate_raw,
    __nv_bfloat16* __restrict__ sink_raw,
    __nv_bfloat16* __restrict__ kvd_3d,
    int num_tokens,
    int n_q,
    int n_kv,
    int n_r,
    int n_gate,
    int n_sink,
    bool include_kv,
    bool include_kvd) {
  const int kv_cols = include_kv ? (2 * n_kv) : 0;
  const int kvd_cols = include_kvd ? 64 : 0;
  const int total_cols = n_q + kv_cols + n_r + n_gate + n_sink + kvd_cols;
  const int u4_per_row = total_cols >> 3;
  const int u4_idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (u4_idx >= u4_per_row) return;

  const int col = u4_idx << 3;
  for (int tok = static_cast<int>(blockIdx.y); tok < num_tokens; tok += static_cast<int>(gridDim.y)) {
    const uint4 val = __ldg(reinterpret_cast<const uint4*>(packed_out + static_cast<int64_t>(tok) * total_cols + col));
    if (col < n_q) {
      StoreU4Dev(q_raw + static_cast<int64_t>(tok) * n_q + col, val);
    } else if (include_kv && col < n_q + kv_cols) {
      StoreU4Dev(kv_cat + static_cast<int64_t>(tok) * kv_cols + (col - n_q), val);
    } else if (col < n_q + kv_cols + n_r) {
      StoreU4Dev(r_raw + static_cast<int64_t>(tok) * n_r + (col - n_q - kv_cols), val);
    } else if (col < n_q + kv_cols + n_r + n_gate) {
      StoreU4Dev(gate_raw + static_cast<int64_t>(tok) * n_gate + (col - n_q - kv_cols - n_r), val);
    } else if (col < n_q + kv_cols + n_r + n_gate + n_sink) {
      StoreU4Dev(sink_raw + static_cast<int64_t>(tok) * n_sink + (col - n_q - kv_cols - n_r - n_gate), val);
    } else {
      StoreU4Dev(kvd_3d + static_cast<int64_t>(tok) * 64 + (col - n_q - kv_cols - n_r - n_gate - n_sink), val);
    }
  }
}

}  // namespace

Status LaunchInklingAttnResCuda(
    cudaStream_t stream,
    const float* query,
    const float* norm_weight,
    bool norm_broadcast,
    bool static_weights,
    const void* const* srcs,
    int num_srcs,
    void* const* outs,
    int num_queries,
    int num_tokens,
    int hidden_size,
    float eps) {
  InklingAttnResPtrs ptrs{};
  for (int i = 0; i < num_srcs; ++i) ptrs.s[i] = static_cast<const __nv_bfloat16*>(srcs[i]);
  for (int q = 0; q < num_queries; ++q) ptrs.o[q] = static_cast<__nv_bfloat16*>(outs[q]);

  const dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(num_queries));
  if (hidden_size == 2304 && (reinterpret_cast<uintptr_t>(query) & 15u) == 0 &&
      (norm_weight == nullptr || (reinterpret_cast<uintptr_t>(norm_weight) & 15u) == 0)) {
    InklingAttnRes2304Kernel<<<grid, 288, 0, stream>>>(
        query, norm_weight, norm_broadcast, static_weights, ptrs, num_srcs, eps);
  } else {
    InklingAttnResGenericKernel<<<grid, 256, 0, stream>>>(
        query, norm_weight, norm_broadcast, static_weights, ptrs, num_srcs, hidden_size, eps);
  }
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchInklingLoopControlCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    const void* cur,
    const void* msg,
    const void* w_down,
    const void* w_gain_forget,
    const float* out_norm_weight,
    void* scratch_gate_in,
    void* scratch_gate,
    float* scratch_gf,
    int32_t* d_done_counter,
    void* out,
    int num_tokens,
    int hidden_size,
    int rank,
    float eps,
    bool weights_are_constant) {
  if (num_tokens <= 8 && hidden_size == 2304 && rank == 64 && d_done_counter != nullptr) {
    // scratch_gf has num_tokens * 4608 floats: [0 .. num_tokens*1152) holds 18-split partials,
    // [num_tokens*1152 .. num_tokens*1224) holds per-CTA sum-of-squares for fused RmsNormInplace.
    float* partial_buf = scratch_gf;
    float* cta_sq_buf = scratch_gf + num_tokens * 18 * 64;
    if (num_tokens == 1) {
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(d_done_counter, 0, sizeof(int32_t), stream));
      InklingLoopDownKsplitDecodeKernel<1><<<dim3(8u, 18u), 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(cur),
          static_cast<const __nv_bfloat16*>(msg),
          static_cast<const __nv_bfloat16*>(w_down),
          partial_buf,
          1,
          eps);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      InklingLoopUpMixFusedNormDecodeKernel<1><<<dim3(72u, 1u), 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(cur),
          static_cast<const __nv_bfloat16*>(msg),
          partial_buf,
          static_cast<const __nv_bfloat16*>(w_gain_forget),
          out_norm_weight,
          cta_sq_buf,
          d_done_counter,
          static_cast<__nv_bfloat16*>(out),
          1,
          eps);
      return CUDA_CALL(cudaGetLastError());
    }
    static onnxruntime::cuda::CudaPerDeviceFlag sm90_pdl;
    const bool use_pdl = sm90_pdl.Get([](int device) {
      return onnxruntime::cuda::DeviceRunsSm90Kernels(
          device, InklingDualRmsNorm2304Kernel, InklingLoopDownKsplitMultiDecodeKernel<true>,
          InklingLoopUpMixMultiDecodeKernel<true>, InklingRmsNormInplace2304Kernel<true>);
    });
    auto launch_pdl = [&](auto kernel, dim3 grid, unsigned int block, auto... args) {
      if (use_pdl) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(block);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(&cfg, kernel, args...) == cudaSuccess) {
          return;
        }
        static_cast<void>(cudaGetLastError());
      }
      kernel<<<grid, block, 0, stream>>>(args...);
    };
    const dim3 norm_grid(static_cast<unsigned int>(num_tokens), 2u);
    if ((reinterpret_cast<uintptr_t>(scratch_gate_in) & 15u) == 0) {
      launch_pdl(InklingDualRmsNorm2304Kernel, norm_grid, 288u,
                 static_cast<const __nv_bfloat16*>(cur),
                 static_cast<const __nv_bfloat16*>(msg),
                 static_cast<__nv_bfloat16*>(scratch_gate_in),
                 eps);
    } else {
      InklingDualRmsNormKernel<<<norm_grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(cur),
          static_cast<const __nv_bfloat16*>(msg),
          static_cast<__nv_bfloat16*>(scratch_gate_in),
          hidden_size,
          eps);
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    if (weights_are_constant) {
      launch_pdl(InklingLoopDownKsplitMultiDecodeKernel<true>, dim3(8u, 18u), 256u,
                 static_cast<const __nv_bfloat16*>(scratch_gate_in),
                 static_cast<const __nv_bfloat16*>(w_down),
                 partial_buf,
                 num_tokens);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      launch_pdl(InklingLoopUpMixMultiDecodeKernel<true>, dim3(144u, 1u), 256u,
                 static_cast<const __nv_bfloat16*>(cur),
                 static_cast<const __nv_bfloat16*>(msg),
                 partial_buf,
                 static_cast<const __nv_bfloat16*>(w_gain_forget),
                 static_cast<__nv_bfloat16*>(out),
                 num_tokens);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      launch_pdl(InklingRmsNormInplace2304Kernel<true>, dim3(static_cast<unsigned int>(num_tokens)), 288u,
                 static_cast<__nv_bfloat16*>(out),
                 out_norm_weight,
                 eps);
    } else {
      launch_pdl(InklingLoopDownKsplitMultiDecodeKernel<false>, dim3(8u, 18u), 256u,
                 static_cast<const __nv_bfloat16*>(scratch_gate_in),
                 static_cast<const __nv_bfloat16*>(w_down),
                 partial_buf,
                 num_tokens);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      launch_pdl(InklingLoopUpMixMultiDecodeKernel<false>, dim3(144u, 1u), 256u,
                 static_cast<const __nv_bfloat16*>(cur),
                 static_cast<const __nv_bfloat16*>(msg),
                 partial_buf,
                 static_cast<const __nv_bfloat16*>(w_gain_forget),
                 static_cast<__nv_bfloat16*>(out),
                 num_tokens);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      launch_pdl(InklingRmsNormInplace2304Kernel<false>, dim3(static_cast<unsigned int>(num_tokens)), 288u,
                 static_cast<__nv_bfloat16*>(out),
                 out_norm_weight,
                 eps);
    }
    return CUDA_CALL(cudaGetLastError());
  }

  const dim3 norm_grid(static_cast<unsigned int>(num_tokens), 2u);
  if (hidden_size == 2304 && (reinterpret_cast<uintptr_t>(scratch_gate_in) & 15u) == 0) {
    InklingDualRmsNorm2304Kernel<<<norm_grid, 288, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(cur),
        static_cast<const __nv_bfloat16*>(msg),
        static_cast<__nv_bfloat16*>(scratch_gate_in),
        eps);
  } else {
    InklingDualRmsNormKernel<<<norm_grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(cur),
        static_cast<const __nv_bfloat16*>(msg),
        static_cast<__nv_bfloat16*>(scratch_gate_in),
        hidden_size,
        eps);
  }
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  if (num_tokens <= 8 && hidden_size == 2304 && rank == 64) {
    InklingLoopDownDecodeKernel<<<dim3(8u, static_cast<unsigned int>(num_tokens)), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(scratch_gate_in),
        static_cast<const __nv_bfloat16*>(w_down),
        static_cast<__nv_bfloat16*>(scratch_gate));
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    InklingLoopUpMixDecodeKernel<<<dim3(36u, static_cast<unsigned int>(num_tokens)), 64, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(cur),
        static_cast<const __nv_bfloat16*>(msg),
        static_cast<const __nv_bfloat16*>(scratch_gate),
        static_cast<const __nv_bfloat16*>(w_gain_forget),
        static_cast<__nv_bfloat16*>(out));
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    InklingRmsNormInplaceKernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(out),
        out_norm_weight,
        hidden_size,
        eps);
    return CUDA_CALL(cudaGetLastError());
  }

  // Disallow BF16 split-K reduced-precision reduction on [T, 4608] @ [4608, 64] -> BF16.
  cublasMath_t prev_math = CUBLAS_DEFAULT_MATH;
  CUBLAS_RETURN_IF_ERROR(cublasGetMathMode(cublas, &prev_math));
  const cublasMath_t disallow_red =
      static_cast<cublasMath_t>(prev_math | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
  if (disallow_red != prev_math) {
    CUBLAS_RETURN_IF_ERROR(cublasSetMathMode(cublas, disallow_red));
  }
  auto restore_math = gsl::finally([&]() {
    if (disallow_red != prev_math) {
      ORT_IGNORE_RETURN_VALUE(CUBLAS_CALL(cublasSetMathMode(cublas, prev_math)));
    }
  });

  const float alpha = 1.0f;
  const float beta = 0.0f;
  // Row-major [T, 2*D] @ [2*D, rank] -> [T, rank]
  CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
      cublas, CUBLAS_OP_N, CUBLAS_OP_N,
      rank, num_tokens, 2 * hidden_size,
      &alpha,
      w_down, CUDA_R_16BF, rank,
      scratch_gate_in, CUDA_R_16BF, 2 * hidden_size,
      &beta,
      scratch_gate, CUDA_R_16BF, rank,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

  static onnxruntime::cuda::CudaPerDeviceFlag bf16_tc_upmix;
  const bool use_fused_tc_upmix =
      hidden_size == 2304 && rank == 64 &&
      bf16_tc_upmix.Get([](int device) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) return false;
        cudaFuncAttributes attrs{};
        if (cudaFuncGetAttributes(&attrs, InklingLoopUpMixGateNormPrefillTcKernel) != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          return false;
        }
        return major >= 8 && attrs.ptxVersion >= 80;
      });
  if (use_fused_tc_upmix) {
    const unsigned int upmix_blocks = static_cast<unsigned int>((num_tokens + 7) / 8);
    InklingLoopUpMixGateNormPrefillTcKernel<<<upmix_blocks, 288, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(cur),
        static_cast<const __nv_bfloat16*>(msg),
        static_cast<const __nv_bfloat16*>(scratch_gate),
        static_cast<const __nv_bfloat16*>(w_gain_forget),
        out_norm_weight,
        static_cast<__nv_bfloat16*>(out),
        num_tokens,
        eps);
    return CUDA_CALL(cudaGetLastError());
  }

  // Row-major [T, rank] @ [rank, 2*D] -> [T, 2*D] (FP32 output)
  CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
      cublas, CUBLAS_OP_N, CUBLAS_OP_N,
      2 * hidden_size, num_tokens, rank,
      &alpha,
      w_gain_forget, CUDA_R_16BF, 2 * hidden_size,
      scratch_gate, CUDA_R_16BF, rank,
      &beta,
      scratch_gf, CUDA_R_32F, 2 * hidden_size,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

  if (hidden_size == 2304 && (reinterpret_cast<uintptr_t>(scratch_gf) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_norm_weight) & 15u) == 0) {
    InklingLoopGateNorm2304Kernel<<<static_cast<unsigned int>(num_tokens), 288, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(cur),
        static_cast<const __nv_bfloat16*>(msg),
        scratch_gf,
        out_norm_weight,
        static_cast<__nv_bfloat16*>(out),
        eps);
  } else {
    InklingLoopGateNormKernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(cur),
        static_cast<const __nv_bfloat16*>(msg),
        scratch_gf,
        out_norm_weight,
        static_cast<__nv_bfloat16*>(out),
        hidden_size,
        eps);
  }
  return CUDA_CALL(cudaGetLastError());
}

size_t GetInklingMarkovHeadWorkspaceBytes(const InklingMarkovHeadParams& p) {
  size_t total = 0;
  total += Align256(SafeInt<size_t>(p.batch_size) * p.markov_rank * sizeof(float));
  total += Align256(SafeInt<size_t>(p.batch_size) * p.markov_rank * sizeof(float));
  total += Align256(SafeInt<size_t>(p.batch_size) * 3 * p.markov_rank * sizeof(float));
  total += Align256(SafeInt<size_t>(p.batch_size) * sizeof(int32_t));
  total += Align256(SafeInt<size_t>(p.batch_size) * kMarkovPartBlocks * p.top_k * sizeof(float));
  total += Align256(SafeInt<size_t>(p.batch_size) * kMarkovPartBlocks * p.top_k * sizeof(int32_t));
  return total;
}

Status LaunchInklingMarkovHeadCuda(
    cudaStream_t stream,
    const void* base_logits,
    const float* ctx_proj,
    const int64_t* input_ids,
    const void* markov_w1,
    const float* rnn_w_state_prev,
    const uint8_t* fold_weight,
    const float* fold_bias,
    const InklingMarkovHeadParams& p,
    void* workspace,
    int32_t* candidate_ids,
    float* scores) {
  uint8_t* ws = static_cast<uint8_t*>(workspace);
  float* d_state = reinterpret_cast<float*>(ws);
  const size_t st_bytes = Align256(SafeInt<size_t>(p.batch_size) * p.markov_rank * sizeof(float));
  ws += st_bytes;
  float* d_latent = reinterpret_cast<float*>(ws);
  ws += st_bytes;
  float* d_proj_sp = reinterpret_cast<float*>(ws);
  ws += Align256(SafeInt<size_t>(p.batch_size) * 3 * p.markov_rank * sizeof(float));
  int32_t* d_prev = reinterpret_cast<int32_t*>(ws);
  ws += Align256(SafeInt<size_t>(p.batch_size) * sizeof(int32_t));
  float* d_part_v = reinterpret_cast<float*>(ws);
  ws += Align256(SafeInt<size_t>(p.batch_size) * kMarkovPartBlocks * p.top_k * sizeof(float));
  int32_t* d_part_i = reinterpret_cast<int32_t*>(ws);

  const dim3 lin_grid(48u, static_cast<unsigned int>(p.batch_size));
  const dim3 s1_grid(kMarkovPartBlocks, static_cast<unsigned int>(p.batch_size));
  for (int step = 0; step < p.num_draft_tokens; ++step) {
    InklingMarkovRnnLinearKernel<<<lin_grid, 128, 0, stream>>>(
        d_state,
        input_ids,
        d_prev,
        static_cast<const __nv_bfloat16*>(markov_w1),
        rnn_w_state_prev,
        d_proj_sp,
        step,
        p.block_size,
        p.markov_w1_rows);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    InklingMarkovRnnGateKernel<<<static_cast<unsigned int>(p.batch_size), 256, 0, stream>>>(
        ctx_proj,
        d_proj_sp,
        d_state,
        d_latent,
        step,
        p.num_draft_tokens);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    if (p.fold_packed_type == gguf_quant::kGgmlTypeQ8_0) {
      InklingMarkovFoldTopKStage1Kernel<gguf_quant::kGgmlTypeQ8_0><<<s1_grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(base_logits),
          d_latent,
          fold_weight,
          fold_bias,
          p,
          step,
          d_part_v,
          d_part_i);
    } else {
      InklingMarkovFoldTopKStage1Kernel<gguf_quant::kGgmlTypeBF16><<<s1_grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(base_logits),
          d_latent,
          fold_weight,
          fold_bias,
          p,
          step,
          d_part_v,
          d_part_i);
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    InklingMarkovFoldTopKStage2Kernel<<<static_cast<unsigned int>(p.batch_size), 256, 0, stream>>>(
        d_part_v,
        d_part_i,
        p.vocab_map,
        d_prev,
        candidate_ids,
        scores,
        step,
        p.num_draft_tokens,
        p.top_k);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  }
  return Status::OK();
}

Status GetInklingBf16TcSupport(int device_id, bool& supported) {
  int previous_device = -1;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&previous_device));
  auto restore_device = gsl::finally([previous_device, device_id]() {
    if (previous_device != device_id) {
      ORT_IGNORE_RETURN_VALUE(CUDA_CALL(cudaSetDevice(previous_device)));
    }
  });
  if (previous_device != device_id) {
    CUDA_RETURN_IF_ERROR(cudaSetDevice(device_id));
  }
  cudaFuncAttributes attributes{};
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, InklingAttnProjTcKernel));
  supported = attributes.ptxVersion >= 80;
  return Status::OK();
}

size_t GetInklingAttnProjWorkspaceBytes(const InklingAttnProjParams& p, bool same_qkv) {
  (void)same_qkv;
  if (p.bf16_tc_supported && p.num_tokens <= 8) return 0;
  // L2-resident tile dequantization writes directly into destination tensors without a packed y_buf.
  const int max_w_rows = std::max({p.n_q, 2 * p.n_kv, p.n_r, p.n_gate, p.n_sink});
  return Align256(SafeInt<size_t>(max_w_rows) * p.k * sizeof(__nv_bfloat16));
}

Status LaunchInklingAttnProjCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    const void* in_q,
    const void* in_k,
    const void* in_v,
    const uint8_t* wq,
    const uint8_t* wk,
    const uint8_t* wv,
    const uint8_t* wr,
    const uint8_t* wgate,
    const uint8_t* wsink,
    const void* k_conv_proj,
    const void* v_conv_proj,
    const InklingAttnProjParams& p,
    void* workspace,
    void* q_raw,
    void* kv_cat,
    void* r_raw,
    void* gate_raw,
    void* sink_raw,
    void* kvd_3d) {
  if (p.bf16_tc_supported && p.num_tokens <= 8) {
    const int total_tiles = ((p.n_q + 15) >> 4) + 2 * ((p.n_kv + 15) >> 4) + ((p.n_r + 15) >> 4) +
                            ((p.n_gate + 15) >> 4) + ((p.n_sink + 15) >> 4) + (p.has_dyn_conv ? 4 : 0);
    const unsigned int grid = static_cast<unsigned int>(total_tiles);
    InklingAttnProjTcKernel<<<grid, 192, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_q),
        static_cast<const __nv_bfloat16*>(in_k),
        static_cast<const __nv_bfloat16*>(in_v),
        wq, wk, wv, wr, wgate, wsink,
        static_cast<const __nv_bfloat16*>(k_conv_proj),
        static_cast<const __nv_bfloat16*>(v_conv_proj),
        p,
        static_cast<__nv_bfloat16*>(q_raw),
        static_cast<__nv_bfloat16*>(kv_cat),
        static_cast<__nv_bfloat16*>(r_raw),
        static_cast<__nv_bfloat16*>(gate_raw),
        static_cast<__nv_bfloat16*>(sink_raw),
        static_cast<__nv_bfloat16*>(kvd_3d));
    return CUDA_CALL(cudaGetLastError());
  }

  // L2-resident prefill dequant + direct Tensor-Core cuBLAS GEMMs (zero y_buf, zero Unpack kernel, <=14.2 MB w_buf).
  __nv_bfloat16* w_buf = static_cast<__nv_bfloat16*>(workspace);
  const unsigned int k_grid = static_cast<unsigned int>(((p.k / 32) + 63) / 64);
  auto deq = [&](const uint8_t* src, int64_t rb, int gtype, int rows, __nv_bfloat16* dst) {
    const unsigned int row_blocks = static_cast<unsigned int>((rows + 7) / 8);
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(src) | static_cast<uintptr_t>(rb);
    if (gtype == gguf_quant::kGgmlTypeQ6_K && (p.k & 127) == 0) {
      if ((align_mask & 3u) == 0) {
        InklingFastDequantRowsBf16Kernel<gguf_quant::kGgmlTypeQ6_K, true><<<row_blocks, 256, 0, stream>>>(
            src, rb, rows, p.k, dst);
      } else {
        InklingFastDequantRowsBf16Kernel<gguf_quant::kGgmlTypeQ6_K, false><<<row_blocks, 256, 0, stream>>>(
            src, rb, rows, p.k, dst);
      }
      return;
    }
    if (gtype == gguf_quant::kGgmlTypeQ8_0 && (p.k & 31) == 0 && (align_mask & 15u) == 0) {
      InklingFastDequantRowsBf16Kernel<gguf_quant::kGgmlTypeQ8_0, true><<<row_blocks, 256, 0, stream>>>(
          src, rb, rows, p.k, dst);
      return;
    }
    if (gtype == gguf_quant::kGgmlTypeQ5_K && (p.k & 31) == 0) {
      if ((align_mask & 15u) == 0) {
        InklingFastDequantRowsBf16Kernel<gguf_quant::kGgmlTypeQ5_K, true><<<row_blocks, 256, 0, stream>>>(
            src, rb, rows, p.k, dst);
      } else {
        InklingFastDequantRowsBf16Kernel<gguf_quant::kGgmlTypeQ5_K, false><<<row_blocks, 256, 0, stream>>>(
            src, rb, rows, p.k, dst);
      }
      return;
    }
    if (gtype == gguf_quant::kGgmlTypeNVFP4 && (p.k & 31) == 0) {
      if ((align_mask & 3u) == 0) {
        InklingFastDequantRowsBf16Kernel<gguf_quant::kGgmlTypeNVFP4, true><<<row_blocks, 256, 0, stream>>>(
            src, rb, rows, p.k, dst);
      } else {
        InklingFastDequantRowsBf16Kernel<gguf_quant::kGgmlTypeNVFP4, false><<<row_blocks, 256, 0, stream>>>(
            src, rb, rows, p.k, dst);
      }
      return;
    }
    InklingDequantRowsBf16Kernel<<<dim3(static_cast<unsigned int>(rows), k_grid), 256, 0, stream>>>(
        src, rb, gtype, rows, p.k, dst);
  };

  cublasMath_t prev_math = CUBLAS_DEFAULT_MATH;
  CUBLAS_RETURN_IF_ERROR(cublasGetMathMode(cublas, &prev_math));
  const auto disallow_red = static_cast<cublasMath_t>(prev_math | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
  if (disallow_red != prev_math) {
    CUBLAS_RETURN_IF_ERROR(cublasSetMathMode(cublas, disallow_red));
  }
  auto restore = gsl::finally([cublas, prev_math, disallow_red]() {
    if (disallow_red != prev_math) {
      ORT_IGNORE_RETURN_VALUE(CUBLAS_CALL(cublasSetMathMode(cublas, prev_math)));
    }
  });

  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto run_proj = [&](const uint8_t* w_src, int64_t rb, int gtype, int rows, const void* act, void* out_dst, int ldc) -> Status {
    if (gtype == gguf_quant::kGgmlTypeBF16 && rb == static_cast<int64_t>(p.k) * static_cast<int64_t>(sizeof(__nv_bfloat16))) {
      CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          rows, p.num_tokens, p.k,
          &alpha,
          w_src, CUDA_R_16BF, p.k,
          act, CUDA_R_16BF, p.k,
          &beta,
          out_dst, CUDA_R_16BF, ldc,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      return Status::OK();
    }
    deq(w_src, rb, gtype, rows, w_buf);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        rows, p.num_tokens, p.k,
        &alpha,
        w_buf, CUDA_R_16BF, p.k,
        act, CUDA_R_16BF, p.k,
        &beta,
        out_dst, CUDA_R_16BF, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return Status::OK();
  };

  ORT_RETURN_IF_ERROR(run_proj(wq, p.rb_q, p.wq_type, p.n_q, in_q, q_raw, p.n_q));
  ORT_RETURN_IF_ERROR(run_proj(wgate, p.rb_gate, p.wgate_type, p.n_gate, in_q, gate_raw, p.n_gate));
  ORT_RETURN_IF_ERROR(run_proj(wr, p.rb_r, p.wr_type, p.n_r, in_q, r_raw, p.n_r));
  ORT_RETURN_IF_ERROR(run_proj(wsink, p.rb_sink, p.wsink_type, p.n_sink, in_q, sink_raw, p.n_sink));

  deq(wk, p.rb_k, p.wk_type, p.n_kv, w_buf);
  deq(wv, p.rb_v, p.wv_type, p.n_kv, w_buf + static_cast<int64_t>(p.n_kv) * p.k);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  if (in_k == in_v) {
    CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        2 * p.n_kv, p.num_tokens, p.k,
        &alpha,
        w_buf, CUDA_R_16BF, p.k,
        in_k, CUDA_R_16BF, p.k,
        &beta,
        kv_cat, CUDA_R_16BF, 2 * p.n_kv,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  } else {
    auto* kv_bf = static_cast<__nv_bfloat16*>(kv_cat);
    CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        p.n_kv, p.num_tokens, p.k,
        &alpha,
        w_buf, CUDA_R_16BF, p.k,
        in_k, CUDA_R_16BF, p.k,
        &beta,
        kv_bf, CUDA_R_16BF, 2 * p.n_kv,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        p.n_kv, p.num_tokens, p.k,
        &alpha,
        w_buf + static_cast<int64_t>(p.n_kv) * p.k, CUDA_R_16BF, p.k,
        in_v, CUDA_R_16BF, p.k,
        &beta,
        kv_bf + p.n_kv, CUDA_R_16BF, 2 * p.n_kv,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }

  if (p.has_dyn_conv) {
    auto* kvd_bf = static_cast<__nv_bfloat16*>(kvd_3d);
    CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        32, p.num_tokens, p.k,
        &alpha,
        k_conv_proj, CUDA_R_16BF, p.k,
        in_k, CUDA_R_16BF, p.k,
        &beta,
        kvd_bf, CUDA_R_16BF, 64,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        32, p.num_tokens, p.k,
        &alpha,
        v_conv_proj, CUDA_R_16BF, p.k,
        in_v, CUDA_R_16BF, p.k,
        &beta,
        kvd_bf + 32, CUDA_R_16BF, 64,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#endif  // DISABLE_CONTRIB_OPS
