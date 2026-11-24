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

// Decode fast path for InklingLoopControl (num_tokens <= 8, hidden_size == 2304, rank == 64):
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

__global__ __launch_bounds__(1) void InklingMarkovInitKernel(
    const int64_t* __restrict__ input_ids,
    int32_t* __restrict__ prev_tok,
    int batch_size,
    int block_size,
    int markov_w1_rows) {
  for (int b = 0; b < batch_size; ++b) {
    int64_t id = input_ids[static_cast<int64_t>(b) * block_size];
    if (id < 0 || id >= markov_w1_rows) id = 0;
    prev_tok[b] = static_cast<int32_t>(id);
  }
}

// Parallel 48-CTA coalesced warp-row GEMV: [B, 512] @ [768, 512]^T -> [B, 768]
// Grid: (48, batch_size), Block: 128 (4 warps, 4 rows per warp = 16 rows per CTA).
__global__ __launch_bounds__(128) void InklingMarkovRnnLinearKernel(
    const float* __restrict__ state,
    const int32_t* __restrict__ prev_tok,
    const __nv_bfloat16* __restrict__ markov_w1,
    const float* __restrict__ rnn_w_sp,
    float* __restrict__ proj_out,
    int markov_w1_rows) {
  constexpr int R = 256;
  const int cta_row_base = static_cast<int>(blockIdx.x) * 16;
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;  // 0..31

  __shared__ float s_in[2 * R];
  int32_t prev = __ldg(prev_tok + b);
  if (prev < 0 || prev >= markov_w1_rows) prev = 0;

  for (int idx = tid; idx < R; idx += 128) {
    s_in[idx] = __ldg(state + b * R + idx);
    s_in[R + idx] = __bfloat162float(__ldg(markov_w1 + static_cast<int64_t>(prev) * R + idx));
  }
  __syncthreads();

  const int row0 = cta_row_base + warp * 4;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int col4 = lane; col4 < (2 * R) / 4; col4 += 32) {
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

  const float st_v = state[b * R + tid];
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
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        dot += (d * static_cast<float>(static_cast<int8_t>((q0 >> (8 * j)) & 0xFFu))) * lat8[j];
        dot += (d * static_cast<float>(static_cast<int8_t>((q1 >> (8 * j)) & 0xFFu))) * lat8[j + 4];
      }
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
      const float x = RoundBf16(base_l + bias_l);
      s_cand_v[idx] = p.softcap * tanhf(x / p.softcap);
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
        out_v[k] = fv;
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
        dst_ids[k] = safe_i;
        s_top_v[k] = fv;
        if (k == 0) prev_tok[b] = safe_i;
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
// 256 threads (8 warps): 1 16-row tile per CTA x KW=8 K-split warps per tile (grid = 538 SWA / 542 Full).
__global__ __launch_bounds__(256) void InklingAttnProjTcKernel(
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
      const int full_h128 = (num_h128 / 8) * 8;
      for (int h128 = k_split; h128 < full_h128; h128 += 8) {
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
      for (int sb = (full_h128 << 2) + k_split; sb < (p.k >> 5); sb += 8) {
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
      const int full_pairs = (num_pairs / 8) * 8;
      for (int pair_idx = k_split; pair_idx < full_pairs; pair_idx += 8) {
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
      for (int sb = (full_pairs << 1) + k_split; sb < (p.k >> 5); sb += 8) {
        const __nv_bfloat16* xp = x_row + sb * 32 + t * 8;
        const uint4 b_vec = tok_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(xp)) : gguf_cuda::LoadU4Dev(xp))
                                      : make_uint4(0u, 0u, 0u, 0u);
        float w_lo[8] = {}, w_hi[8] = {};
        if (valid_lo) gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ8_0>(ptr_lo, sb, t, w_lo);
        if (valid_hi) gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ8_0>(ptr_hi, sb, t, w_hi);
        const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
        const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
        gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    } else if (w_type == gguf_quant::kGgmlTypeBF16) {
      const int num_sb32 = p.k >> 5;  // 72 -> 9 per warp!
      const __nv_bfloat16* bf_lo = reinterpret_cast<const __nv_bfloat16*>(ptr_lo);
      const __nv_bfloat16* bf_hi = reinterpret_cast<const __nv_bfloat16*>(ptr_hi);
      for (int sb = k_split; sb < num_sb32; sb += 8) {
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
      const int num_sb32 = p.k >> 5;  // 72 -> 9 per warp!
      for (int sb = k_split; sb < num_sb32; sb += 8) {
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

  __shared__ float s_red[8][16][8];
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
      for (int w = 0; w < 8; ++w) sum += s_red[w][ch][m];
      dst_base[static_cast<int64_t>(m) * dst_stride + out_col] = __float2bfloat16_rn(sum);
    }
  }
}

// Fast GPU GGUF row dequantizer -> BF16 [num_rows, K] for prefill cuBLAS GEMMs!
// Grid: (num_rows, (K / 32 + 7) / 8), Block: 256 (8 warps, 1 sb32 per warp).
__global__ __launch_bounds__(256) void InklingDequantRowsBf16Kernel(
    const uint8_t* __restrict__ src_u8,
    int64_t row_bytes,
    int ggml_type,
    int num_rows,
    int k,
    __nv_bfloat16* __restrict__ dst_bf16) {
  const int row = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sb32 = static_cast<int>(blockIdx.y) * 8 + warp;
  if (row >= num_rows || sb32 * 32 >= k) return;

  if ((lane & 7) == 0) {
    const int l = lane >> 3;  // 0..3
    float vals[8];
    DecodeInklingProjSubBlock8(src_u8 + static_cast<int64_t>(row) * row_bytes, ggml_type, sb32, l, vals);
    uint4 packed = gguf_cuda::PackFloat8ToBf16x2(vals);
    *reinterpret_cast<uint4*>(dst_bf16 + static_cast<int64_t>(row) * k + sb32 * 32 + l * 8) = packed;
  }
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
  const int64_t total_u4 = static_cast<int64_t>(num_tokens) * u4_per_row;

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int tok = static_cast<int>(idx / u4_per_row);
    const int col = static_cast<int>(idx % u4_per_row) << 3;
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
    void* out,
    int num_tokens,
    int hidden_size,
    int rank,
    float eps) {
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

  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemsetAsync(d_state, 0, st_bytes, stream)));
  InklingMarkovInitKernel<<<1, 1, 0, stream>>>(
      input_ids, d_prev, p.batch_size, p.block_size, p.markov_w1_rows);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  const dim3 lin_grid(48u, static_cast<unsigned int>(p.batch_size));
  const dim3 s1_grid(kMarkovPartBlocks, static_cast<unsigned int>(p.batch_size));
  for (int step = 0; step < p.num_draft_tokens; ++step) {
    InklingMarkovRnnLinearKernel<<<lin_grid, 128, 0, stream>>>(
        d_state,
        d_prev,
        static_cast<const __nv_bfloat16*>(markov_w1),
        rnn_w_state_prev,
        d_proj_sp,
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
  if (p.bf16_tc_supported && p.num_tokens <= 8) return 0;
  const int cols = p.n_q + (same_qkv ? 2 * p.n_kv : 0) + p.n_r + p.n_gate + p.n_sink +
                   ((same_qkv && p.has_dyn_conv) ? 64 : 0);
  const int max_w_rows = std::max(cols, 2 * p.n_kv);
  const size_t w_bytes = Align256(SafeInt<size_t>(max_w_rows) * p.k * sizeof(__nv_bfloat16));
  const size_t y_bytes = Align256(SafeInt<size_t>(p.num_tokens) * cols * sizeof(__nv_bfloat16));
  return w_bytes + y_bytes;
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
    InklingAttnProjTcKernel<<<grid, 256, 0, stream>>>(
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

  // Prefill batched dequant + Tensor-Core cuBLAS GEMM
  const bool same_qkv = (in_q == in_k) && (in_q == in_v);
  const bool pack_kvd = same_qkv && p.has_dyn_conv;
  const int cols = p.n_q + (same_qkv ? 2 * p.n_kv : 0) + p.n_r + p.n_gate + p.n_sink + (pack_kvd ? 64 : 0);
  const int max_w_rows = std::max(cols, 2 * p.n_kv);
  uint8_t* ws = static_cast<uint8_t*>(workspace);
  __nv_bfloat16* w_buf = reinterpret_cast<__nv_bfloat16*>(ws);
  ws += Align256(SafeInt<size_t>(max_w_rows) * p.k * sizeof(__nv_bfloat16));
  __nv_bfloat16* y_buf = reinterpret_cast<__nv_bfloat16*>(ws);

  const unsigned int k_grid = static_cast<unsigned int>(((p.k / 32) + 7) / 8);
  auto deq = [&](const uint8_t* src, int64_t rb, int gtype, int rows, int dst_row_off) {
    InklingDequantRowsBf16Kernel<<<dim3(static_cast<unsigned int>(rows), k_grid), 256, 0, stream>>>(
        src, rb, gtype, rows, p.k, w_buf + static_cast<int64_t>(dst_row_off) * p.k);
  };

  int cur_off = 0;
  deq(wq, p.rb_q, p.wq_type, p.n_q, cur_off);
  cur_off += p.n_q;
  if (same_qkv) {
    deq(wk, p.rb_k, p.wk_type, p.n_kv, cur_off);
    cur_off += p.n_kv;
    deq(wv, p.rb_v, p.wv_type, p.n_kv, cur_off);
    cur_off += p.n_kv;
  }
  deq(wr, p.rb_r, p.wr_type, p.n_r, cur_off);
  cur_off += p.n_r;
  deq(wgate, p.rb_gate, p.wgate_type, p.n_gate, cur_off);
  cur_off += p.n_gate;
  deq(wsink, p.rb_sink, p.wsink_type, p.n_sink, cur_off);
  cur_off += p.n_sink;
  if (pack_kvd) {
    const size_t conv_bytes = SafeInt<size_t>(32) * p.k * sizeof(__nv_bfloat16);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
        w_buf + static_cast<int64_t>(cur_off) * p.k, k_conv_proj, conv_bytes, cudaMemcpyDeviceToDevice, stream)));
    cur_off += 32;
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemcpyAsync(
        w_buf + static_cast<int64_t>(cur_off) * p.k, v_conv_proj, conv_bytes, cudaMemcpyDeviceToDevice, stream)));
    cur_off += 32;
  }
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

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
  // Row-major [T, K] @ w_buf^T [K, cols] -> y_buf [T, cols]
  CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N,
      cols, p.num_tokens, p.k,
      &alpha,
      w_buf, CUDA_R_16BF, p.k,
      in_q, CUDA_R_16BF, p.k,
      &beta,
      y_buf, CUDA_R_16BF, cols,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

  const int64_t total_u4 = static_cast<int64_t>(p.num_tokens) * (cols >> 3);
  const unsigned int unpack_grid = static_cast<unsigned int>(std::min<int64_t>(4096, (total_u4 + 255) / 256));
  InklingUnpackAttnProjKernel<<<unpack_grid, 256, 0, stream>>>(
      y_buf,
      static_cast<__nv_bfloat16*>(q_raw),
      static_cast<__nv_bfloat16*>(kv_cat),
      static_cast<__nv_bfloat16*>(r_raw),
      static_cast<__nv_bfloat16*>(gate_raw),
      static_cast<__nv_bfloat16*>(sink_raw),
      static_cast<__nv_bfloat16*>(kvd_3d),
      p.num_tokens,
      p.n_q, p.n_kv, p.n_r, p.n_gate, p.n_sink,
      same_qkv, pack_kvd);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  if (!same_qkv) {
    deq(wk, p.rb_k, p.wk_type, p.n_kv, 0);
    deq(wv, p.rb_v, p.wv_type, p.n_kv, p.n_kv);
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
  }
  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#endif  // DISABLE_CONTRIB_OPS
