// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/wide_residual_norm_impl.h"

#include <algorithm>
#include <limits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float4 Load4(const float* p) { return *reinterpret_cast<const float4*>(p); }

__device__ __forceinline__ float4 Load4(const half* p) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 Load4(const __nv_bfloat16* p) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void Store4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }

__device__ __forceinline__ void Store4(half* p, float4 v) {
  const half2 a = __floats2half2_rn(v.x, v.y);
  const half2 b = __floats2half2_rn(v.z, v.w);
  uint2 raw;
  raw.x = *reinterpret_cast<const unsigned int*>(&a);
  raw.y = *reinterpret_cast<const unsigned int*>(&b);
  *reinterpret_cast<uint2*>(p) = raw;
}

__device__ __forceinline__ void Store4(__nv_bfloat16* p, float4 v) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
  uint2 raw;
  raw.x = *reinterpret_cast<const unsigned int*>(&a);
  raw.y = *reinterpret_cast<const unsigned int*>(&b);
  *reinterpret_cast<uint2*>(p) = raw;
}

__device__ __forceinline__ float4 LoadUpdate4(const void* p, int dtype, int64_t offset) {
  if (dtype == 1) return Load4(static_cast<const float*>(p) + offset);
  if (dtype == 2) return Load4(static_cast<const half*>(p) + offset);
  return Load4(static_cast<const __nv_bfloat16*>(p) + offset);
}

__device__ __forceinline__ float WarpSum(float x) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
  return x;
}

// One CTA per row. streams and streams_out may alias (in-place update): every element is read and written by the
// same thread.
template <typename T, int C, int R, int kMaxVec>
__global__ __launch_bounds__(kThreads) void WideResidualNormKernel(
    const float* streams, const float* __restrict__ read_weights, const T* __restrict__ norm_weights,
    const void* __restrict__ update, const void* __restrict__ update1, int update_dtype,
    const float* __restrict__ retain,
    const float* __restrict__ write, float* streams_out, T* __restrict__ output0, T* __restrict__ output1,
    int hidden, float epsilon) {
  const int64_t row = blockIdx.x;
  const int vecs = hidden >> 2;
  const float* s_row = streams + row * C * hidden;
  float* o_row = streams_out != nullptr ? streams_out + row * C * hidden : nullptr;

  float rw[R][C];
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c < C; ++c) rw[r][c] = __ldg(read_weights + r * C + c);
  }
  float rt[C], wr[C];
#pragma unroll
  for (int c = 0; c < C; ++c) {
    rt[c] = update_dtype != 0 ? __ldg(retain + c) : 1.0f;
    wr[c] = update_dtype != 0 ? __ldg(write + c) : 0.0f;
  }
  // The norm weights do not depend on the reduction: load them first so that their latency overlaps it.
  float4 nw[R][kMaxVec];
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int v = 0; v < kMaxVec; ++v) {
      const int i = static_cast<int>(threadIdx.x) + v * kThreads;
      nw[r][v] = i < vecs ? Load4(norm_weights + r * hidden + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }

  float4 z[R][kMaxVec];
  float ss[R];
#pragma unroll
  for (int r = 0; r < R; ++r) ss[r] = 0.0f;

#pragma unroll
  for (int v = 0; v < kMaxVec; ++v) {
    const int i = static_cast<int>(threadIdx.x) + v * kThreads;
    if (i < vecs) {
      float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
      if (update_dtype != 0) {
        u = LoadUpdate4(update, update_dtype, row * hidden + 4 * i);
        if (update1 != nullptr) {
          const float4 u1 = LoadUpdate4(update1, update_dtype, row * hidden + 4 * i);
          u.x += u1.x;
          u.y += u1.y;
          u.z += u1.z;
          u.w += u1.w;
        }
      }
      float4 s[C];
#pragma unroll
      for (int c = 0; c < C; ++c) {
        s[c] = Load4(s_row + c * hidden + 4 * i);
        if (update_dtype != 0) {
          s[c].x = rt[c] * s[c].x + wr[c] * u.x;
          s[c].y = rt[c] * s[c].y + wr[c] * u.y;
          s[c].z = rt[c] * s[c].z + wr[c] * u.z;
          s[c].w = rt[c] * s[c].w + wr[c] * u.w;
        }
        if (o_row != nullptr) Store4(o_row + c * hidden + 4 * i, s[c]);
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < C; ++c) {
          a.x += rw[r][c] * s[c].x;
          a.y += rw[r][c] * s[c].y;
          a.z += rw[r][c] * s[c].z;
          a.w += rw[r][c] * s[c].w;
        }
        z[r][v] = a;
        ss[r] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
      }
    }
  }

  __shared__ float partial[R][kThreads / 32];
  __shared__ float total[R];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float x = WarpSum(ss[r]);
    if (lane == 0) partial[r][warp] = x;
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float x = WarpSum(lane < kThreads / 32 ? partial[r][lane] : 0.0f);
      if (lane == 0) total[r] = x;
    }
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float inv = rsqrtf(total[r] / static_cast<float>(hidden) + epsilon);
    T* out = (r == 0 ? output0 : output1) + row * hidden;
#pragma unroll
    for (int v = 0; v < kMaxVec; ++v) {
      const int i = static_cast<int>(threadIdx.x) + v * kThreads;
      if (i < vecs) {
        const float4 w = nw[r][v];
        const float4 a = z[r][v];
        Store4(out + 4 * i, make_float4(a.x * inv * w.x, a.y * inv * w.y, a.z * inv * w.z, a.w * inv * w.w));
      }
    }
  }
}

template <typename T, int C, int R>
Status DispatchVec(cudaStream_t stream, int vecs, int rows, const float* streams, const float* read_weights,
                   const T* norm_weights, const void* update, const void* update1, int update_dtype,
                   const float* retain, const float* write, float* streams_out, T* output0, T* output1, int hidden,
                   float epsilon) {
  const int per_thread = (vecs + kThreads - 1) / kThreads;
#define WRN_LAUNCH(V)                                                                                          \
  WideResidualNormKernel<T, C, R, V><<<rows, kThreads, 0, stream>>>(                                           \
      streams, read_weights, norm_weights, update, update1, update_dtype, retain, write, streams_out, output0, \
      output1, hidden, epsilon)
  if (per_thread <= 1) {
    WRN_LAUNCH(1);
  } else if (per_thread <= 2) {
    WRN_LAUNCH(2);
  } else if (per_thread <= 4) {
    WRN_LAUNCH(4);
  } else if (per_thread <= 8) {
    WRN_LAUNCH(8);
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "WideResidualNorm: hidden size too large.");
  }
#undef WRN_LAUNCH
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
__global__ void SquaredReluKernel(const T* __restrict__ input, T* __restrict__ output, int64_t vec_count,
                                  float clamp) {
  const float inv_clamp = clamp > 0.0f ? 1.0f / clamp : 0.0f;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < vec_count;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float4 x = Load4(input + 4 * i);
    float* e = reinterpret_cast<float*>(&x);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float t = clamp > 0.0f ? clamp * tanhf(e[j] * inv_clamp) : e[j];
      t = fmaxf(t, 0.0f);
      e[j] = t * t;
    }
    Store4(output + 4 * i, x);
  }
}

template <typename T>
__global__ void SquaredReluScalarKernel(const T* __restrict__ input, T* __restrict__ output, int64_t count,
                                        float clamp) {
  const float inv_clamp = clamp > 0.0f ? 1.0f / clamp : 0.0f;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < count;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float v = static_cast<float>(input[i]);
    float t = clamp > 0.0f ? clamp * tanhf(v * inv_clamp) : v;
    t = fmaxf(t, 0.0f);
    output[i] = static_cast<T>(t * t);
  }
}

__device__ __forceinline__ float ToFloat(float v) { return v; }
__device__ __forceinline__ float ToFloat(half v) { return __half2float(v); }
__device__ __forceinline__ float ToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T>
__device__ __forceinline__ T FromFloat(float v);
template <>
__device__ __forceinline__ float FromFloat<float>(float v) { return v; }
template <>
__device__ __forceinline__ half FromFloat<half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 FromFloat<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// One warp per group; lane l owns elements [l * kPerLane, (l + 1) * kPerLane) of the group.
template <typename T, int kPerLane>
__global__ void GatedGroupRMSNormKernel(const T* __restrict__ input, const T* __restrict__ gate,
                                        const T* __restrict__ scale, T* __restrict__ output, int64_t num_groups,
                                        int groups_per_row, float epsilon) {
  constexpr int kGroup = kPerLane * 32;
  const int lane = threadIdx.x & 31;
  const int64_t group = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (group >= num_groups) return;
  const int64_t base = group * kGroup + lane * kPerLane;
  const int col = static_cast<int>(group % groups_per_row) * kGroup + lane * kPerLane;
  float t[kPerLane];
  float sum_sq = 0.0f;
#pragma unroll
  for (int e = 0; e < kPerLane; ++e) {
    const float x = ToFloat(input[base + e]);
    const float z = ToFloat(gate[base + e]);
    t[e] = x * (z / (1.0f + expf(-z)));
    sum_sq += t[e] * t[e];
  }
  sum_sq = WarpSum(sum_sq);
  const float inv = rsqrtf(sum_sq / static_cast<float>(kGroup) + epsilon);
#pragma unroll
  for (int e = 0; e < kPerLane; ++e) {
    output[base + e] = FromFloat<T>(t[e] * inv * ToFloat(scale[col + e]));
  }
}

}  // namespace

template <typename T>
Status LaunchWideResidualNorm(cudaStream_t stream, const float* streams, const float* read_weights,
                              const T* norm_weights, const void* update, const void* update1, int update_dtype,
                              const float* retain, const float* write, float* streams_out, T* output0, T* output1,
                              int rows, int num_streams, int hidden, int num_reads, float epsilon) {
  if (rows == 0) return Status::OK();
  const int vecs = hidden / 4;
#define WRN_DISPATCH(C, R)                                                                                            \
  return DispatchVec<T, C, R>(stream, vecs, rows, streams, read_weights, norm_weights, update, update1, update_dtype, \
                              retain, write, streams_out, output0, output1, hidden, epsilon)
  if (num_reads == 1) {
    if (num_streams == 1) WRN_DISPATCH(1, 1);
    if (num_streams == 2) WRN_DISPATCH(2, 1);
    if (num_streams == 3) WRN_DISPATCH(3, 1);
    if (num_streams == 4) WRN_DISPATCH(4, 1);
  } else if (num_reads == 2) {
    if (num_streams == 1) WRN_DISPATCH(1, 2);
    if (num_streams == 2) WRN_DISPATCH(2, 2);
    if (num_streams == 3) WRN_DISPATCH(3, 2);
    if (num_streams == 4) WRN_DISPATCH(4, 2);
  }
#undef WRN_DISPATCH
  return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                         "WideResidualNorm supports 1 to 4 streams and 1 or 2 reads.");
}

template <typename T>
Status LaunchSquaredRelu(cudaStream_t stream, const T* input, T* output, int64_t count, float clamp) {
  if (count == 0) return Status::OK();
  constexpr int threads = 256;
  if (count % 4 == 0) {
    const int64_t vecs = count / 4;
    const int blocks = static_cast<int>(std::min<int64_t>((vecs + threads - 1) / threads, 65535));
    SquaredReluKernel<T><<<blocks, threads, 0, stream>>>(input, output, vecs, clamp);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((count + threads - 1) / threads, 65535));
    SquaredReluScalarKernel<T><<<blocks, threads, 0, stream>>>(input, output, count, clamp);
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status LaunchGatedGroupRMSNorm(cudaStream_t stream, const T* input, const T* gate, const T* scale, T* output,
                               int64_t rows, int width, int group_size, float epsilon) {
  if (rows == 0) return Status::OK();
  const int groups_per_row = width / group_size;
  const int64_t num_groups = rows * groups_per_row;
  constexpr int kWarps = 8;
  const int64_t blocks = (num_groups + kWarps - 1) / kWarps;
  ORT_RETURN_IF_NOT(blocks <= std::numeric_limits<int>::max(), "GatedGroupRMSNorm: too many groups.");
#define GGRN_LAUNCH(PER_LANE)                                                                 \
  GatedGroupRMSNormKernel<T, PER_LANE><<<static_cast<int>(blocks), kWarps * 32, 0, stream>>>( \
      input, gate, scale, output, num_groups, groups_per_row, epsilon)
  switch (group_size) {
    case 32:
      GGRN_LAUNCH(1);
      break;
    case 64:
      GGRN_LAUNCH(2);
      break;
    case 96:
      GGRN_LAUNCH(3);
      break;
    case 128:
      GGRN_LAUNCH(4);
      break;
    case 160:
      GGRN_LAUNCH(5);
      break;
    case 192:
      GGRN_LAUNCH(6);
      break;
    case 224:
      GGRN_LAUNCH(7);
      break;
    case 256:
      GGRN_LAUNCH(8);
      break;
    default:
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "GatedGroupRMSNorm: group_size must be a multiple of 32 in [32, 256].");
  }
#undef GGRN_LAUNCH
  return CUDA_CALL(cudaGetLastError());
}

#define INSTANTIATE(T)                                                                                          \
  template Status LaunchWideResidualNorm<T>(cudaStream_t, const float*, const float*, const T*, const void*,    \
                                            const void*, int, const float*, const float*, float*, T*, T*, int,  \
                                            int, int, int, float);                                              \
  template Status LaunchSquaredRelu<T>(cudaStream_t, const T*, T*, int64_t, float);                             \
  template Status LaunchGatedGroupRMSNorm<T>(cudaStream_t, const T*, const T*, const T*, T*, int64_t, int, int, \
                                             float);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(__nv_bfloat16)

#undef INSTANTIATE

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
