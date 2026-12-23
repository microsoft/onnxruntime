// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/sandwich_norm_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <limits>

#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cu_inc/cub.cuh"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime::contrib::cuda {
namespace {

// One block per row. Every thread keeps its VPT vectors of ILP elements in registers through the three phases:
// the post-norm statistic of `update`, the rounded residual sum, and the pre-norm of that sum. The rounding points
// (post-norm output, residual sum, final output) mirror a reference that stores activations in T and normalizes
// in float.
template <typename T, int ILP, int VPT, int kThreads>
__global__ void __launch_bounds__(kThreads) SandwichNormKernel(const T* __restrict__ residual,
                                                               const T* __restrict__ update,
                                                               const float* __restrict__ scale,
                                                               const float* __restrict__ post_scale,
                                                               T* __restrict__ output,
                                                               T* __restrict__ residual_out, int hidden,
                                                               float epsilon, float post_epsilon) {
  using VecT = onnxruntime::cuda::aligned_vector<T, ILP>;
  using BlockReduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float inv_post;
  __shared__ float inv_pre;

  const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
  const int vecs = hidden / ILP;
  // Issue every global load (residual, update and both scale vectors) before the first reduction, so that their DRAM
  // round trips overlap instead of serializing behind the block reductions; at decode a call is latency bound.
  VecT res[VPT];
  VecT upd[VPT];
  float sc[VPT][ILP];
  float ps[VPT][ILP];
  // The scales are read before waiting for the producer of residual / update: the launcher uses programmatic
  // dependent launch only when they are initializers.
#pragma unroll
  for (int v = 0; v < VPT; ++v) {
    const int idx = threadIdx.x + v * kThreads;
    if (idx < vecs) {
#pragma unroll
      for (int i = 0; i < ILP; ++i) {
        if constexpr (ILP % 4 == 0) {
          if (i % 4 == 0) {
            const float4 s4 = *reinterpret_cast<const float4*>(scale + idx * ILP + i);
            sc[v][i] = s4.x, sc[v][i + 1] = s4.y, sc[v][i + 2] = s4.z, sc[v][i + 3] = s4.w;
            if (post_scale != nullptr) {
              const float4 p4 = *reinterpret_cast<const float4*>(post_scale + idx * ILP + i);
              ps[v][i] = p4.x, ps[v][i + 1] = p4.y, ps[v][i + 2] = p4.z, ps[v][i + 3] = p4.w;
            } else {
              ps[v][i] = ps[v][i + 1] = ps[v][i + 2] = ps[v][i + 3] = 0.0f;
            }
          }
        } else {
          sc[v][i] = scale[idx * ILP + i];
          ps[v][i] = post_scale != nullptr ? post_scale[idx * ILP + i] : 0.0f;
        }
      }
    }
  }
  onnxruntime::cuda::PdlWait();
#pragma unroll
  for (int v = 0; v < VPT; ++v) {
    const int idx = threadIdx.x + v * kThreads;
    if (idx < vecs) {
      res[v] = *reinterpret_cast<const VecT*>(residual + base + idx * ILP);
      if (update != nullptr) {
        upd[v] = *reinterpret_cast<const VecT*>(update + base + idx * ILP);
      }
    }
  }
  onnxruntime::cuda::PdlLaunchDependents();

  float r[VPT][ILP];
  if (update != nullptr) {
    float sum_sq = 0.0f;
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
      if (threadIdx.x + v * kThreads < vecs) {
#pragma unroll
        for (int i = 0; i < ILP; ++i) {
          const float u = to_float<T>(upd[v].val[i]);
          sum_sq += u * u;
        }
      }
    }
    const float total = BlockReduce(temp_storage).Sum(sum_sq);
    if (threadIdx.x == 0) {
      inv_post = rsqrtf(total / hidden + post_epsilon);
    }
    __syncthreads();
    const float inv = inv_post;
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
      if (threadIdx.x + v * kThreads < vecs) {
#pragma unroll
        for (int i = 0; i < ILP; ++i) {
          const float normed = to_float<T>(from_float<T>(to_float<T>(upd[v].val[i]) * inv * ps[v][i]));
          r[v][i] = to_float<T>(from_float<T>(to_float<T>(res[v].val[i]) + normed));
        }
      }
    }
  } else {
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
#pragma unroll
      for (int i = 0; i < ILP; ++i) {
        r[v][i] = (threadIdx.x + v * kThreads < vecs) ? to_float<T>(res[v].val[i]) : 0.0f;
      }
    }
  }

  float sum_sq = 0.0f;
#pragma unroll
  for (int v = 0; v < VPT; ++v) {
    if (threadIdx.x + v * kThreads < vecs) {
#pragma unroll
      for (int i = 0; i < ILP; ++i) {
        sum_sq += r[v][i] * r[v][i];
      }
    }
  }
  const float total = BlockReduce(temp_storage).Sum(sum_sq);
  if (threadIdx.x == 0) {
    inv_pre = rsqrtf(total / hidden + epsilon);
  }
  __syncthreads();
  const float inv = inv_pre;
#pragma unroll
  for (int v = 0; v < VPT; ++v) {
    const int idx = threadIdx.x + v * kThreads;
    if (idx < vecs) {
      VecT y;
#pragma unroll
      for (int i = 0; i < ILP; ++i) {
        y.val[i] = from_float<T>(r[v][i] * inv * sc[v][i]);
      }
      *reinterpret_cast<VecT*>(output + base + idx * ILP) = y;
      if (residual_out != nullptr) {
        VecT rs;
#pragma unroll
        for (int i = 0; i < ILP; ++i) {
          rs.val[i] = from_float<T>(r[v][i]);
        }
        *reinterpret_cast<VecT*>(residual_out + base + idx * ILP) = rs;
      }
    }
  }
}

// SandwichNormKernel for many rows: the scales are read where they are used (they stay in L1 / L2) instead of before
// the first reduction, and the rounded residual sum replaces the residual vector in registers, so four 256-thread
// blocks share an SM instead of one. Same arithmetic in the same order, so the same bits; for a few rows the early
// scale loads of SandwichNormKernel win.
template <typename T, int ILP, int VPT, int kThreads>
__global__ void __launch_bounds__(kThreads, 1024 / kThreads) SandwichNormRows(const T* __restrict__ residual,
                                                                              const T* __restrict__ update,
                                                                              const float* __restrict__ scale,
                                                                              const float* __restrict__ post_scale,
                                                                              T* __restrict__ output,
                                                                              T* __restrict__ residual_out, int hidden,
                                                                              float epsilon, float post_epsilon) {
  using VecT = onnxruntime::cuda::aligned_vector<T, ILP>;
  using BlockReduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float inv_post;
  __shared__ float inv_pre;

  const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
  const int vecs = hidden / ILP;
  VecT res[VPT];
  VecT upd[VPT];
  onnxruntime::cuda::PdlWait();
#pragma unroll
  for (int v = 0; v < VPT; ++v) {
    const int idx = threadIdx.x + v * kThreads;
    if (idx < vecs) {
      res[v] = *reinterpret_cast<const VecT*>(residual + base + idx * ILP);
      if (update != nullptr) {
        upd[v] = *reinterpret_cast<const VecT*>(update + base + idx * ILP);
      }
    }
  }
  onnxruntime::cuda::PdlLaunchDependents();

  if (update != nullptr) {
    float sum_sq = 0.0f;
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
      if (threadIdx.x + v * kThreads < vecs) {
#pragma unroll
        for (int i = 0; i < ILP; ++i) {
          const float u = to_float<T>(upd[v].val[i]);
          sum_sq += u * u;
        }
      }
    }
    const float total = BlockReduce(temp_storage).Sum(sum_sq);
    if (threadIdx.x == 0) {
      inv_post = rsqrtf(total / hidden + post_epsilon);
    }
    __syncthreads();
    const float inv = inv_post;
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
      const int idx = threadIdx.x + v * kThreads;
      if (idx < vecs) {
#pragma unroll
        for (int i = 0; i < ILP; ++i) {
          const float ps = post_scale[idx * ILP + i];
          const float normed = to_float<T>(from_float<T>(to_float<T>(upd[v].val[i]) * inv * ps));
          // The residual sum is rounded to T, so keeping it in T loses nothing.
          res[v].val[i] = from_float<T>(to_float<T>(res[v].val[i]) + normed);
        }
      }
    }
  }

  float sum_sq = 0.0f;
#pragma unroll
  for (int v = 0; v < VPT; ++v) {
    if (threadIdx.x + v * kThreads < vecs) {
#pragma unroll
      for (int i = 0; i < ILP; ++i) {
        const float r = to_float<T>(res[v].val[i]);
        sum_sq += r * r;
      }
    }
  }
  const float total = BlockReduce(temp_storage).Sum(sum_sq);
  if (threadIdx.x == 0) {
    inv_pre = rsqrtf(total / hidden + epsilon);
  }
  __syncthreads();
  const float inv = inv_pre;
#pragma unroll
  for (int v = 0; v < VPT; ++v) {
    const int idx = threadIdx.x + v * kThreads;
    if (idx < vecs) {
      VecT y;
#pragma unroll
      for (int i = 0; i < ILP; ++i) {
        y.val[i] = from_float<T>(to_float<T>(res[v].val[i]) * inv * scale[idx * ILP + i]);
      }
      *reinterpret_cast<VecT*>(output + base + idx * ILP) = y;
      if (residual_out != nullptr) {
        *reinterpret_cast<VecT*>(residual_out + base + idx * ILP) = res[v];
      }
    }
  }
}

// The same computation for rows too wide for the register-resident kernels: every phase reads the row again, one
// element at a time, so any width and alignment works.
template <typename T, int kThreads>
__global__ void __launch_bounds__(kThreads) SandwichNormWide(const T* __restrict__ residual,
                                                             const T* __restrict__ update,
                                                             const float* __restrict__ scale,
                                                             const float* __restrict__ post_scale,
                                                             T* __restrict__ output,
                                                             T* __restrict__ residual_out, int hidden,
                                                             float epsilon, float post_epsilon) {
  using BlockReduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float inv_post;
  __shared__ float inv_pre;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;

  if (update != nullptr) {
    float sum_sq = 0.0f;
    for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
      const float u = to_float<T>(update[base + i]);
      sum_sq += u * u;
    }
    const float total = BlockReduce(temp_storage).Sum(sum_sq);
    if (threadIdx.x == 0) {
      inv_post = rsqrtf(total / hidden + post_epsilon);
    }
    __syncthreads();
  }
  const auto rounded_residual = [&](int64_t i) {
    const float r = to_float<T>(residual[base + i]);
    if (update == nullptr) {
      return r;
    }
    const float normed = to_float<T>(from_float<T>(to_float<T>(update[base + i]) * inv_post * post_scale[i]));
    return to_float<T>(from_float<T>(r + normed));
  };
  float sum_sq = 0.0f;
  for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
    const float r = rounded_residual(i);
    sum_sq += r * r;
  }
  const float total = BlockReduce(temp_storage).Sum(sum_sq);
  if (threadIdx.x == 0) {
    inv_pre = rsqrtf(total / hidden + epsilon);
  }
  __syncthreads();
  for (int64_t i = threadIdx.x; i < hidden; i += kThreads) {
    const float r = rounded_residual(i);
    output[base + i] = from_float<T>(r * inv_pre * scale[i]);
    if (residual_out != nullptr) {
      residual_out[base + i] = from_float<T>(r);
    }
  }
}

template <typename T, int ILP, int kThreads>
Status LaunchWithVpt(cudaStream_t stream, int vpt, const T* residual, const T* update, const float* scale,
                     const float* post_scale, T* output, T* residual_out, int rows, int hidden, float epsilon,
                     float post_epsilon, bool allow_pdl, bool streaming) {
#define SANDWICH_NORM_LAUNCH_KERNEL(KERNEL, V)                                                     \
  if (allow_pdl) {                                                                                 \
    static onnxruntime::cuda::CudaPerDeviceFlag image_flag;                                        \
    CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(                                       \
        image_flag, KERNEL<T, ILP, V, kThreads>, dim3(rows), dim3(kThreads), 0, stream, residual,  \
        update, scale, post_scale, output, residual_out, hidden, epsilon, post_epsilon));          \
  } else {                                                                                         \
    KERNEL<T, ILP, V, kThreads><<<rows, kThreads, 0, stream>>>(                                    \
        residual, update, scale, post_scale, output, residual_out, hidden, epsilon, post_epsilon); \
  }
#define SANDWICH_NORM_LAUNCH(V)                        \
  if (streaming) {                                     \
    SANDWICH_NORM_LAUNCH_KERNEL(SandwichNormRows, V)   \
  } else {                                             \
    SANDWICH_NORM_LAUNCH_KERNEL(SandwichNormKernel, V) \
  }
  if (vpt <= 1) {
    SANDWICH_NORM_LAUNCH(1)
  } else if (vpt <= 2) {
    SANDWICH_NORM_LAUNCH(2)
  } else if (vpt <= 4) {
    SANDWICH_NORM_LAUNCH(4)
  } else {
    SANDWICH_NORM_LAUNCH(8)
  }
#undef SANDWICH_NORM_LAUNCH
#undef SANDWICH_NORM_LAUNCH_KERNEL
  return CUDA_CALL(cudaGetLastError());
}

// From this many rows (a prefill), SandwichNormRows' occupancy beats SandwichNormKernel's early scale loads:
// H200, BF16, H = 6656: 8192 rows take 201 instead of 261 us, 16 rows 6.8 instead of 4.4 us.
constexpr int kStreamingMinRows = 1024;

template <typename T, int ILP>
Status LaunchWithIlp(cudaStream_t stream, const T* residual, const T* update, const float* scale,
                     const float* post_scale, T* output, T* residual_out, int rows, int hidden, float epsilon,
                     float post_epsilon, bool allow_pdl) {
  const int vecs = hidden / ILP;
  const bool streaming = rows >= kStreamingMinRows;
  if (vecs <= 1024 && !streaming) {
    return LaunchWithVpt<T, ILP, 1024>(stream, 1, residual, update, scale, post_scale, output, residual_out, rows,
                                       hidden, epsilon, post_epsilon, allow_pdl, streaming);
  }
  if (vecs <= 256 * 8) {
    return LaunchWithVpt<T, ILP, 256>(stream, (vecs + 255) / 256, residual, update, scale, post_scale, output,
                                      residual_out, rows, hidden, epsilon, post_epsilon, allow_pdl, streaming);
  }
  if (vecs > 1024 * 8) {
    constexpr int kThreads = 256;
    SandwichNormWide<T, kThreads><<<rows, kThreads, 0, stream>>>(
        residual, update, scale, post_scale, output, residual_out, hidden, epsilon, post_epsilon);
    return CUDA_CALL(cudaGetLastError());
  }
  return LaunchWithVpt<T, ILP, 1024>(stream, (vecs + 1023) / 1024, residual, update, scale, post_scale, output,
                                     residual_out, rows, hidden, epsilon, post_epsilon, allow_pdl, streaming);
}

bool Aligned(const void* p, size_t bytes) {
  return p == nullptr || (reinterpret_cast<uintptr_t>(p) % bytes) == 0;
}

}  // namespace

template <typename T>
Status LaunchSandwichNorm(cudaStream_t stream, const T* residual, const T* update, const float* scale,
                          const float* post_scale, T* output, T* residual_out, int64_t rows, int hidden,
                          float epsilon, float post_epsilon, bool allow_pdl) {
  ORT_RETURN_IF_NOT(rows <= std::numeric_limits<int>::max(), "SandwichNorm: too many rows for one launch");
  if (rows == 0) {
    return Status::OK();
  }
  constexpr int kVec = 16 / sizeof(T);
  const bool vectorized = hidden % kVec == 0 && Aligned(residual, 16) && Aligned(update, 16) &&
                          Aligned(output, 16) && Aligned(residual_out, 16) && Aligned(scale, 16) &&
                          Aligned(post_scale, 16);
  if (vectorized) {
    return LaunchWithIlp<T, kVec>(stream, residual, update, scale, post_scale, output, residual_out,
                                  static_cast<int>(rows), hidden, epsilon, post_epsilon, allow_pdl);
  }
  return LaunchWithIlp<T, 1>(stream, residual, update, scale, post_scale, output, residual_out,
                             static_cast<int>(rows), hidden, epsilon, post_epsilon, allow_pdl);
}

#define INSTANTIATE(T)                                                                                \
  template Status LaunchSandwichNorm<T>(cudaStream_t, const T*, const T*, const float*, const float*, \
                                        T*, T*, int64_t, int, float, float, bool);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(__nv_bfloat16)

#undef INSTANTIATE

}  // namespace onnxruntime::contrib::cuda
