// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/sandwich_norm_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "contrib_ops/cuda/math/nvfp4_terms.h"
#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cu_inc/cub.cuh"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime::contrib::cuda {
namespace {

// One block per row. Every thread keeps its VPT vectors of ILP elements in registers through the three phases:
// the post-norm statistic of `update`, the rounded residual sum, and the pre-norm of that sum. The rounding points
// (post-norm output, residual sum, final output) mirror a reference that stores activations in T and normalizes
// in float.
// Terms: with 2 or 3, `encoded` also takes the output as that many NVFP4 values per element (nvfp4_terms.h). A thread then
// has one vector of eight elements.
template <typename T, int ILP, int VPT, int kThreads, int Terms>
__device__ __forceinline__ void SandwichNormRow(const T* __restrict__ residual, const T* __restrict__ update,
                                                const float* __restrict__ scale, const float* __restrict__ post_scale,
                                                T* __restrict__ output, T* __restrict__ residual_out, int hidden,
                                                float epsilon, float post_epsilon,
                                                [[maybe_unused]] const float* __restrict__ encoding_scale,
                                                [[maybe_unused]] uint8_t* __restrict__ encoded,
                                                [[maybe_unused]] int tile_rows) {
  using VecT = onnxruntime::cuda::aligned_vector<T, ILP>;
  using BlockReduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float inv_post;
  __shared__ float inv_pre;

  const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
  const int vecs = hidden / ILP;
  // The next kernel waits for this one before it reads the outputs, so it may already start: on an RTX 5090 (SM 12.0) a call
  // between two projections adds 3 instead of 7 us. SM 9.0 keeps the order it was measured with, below.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  onnxruntime::cuda::PdlLaunchDependents();
#endif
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
  const float encoding_unit = Terms > 0 ? *encoding_scale : 0.0f;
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
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
  onnxruntime::cuda::PdlLaunchDependents();
#endif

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
      if constexpr (Terms > 0) {
        static_assert(ILP == 8 && VPT == 1);
        float values[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) values[i] = to_float<T>(y.val[i]);
        nvfp4_terms::Encode<Terms>(values, encoding_unit, encoded, blockIdx.x, idx, tile_rows);
      }
#endif
    }
  }
}

template <typename T, int ILP, int VPT, int kThreads>
__global__ void __launch_bounds__(kThreads) SandwichNormKernel(const T* __restrict__ residual,
                                                               const T* __restrict__ update,
                                                               const float* __restrict__ scale,
                                                               const float* __restrict__ post_scale,
                                                               T* __restrict__ output,
                                                               T* __restrict__ residual_out, int hidden,
                                                               float epsilon, float post_epsilon) {
  SandwichNormRow<T, ILP, VPT, kThreads, 0>(residual, update, scale, post_scale, output, residual_out, hidden, epsilon,
                                            post_epsilon, nullptr, nullptr, 0);
}

constexpr int kEncodeThreads = 1024;
template <typename T, int Terms>
__global__ void __launch_bounds__(kEncodeThreads) SandwichNormEncodeKernel(
    const T* __restrict__ residual, const T* __restrict__ update, const float* __restrict__ scale,
    const float* __restrict__ post_scale, T* __restrict__ output, T* __restrict__ residual_out, int hidden, float epsilon,
    float post_epsilon, const float* __restrict__ encoding_scale, uint8_t* __restrict__ encoded, int tile_rows) {
  SandwichNormRow<T, 8, 1, kEncodeThreads, Terms>(residual, update, scale, post_scale, output, residual_out, hidden,
                                                  epsilon, post_epsilon, encoding_scale, encoded, tile_rows);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  nvfp4_terms::ZeroPadding<Terms>(encoded, gridDim.x, hidden, blockIdx.x * kEncodeThreads + threadIdx.x,
                                  gridDim.x * kEncodeThreads);
#endif
}

// ILP elements as SandwichNormRows holds them. Eight 16-bit elements stay packed in four registers, where element accesses
// would go through local memory, and convert in pairs, which runs at the full instruction rate (a single conversion does not).
template <typename T, int ILP>
struct Packed {
  onnxruntime::cuda::aligned_vector<T, ILP> v;
  __device__ __forceinline__ void Load(const T* p) { v = *reinterpret_cast<const decltype(v)*>(p); }
  __device__ __forceinline__ void Store(T* p) const { *reinterpret_cast<decltype(v)*>(p) = v; }
  __device__ __forceinline__ void Unpack(float (&out)[ILP]) const {
#pragma unroll
    for (int i = 0; i < ILP; ++i) out[i] = to_float<T>(v.val[i]);
  }
  __device__ __forceinline__ void Pack(const float (&in)[ILP]) {
#pragma unroll
    for (int i = 0; i < ILP; ++i) v.val[i] = from_float<T>(in[i]);
  }
};

template <typename T>
struct PackedPairs {
  uint4 v;
  __device__ __forceinline__ void Load(const T* p) { v = *reinterpret_cast<const uint4*>(p); }
  __device__ __forceinline__ void Store(T* p) const { *reinterpret_cast<uint4*>(p) = v; }
  static __device__ __forceinline__ void UnpackPair(uint32_t w, float& lo, float& hi) {
    Vec2<T> pair;
    memcpy(&pair, &w, sizeof(pair));
    const float2 f = to_float2(pair);
    lo = f.x;
    hi = f.y;
  }
  static __device__ __forceinline__ uint32_t PackPair(float lo, float hi) {
    Vec2<T> pair;
    if constexpr (std::is_same_v<T, half>) {
      pair = __floats2half2_rn(lo, hi);
    } else {
      pair = __floats2bfloat162_rn(lo, hi);
    }
    uint32_t w;
    memcpy(&w, &pair, sizeof(w));
    return w;
  }
  __device__ __forceinline__ void Unpack(float (&out)[8]) const {
    UnpackPair(v.x, out[0], out[1]);
    UnpackPair(v.y, out[2], out[3]);
    UnpackPair(v.z, out[4], out[5]);
    UnpackPair(v.w, out[6], out[7]);
  }
  __device__ __forceinline__ void Pack(const float (&in)[8]) {
    v = make_uint4(PackPair(in[0], in[1]), PackPair(in[2], in[3]), PackPair(in[4], in[5]), PackPair(in[6], in[7]));
  }
};

template <>
struct Packed<half, 8> : PackedPairs<half> {};
template <>
struct Packed<__nv_bfloat16, 8> : PackedPairs<__nv_bfloat16> {};

template <typename T, int ILP>
__device__ __forceinline__ void RoundTo(float (&x)[ILP]) {
  Packed<T, ILP> packed;
  packed.Pack(x);
  packed.Unpack(x);
}

template <int ILP>
__device__ __forceinline__ void LoadScales(const float* p, float (&out)[ILP]) {
  if constexpr (ILP % 4 == 0) {
#pragma unroll
    for (int i = 0; i < ILP; i += 4) {
      const float4 s = *reinterpret_cast<const float4*>(p + i);
      out[i] = s.x, out[i + 1] = s.y, out[i + 2] = s.z, out[i + 3] = s.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < ILP; ++i) out[i] = p[i];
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
  using BlockReduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float inv_post;
  __shared__ float inv_pre;

  const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
  const int vecs = hidden / ILP;
  Packed<T, ILP> res[VPT];
  Packed<T, ILP> upd[VPT];
  onnxruntime::cuda::PdlWait();
#pragma unroll
  for (int v = 0; v < VPT; ++v) {
    const int idx = threadIdx.x + v * kThreads;
    if (idx < vecs) {
      res[v].Load(residual + base + idx * ILP);
      if (update != nullptr) {
        upd[v].Load(update + base + idx * ILP);
      }
    }
  }
  onnxruntime::cuda::PdlLaunchDependents();

  float sum_sq = 0.0f;
  if (update != nullptr) {
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
      if (threadIdx.x + v * kThreads < vecs) {
        float u[ILP];
        upd[v].Unpack(u);
#pragma unroll
        for (int i = 0; i < ILP; ++i) sum_sq += u[i] * u[i];
      }
    }
    const float total = BlockReduce(temp_storage).Sum(sum_sq);
    if (threadIdx.x == 0) {
      inv_post = rsqrtf(total / hidden + post_epsilon);
    }
    __syncthreads();
    const float inv = inv_post;
    sum_sq = 0.0f;
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
      const int idx = threadIdx.x + v * kThreads;
      if (idx < vecs) {
        float u[ILP];
        float r[ILP];
        float ps[ILP];
        upd[v].Unpack(u);
        res[v].Unpack(r);
        LoadScales(post_scale + idx * ILP, ps);
#pragma unroll
        for (int i = 0; i < ILP; ++i) u[i] = u[i] * inv * ps[i];
        RoundTo<T>(u);
#pragma unroll
        for (int i = 0; i < ILP; ++i) r[i] += u[i];
        // The residual sum is rounded to T, so keeping it in T loses nothing.
        res[v].Pack(r);
        res[v].Unpack(r);
#pragma unroll
        for (int i = 0; i < ILP; ++i) sum_sq += r[i] * r[i];
      }
    }
  } else {
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
      if (threadIdx.x + v * kThreads < vecs) {
        float r[ILP];
        res[v].Unpack(r);
#pragma unroll
        for (int i = 0; i < ILP; ++i) sum_sq += r[i] * r[i];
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
      float r[ILP];
      float sc[ILP];
      res[v].Unpack(r);
      LoadScales(scale + idx * ILP, sc);
#pragma unroll
      for (int i = 0; i < ILP; ++i) r[i] = r[i] * inv * sc[i];
      if (residual_out != nullptr) res[v].Store(residual_out + base + idx * ILP);
      res[v].Pack(r);
      res[v].Store(output + base + idx * ILP);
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
  // Up to 256 vectors, 256 threads already take one vector each.
  if (vecs > 256 && vecs <= 1024 && !streaming) {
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

bool CanEncodeSandwichNorm(int64_t rows, int64_t hidden, int terms) {
  static onnxruntime::cuda::CudaPerDeviceFlag runs;
  int device = 0;
  int major = 0;
  if (nvfp4_terms::Bytes(rows, hidden, terms) == 0 || hidden > 8 * kEncodeThreads) return false;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  // Every SM 12.x device: the RTX Spark is SM 12.1.
  return major == 12 && runs.Get([](int /*device*/) {
    return onnxruntime::cuda::KernelImagesAtLeast(120, SandwichNormEncodeKernel<half, 3>);
  });
}

template <typename T>
Status LaunchSandwichNormEncode(cudaStream_t stream, const T* residual, const T* update, const float* scale,
                                const float* post_scale, T* output, T* residual_out, int rows, int hidden, float epsilon,
                                float post_epsilon, const float* encoding_scale, int terms, uint8_t* encoded) {
  static onnxruntime::cuda::CudaPerDeviceFlag two_terms, three_terms;
  // An SM keeps its split of shared memory and L1 while a block runs. With the split of the products behind it, their blocks
  // can start beside this kernel's.
  if (terms == 2) {
    onnxruntime::cuda::PreferSharedMemory<&SandwichNormEncodeKernel<T, 2>>();
  } else {
    onnxruntime::cuda::PreferSharedMemory<&SandwichNormEncodeKernel<T, 3>>();
  }
  return CUDA_CALL(onnxruntime::cuda::LaunchKernelPdl(
      terms == 2 ? two_terms : three_terms,
      terms == 2 ? SandwichNormEncodeKernel<T, 2> : SandwichNormEncodeKernel<T, 3>, dim3(rows), dim3(kEncodeThreads), 0,
      stream, residual, update, scale, post_scale, output, residual_out, hidden, epsilon, post_epsilon, encoding_scale,
      encoded, nvfp4_terms::TileRows(rows)));
}

#define INSTANTIATE_ENCODE(T)                                                                                   \
  template Status LaunchSandwichNormEncode<T>(cudaStream_t, const T*, const T*, const float*, const float*, T*, \
                                              T*, int, int, float, float, const float*, int, uint8_t*);
INSTANTIATE_ENCODE(half)
INSTANTIATE_ENCODE(__nv_bfloat16)
#undef INSTANTIATE_ENCODE

#define INSTANTIATE(T)                                                                                \
  template Status LaunchSandwichNorm<T>(cudaStream_t, const T*, const T*, const float*, const float*, \
                                        T*, T*, int64_t, int, float, float, bool);

INSTANTIATE(float)
INSTANTIATE(half)
INSTANTIATE(__nv_bfloat16)

#undef INSTANTIATE

}  // namespace onnxruntime::contrib::cuda
