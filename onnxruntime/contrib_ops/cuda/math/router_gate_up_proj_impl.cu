// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/router_gate_up_proj_impl.h"

#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>

#include "contrib_ops/cuda/math/router_gate_up_proj_kernel.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

constexpr int kSplitThreads = 256;
// SplitActivationVec8Kernel serializes 8 SwiGluActivation (expf) calls per thread, which under-occupies the GPU when
// the launch is smaller than one full wave of CTAs (128 CTAs = 32,768 uint4 vectors, e.g. 256 rows at router=512,
// inter=640). Keep the 1-element-per-thread scalar kernel below this threshold and use the uint4 kernel above it.
constexpr int64_t kMinSplitVec8Threads = 128 * kSplitThreads;

__device__ __forceinline__ float ToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float ToFloat(__half v) { return __half2float(v); }
__device__ __forceinline__ void FromFloat(float v, __nv_bfloat16& out) { out = __float2bfloat16_rn(v); }
__device__ __forceinline__ void FromFloat(float v, __half& out) { out = __float2half_rn(v); }

// Generic path epilogue: copies the router columns and applies the activation to the gate/up columns of each row.
template <typename V>
__global__ void SplitActivationKernel(int64_t rows, int n, int router, int inter, float limit, float alpha, float beta,
                                      const V* __restrict__ y, V* __restrict__ router_out, V* __restrict__ act_out) {
  const int64_t total = rows * (router + inter);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / (router + inter);
    const int col = static_cast<int>(i - row * (router + inter));
    const V* yr = y + row * n;
    if (col < router) {
      router_out[row * router + col] = yr[col];
    } else {
      const int j = col - router;
      const float gate = ToFloat(yr[router + j]);
      const float up = ToFloat(yr[router + inter + j]);
      FromFloat(SwiGluActivation(gate, up, limit, alpha, beta), act_out[row * inter + j]);
    }
  }
}

template <typename V>
__global__ void SplitActivationVec8Kernel(int64_t rows, int n_vecs, int router_vecs, int inter_vecs, float limit,
                                          float alpha, float beta, const uint4* __restrict__ y,
                                          uint4* __restrict__ router_out, uint4* __restrict__ act_out) {
  const int out_vecs = router_vecs + inter_vecs;
  const int64_t total = rows * out_vecs;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t row = i / out_vecs;
    const int vec_col = static_cast<int>(i - row * out_vecs);
    const uint4* yr = y + row * n_vecs;
    if (vec_col < router_vecs) {
      router_out[row * router_vecs + vec_col] = __ldg(&yr[vec_col]);
    } else {
      const int j = vec_col - router_vecs;
      const uint4 g_u4 = __ldg(&yr[router_vecs + j]);
      const uint4 u_u4 = __ldg(&yr[router_vecs + inter_vecs + j]);
      const V* g_vals = reinterpret_cast<const V*>(&g_u4);
      const V* u_vals = reinterpret_cast<const V*>(&u_u4);
      uint4 out_u4;
      V* o_vals = reinterpret_cast<V*>(&out_u4);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        FromFloat(SwiGluActivation(ToFloat(g_vals[k]), ToFloat(u_vals[k]), limit, alpha, beta), o_vals[k]);
      }
      act_out[row * inter_vecs + j] = out_u4;
    }
  }
}

template <typename V>
void LaunchSplitActivation(cudaStream_t stream, int64_t rows, int64_t n, int64_t router, int64_t inter, float limit,
                           float alpha, float beta, const void* y, void* router_out, void* act_out) {
  const int64_t total_vecs = rows * ((router + inter) >> 3);
  if (total_vecs >= kMinSplitVec8Threads && (router & 7) == 0 && (inter & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(router_out) |
        reinterpret_cast<uintptr_t>(act_out)) &
       15u) == 0) {
    const int64_t want = (total_vecs + kSplitThreads - 1) / kSplitThreads;
    const int blocks = static_cast<int>(want < 65535 ? want : 65535);
    SplitActivationVec8Kernel<V><<<blocks, kSplitThreads, 0, stream>>>(
        rows, static_cast<int>(n >> 3), static_cast<int>(router >> 3), static_cast<int>(inter >> 3), limit, alpha,
        beta, static_cast<const uint4*>(y), static_cast<uint4*>(router_out), static_cast<uint4*>(act_out));
    return;
  }
  const int64_t total = rows * (router + inter);
  const int64_t want = (total + kSplitThreads - 1) / kSplitThreads;
  const int blocks = static_cast<int>(want < 65535 ? want : 65535);
  SplitActivationKernel<V><<<blocks, kSplitThreads, 0, stream>>>(
      rows, static_cast<int>(n), static_cast<int>(router), static_cast<int>(inter), limit, alpha, beta,
      static_cast<const V*>(y), static_cast<V*>(router_out), static_cast<V*>(act_out));
}

// Whether the image of the fused kernel that the runtime loads for the current device was compiled for sm_90+. All
// instantiations share one module, so probing one is enough. A device-side ptxVersion below 90 means the kernel body
// is the empty stub, whether the image is SASS for an older device or a PTX JIT of an older virtual architecture
// (for example a build with CMAKE_CUDA_ARCHITECTURES=80 running on an H100).
bool FusedKernelImageIsSm90() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  static std::mutex mutex;
  static std::unordered_map<int, bool> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(device);
  if (it == cache.end()) {
    cudaFuncAttributes attributes{};
    const bool ok = cudaFuncGetAttributes(&attributes, router_gate_up::RouterGateUpProjKernel<1, true, 1>) ==
                        cudaSuccess &&
                    attributes.ptxVersion >= 90;
    // Clear any error from probing so it is not reported by an unrelated later call.
    (void)cudaGetLastError();
    it = cache.emplace(device, ok).first;
  }
  return it->second;
}

template <typename V>
__global__ void PackRouterColsKernel(const V* __restrict__ w_src, int64_t k, int64_t n, int64_t router,
                                     V* __restrict__ w_router_dst) {
  const int64_t total = k * router;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / router;
  const int64_t c = idx - r * router;
  w_router_dst[idx] = w_src[r * n + c];
}

template <typename V>
__global__ void PackShexpQ8Kernel(const V* __restrict__ w_src, int64_t k, int64_t n, int64_t router,
                                  int8_t* __restrict__ q8_dst, __half* __restrict__ scale_dst) {
  const int64_t rest = n - router;
  const int64_t num_groups = (k >> 5) * rest;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_groups) return;
  const int64_t g_k = idx / rest;
  const int64_t col = idx - g_k * rest;
  const int64_t r0 = g_k << 5;

  float vals[32];
  float amax = 0.0f;
#pragma unroll
  for (int m = 0; m < 32; ++m) {
    const float v = ToFloat(w_src[(r0 + m) * n + router + col]);
    vals[m] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const __half h_s = __float2half(amax / 127.0f);
  scale_dst[idx] = h_s;
  const float s = __half2float(h_s);
  const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
#pragma unroll
  for (int m = 0; m < 32; ++m) {
    const int q = (s > 0.0f) ? __float2int_rn(fminf(fmaxf(vals[m] * inv_s, -127.0f), 127.0f)) : 0;
    q8_dst[(r0 + m) * rest + col] = static_cast<int8_t>(q);
  }
}

template <typename V>
__global__ void UnpackRouterGateUpShexpQ8Kernel(const V* __restrict__ w_router_src,
                                                const int8_t* __restrict__ q8_src,
                                                const __half* __restrict__ scale_src,
                                                int64_t k, int64_t n, int64_t router,
                                                V* __restrict__ w_full_dst) {
  const int64_t total = k * n;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / n;
  const int64_t c = idx - r * n;
  if (c < router) {
    w_full_dst[idx] = w_router_src[r * router + c];
  } else {
    const int64_t rest = n - router;
    const int64_t sc_c = c - router;
    const float s = __half2float(__ldg(&scale_src[(r >> 5) * rest + sc_c]));
    FromFloat(static_cast<float>(q8_src[r * rest + sc_c]) * s, w_full_dst[idx]);
  }
}

}  // namespace

Status PackRouterGateUpShexpQ8(cudaStream_t stream, bool is_bf16, const void* w_src, int64_t k, int64_t n,
                               int64_t router, void* w_router_dst, int8_t* w_shexp_q8_dst, void* s_shexp_f16_dst) {
  const int64_t router_elems = k * router;
  const int64_t shexp_groups = (k >> 5) * (n - router);
  const int r_blocks = static_cast<int>((router_elems + kSplitThreads - 1) / kSplitThreads);
  const int s_blocks = static_cast<int>((shexp_groups + kSplitThreads - 1) / kSplitThreads);
  if (is_bf16) {
    PackRouterColsKernel<__nv_bfloat16><<<r_blocks, kSplitThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w_src), k, n, router, static_cast<__nv_bfloat16*>(w_router_dst));
    PackShexpQ8Kernel<__nv_bfloat16><<<s_blocks, kSplitThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w_src), k, n, router, w_shexp_q8_dst, static_cast<__half*>(s_shexp_f16_dst));
  } else {
    PackRouterColsKernel<__half><<<r_blocks, kSplitThreads, 0, stream>>>(
        static_cast<const __half*>(w_src), k, n, router, static_cast<__half*>(w_router_dst));
    PackShexpQ8Kernel<__half><<<s_blocks, kSplitThreads, 0, stream>>>(
        static_cast<const __half*>(w_src), k, n, router, w_shexp_q8_dst, static_cast<__half*>(s_shexp_f16_dst));
  }
  return CUDA_CALL(cudaGetLastError());
}

Status UnpackRouterGateUpShexpQ8(cudaStream_t stream, bool is_bf16, const void* w_router_src,
                                 const int8_t* w_shexp_q8_src, const void* s_shexp_f16_src,
                                 int64_t k, int64_t n, int64_t router, void* w_full_dst) {
  const int64_t total = k * n;
  const int blocks = static_cast<int>((total + kSplitThreads - 1) / kSplitThreads);
  if (is_bf16) {
    UnpackRouterGateUpShexpQ8Kernel<__nv_bfloat16><<<blocks, kSplitThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w_router_src), w_shexp_q8_src, static_cast<const __half*>(s_shexp_f16_src),
        k, n, router, static_cast<__nv_bfloat16*>(w_full_dst));
  } else {
    UnpackRouterGateUpShexpQ8Kernel<__half><<<blocks, kSplitThreads, 0, stream>>>(
        static_cast<const __half*>(w_router_src), w_shexp_q8_src, static_cast<const __half*>(s_shexp_f16_src),
        k, n, router, static_cast<__half*>(w_full_dst));
  }
  return CUDA_CALL(cudaGetLastError());
}

bool RouterGateUpProjUsesFusedKernel(int sm_major, int64_t rows, int64_t k, int64_t router, int64_t inter,
                                     const void* x, const void* w) {
  constexpr int64_t kMaxDim = std::numeric_limits<int>::max() / 2;
  // The kernel loads W as uint4 and X as uint32_t; every offset it adds is a multiple of that width.
  const bool aligned = (reinterpret_cast<uintptr_t>(x) % 4 == 0) && (reinterpret_cast<uintptr_t>(w) % 16 == 0);
  return sm_major >= 9 && rows >= 1 && rows <= router_gate_up::kMaxRows && k <= kMaxDim && router <= kMaxDim &&
         inter <= kMaxDim &&
         router_gate_up::Supports(static_cast<int>(rows), static_cast<int>(k), static_cast<int>(router),
                                  static_cast<int>(inter)) &&
         aligned && FusedKernelImageIsSm90();
}

Status LaunchRouterGateUpProjFused(cudaStream_t stream, bool use_pdl, bool is_bf16, const void* x, const void* w,
                                   void* router_out, void* act_out, int64_t rows, int64_t k, int64_t n,
                                   int64_t router, int64_t inter, float limit, float alpha, float beta,
                                   const int8_t* w_shexp_q8, const void* s_shexp_f16) {
  router_gate_up::Params params{};
  params.x = static_cast<const uint16_t*>(x);
  params.w = static_cast<const uint16_t*>(w);
  params.w_shexp_q8 = w_shexp_q8;
  params.s_shexp_f16 = static_cast<const __half*>(s_shexp_f16);
  params.router_out = static_cast<uint16_t*>(router_out);
  params.act_out = static_cast<uint16_t*>(act_out);
  params.rows = static_cast<int>(rows);
  params.k = static_cast<int>(k);
  params.n = static_cast<int>(n);
  params.router = static_cast<int>(router);
  params.inter = static_cast<int>(inter);
  params.limit = limit;
  params.alpha = alpha;
  params.beta = beta;
  // Each CTA sums its warps before the cross-CTA reduction, and the weights of two K iterations are loaded into
  // registers before the PDL wait, which keeps the kernel within 128 registers (see RouterGateUpProjKernel).
  params.pre_reduce = true;
  constexpr int kPreloadIters = 2;
  CUDA_RETURN_IF_ERROR(router_gate_up::Launch(params, stream, use_pdl, is_bf16, kPreloadIters));
  return Status::OK();
}

Status LaunchRouterGateUpProjGeneric(cublasHandle_t cublas, cudaStream_t stream, bool is_bf16, const void* x,
                                     const void* w, void* scratch, void* router_out, void* act_out, int64_t rows,
                                     int64_t k, int64_t n, int64_t router, int64_t inter, float limit, float alpha,
                                     float beta) {
  ORT_RETURN_IF_NOT(rows <= std::numeric_limits<int>::max() && n <= std::numeric_limits<int>::max() &&
                        k <= std::numeric_limits<int>::max(),
                    "RouterGateUpProj dimension is too large");
  if (k == 0) {
    // cuBLAS rejects a zero leading dimension. An empty reduction projects to zeros, as MatMul does; the activation
    // still runs on them so the outputs follow the same formula as for k > 0.
    CUDA_RETURN_IF_ERROR(
        cudaMemsetAsync(scratch, 0, static_cast<size_t>(rows) * static_cast<size_t>(n) * sizeof(uint16_t), stream));
  } else {
    const float one = 1.0f;
    const float zero = 0.0f;
    const cudaDataType_t type = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
    CUBLAS_RETURN_IF_ERROR(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(n),
                                        static_cast<int>(rows), static_cast<int>(k), &one, w, type,
                                        static_cast<int>(n), x, type, static_cast<int>(k), &zero, scratch, type,
                                        static_cast<int>(n), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  if (is_bf16) {
    LaunchSplitActivation<__nv_bfloat16>(stream, rows, n, router, inter, limit, alpha, beta, scratch, router_out,
                                         act_out);
  } else {
    LaunchSplitActivation<__half>(stream, rows, n, router, inter, limit, alpha, beta, scratch, router_out, act_out);
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
