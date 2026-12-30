// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/router_gate_up_proj_impl.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <gsl/util>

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

bool FusedKernelImageIsSm80() {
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
    const bool ok = cudaFuncGetAttributes(&attributes, router_gate_up::RouterGateUpProjSm80Kernel<true>) ==
                        cudaSuccess &&
                    attributes.ptxVersion >= 80;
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
  // The kernel loads W as uint4/uint32_t and X as uint32_t; every offset it adds is a multiple of that width.
  const bool aligned = (reinterpret_cast<uintptr_t>(x) % 4 == 0) && (reinterpret_cast<uintptr_t>(w) % 16 == 0);
  if (!aligned || rows < 1 || rows > router_gate_up::kMaxGroupedRows || k > kMaxDim || router > kMaxDim || inter > kMaxDim) {
    return false;
  }
  if (sm_major >= 9 &&
      router_gate_up::Supports(static_cast<int>(rows), static_cast<int>(k), static_cast<int>(router),
                               static_cast<int>(inter)) &&
      FusedKernelImageIsSm90()) {
    return true;
  }
  return sm_major >= 8 &&
         router_gate_up::SupportsSm80(static_cast<int>(rows), static_cast<int>(k), static_cast<int>(router),
                                      static_cast<int>(inter)) &&
         FusedKernelImageIsSm80();
}

// Clusters of the half-tile kernel (two CTAs per SM) that the current device holds at once.
static int ResidentHalfTileUnits() {
  static thread_local int cached_device = -1;
  static thread_local int cached_units = 0;
  int device = -1;
  if (cudaGetDevice(&device) == cudaSuccess && device != cached_device) {
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess) {
      cached_units = 2 * sm_count / router_gate_up::kKSplit;
      cached_device = device;
    }
  }
  return cached_units;
}

Status LaunchRouterGateUpProjFused(cudaStream_t stream, bool use_pdl, bool is_bf16, const void* x, const void* w,
                                   void* router_out, void* act_out, int64_t rows, int64_t k, int64_t n,
                                   int64_t router, int64_t inter, float limit, float alpha, float beta,
                                   const int8_t* w_shexp_q8, const void* s_shexp_f16,
                                   float* sm80_partials, unsigned int* sm80_counters) {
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
  if (FusedKernelImageIsSm90() &&
      router_gate_up::Supports(params.rows, params.k, params.router, params.inter)) {
    // Each CTA sums its warps before the cross-CTA reduction, and the weights of two K iterations are loaded into
    // registers before the PDL wait, which keeps the kernel within 128 registers (see RouterGateUpProjKernel).
    params.pre_reduce = true;
    params.resident_units = ResidentHalfTileUnits();
    constexpr int kPreloadIters = 2;
    CUDA_RETURN_IF_ERROR(router_gate_up::Launch(params, stream, use_pdl, is_bf16, kPreloadIters));
    return Status::OK();
  }
  CUDA_RETURN_IF_ERROR(router_gate_up::LaunchSm80(params, stream, is_bf16, sm80_partials, sm80_counters));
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

namespace {

constexpr int kShexpPackChunks = 8;
constexpr int64_t kShexpPrefillChunkRows = 2048;

inline size_t Align256Size(size_t v) { return (v + 255u) & ~size_t{255u}; }

template <typename V>
__global__ void __launch_bounds__(256)
    QuantizeRouterXRowsInt8Kernel(const V* __restrict__ x, int8_t* __restrict__ x_i8, float* __restrict__ x_amax,
                                  int64_t rows, int k) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int vec_k = k >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(x + row * k);

  float local_max = 0.0f;
  bool nonfinite = false;
  for (int v = tid; v < vec_k; v += 256) {
    const uint4 raw = __ldg(x_row + v);
    const V* vals = reinterpret_cast<const V*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float val = ToFloat(vals[i]);
      nonfinite |= !isfinite(val);
      local_max = fmaxf(local_max, fabsf(val));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  __shared__ float sm[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) sm[warp] = local_max;
  const bool row_nonfinite = __syncthreads_or(nonfinite) != 0;
  float row_max = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) row_max = fmaxf(row_max, sm[w]);
  const float inv = !row_nonfinite && row_max > 0.0f ? 127.0f / row_max : 0.0f;
  // Keep the maximum unscaled so a tiny finite row does not lose its scale.
  if (tid == 0) x_amax[row] = row_nonfinite ? INFINITY : row_max;

  uint2* out_row = reinterpret_cast<uint2*>(x_i8 + row * k);
  if (row_nonfinite) {
    for (int v = tid; v < vec_k; v += 256) out_row[v] = make_uint2(0, 0);
    return;
  }

  const bool inv_overflows = !isfinite(inv);
  auto q_byte = [&](V x_val) -> uint8_t {
    const float val = ToFloat(x_val);
    const int qi = __float2int_rn(inv_overflows ? __fdiv_rn(val, row_max) * 127.0f : val * inv);
    return static_cast<uint8_t>(static_cast<int8_t>(qi > 127 ? 127 : (qi < -127 ? -127 : qi)));
  };
  for (int v = tid; v < vec_k; v += 256) {
    const uint4 raw = __ldg(x_row + v);
    const V* vals = reinterpret_cast<const V*>(&raw);
    const uint32_t p0 = static_cast<uint32_t>(q_byte(vals[0])) |
                        (static_cast<uint32_t>(q_byte(vals[1])) << 8) |
                        (static_cast<uint32_t>(q_byte(vals[2])) << 16) |
                        (static_cast<uint32_t>(q_byte(vals[3])) << 24);
    const uint32_t p1 = static_cast<uint32_t>(q_byte(vals[4])) |
                        (static_cast<uint32_t>(q_byte(vals[5])) << 8) |
                        (static_cast<uint32_t>(q_byte(vals[6])) << 16) |
                        (static_cast<uint32_t>(q_byte(vals[7])) << 24);
    out_row[v] = make_uint2(p0, p1);
  }
}

__global__ void __launch_bounds__(256)
    PackShexpColInt8MaxKernel(const int8_t* __restrict__ q8, const __half* __restrict__ s_f16,
                              float* __restrict__ col_max_part, int k, int rest) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = static_cast<int>(blockIdx.x) * 32 + lane;
  const int chunk = static_cast<int>(blockIdx.y);
  if (col >= rest) return;
  const int total_groups = k >> 5;
  const int groups_per_chunk = (total_groups + kShexpPackChunks - 1) / kShexpPackChunks;
  const int g0 = chunk * groups_per_chunk;
  const int g1 = min(total_groups, g0 + groups_per_chunk);

  float local_max = 0.0f;
  for (int grp = g0 + warp; grp < g1; grp += 8) {
    const float sc = fabsf(__half2float(__ldg(&s_f16[static_cast<int64_t>(grp) * rest + col])));
    const int8_t* p = q8 + static_cast<int64_t>(grp * 32) * rest + col;
    int m = 0;
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
      int v = static_cast<int>(__ldg(p + static_cast<int64_t>(j) * rest));
      v = v < 0 ? -v : v;
      if (v > m) m = v;
    }
    local_max = fmaxf(local_max, sc * static_cast<float>(m));
  }
  __shared__ float sm[8][32];
  sm[warp][lane] = local_max;
  __syncthreads();
  if (warp == 0) {
    float cmax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) cmax = fmaxf(cmax, sm[w][lane]);
    col_max_part[static_cast<int64_t>(chunk) * rest + col] = cmax;
  }
}

__global__ void __launch_bounds__(256)
    PackShexpColInt8QuantKernel(const int8_t* __restrict__ q8, const __half* __restrict__ s_f16,
                                const float* __restrict__ col_max_part, int8_t* __restrict__ w_col_i8,
                                float* __restrict__ w_col_sc, int k, int rest) {
  const int col0 = static_cast<int>(blockIdx.x) * 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int chunk = static_cast<int>(blockIdx.y);
  const int col = col0 + lane;

  __shared__ float s_inv[32];
  __shared__ int8_t s_tile[32][33];

  if (warp == 0 && col < rest) {
    float cmax = 0.0f;
#pragma unroll
    for (int ch = 0; ch < kShexpPackChunks; ++ch) {
      cmax = fmaxf(cmax, col_max_part[static_cast<int64_t>(ch) * rest + col]);
    }
    if (chunk == 0) w_col_sc[col] = cmax * (1.0f / 127.0f);
    s_inv[lane] = (cmax > 0.0f && isfinite(cmax)) ? (127.0f / cmax) : 0.0f;
  }
  __syncthreads();

  const int total_groups = k >> 5;
  const int groups_per_chunk = (total_groups + kShexpPackChunks - 1) / kShexpPackChunks;
  const int g0 = chunk * groups_per_chunk;
  const int g1 = min(total_groups, g0 + groups_per_chunk);
  const float inv = (col < rest) ? s_inv[lane] : 0.0f;

  for (int grp = g0; grp < g1; ++grp) {
    const float factor = (col < rest)
                             ? (__half2float(__ldg(&s_f16[static_cast<int64_t>(grp) * rest + col])) * inv)
                             : 0.0f;
    const int k_base = grp * 32;
    const int8_t* src_base = q8 + static_cast<int64_t>(k_base) * rest + col;
#pragma unroll
    for (int j = warp; j < 32; j += 8) {
      int8_t qv = 0;
      if (col < rest) {
        const int qi = __float2int_rn(static_cast<float>(__ldg(src_base + static_cast<int64_t>(j) * rest)) * factor);
        qv = static_cast<int8_t>(qi > 127 ? 127 : (qi < -127 ? -127 : qi));
      }
      s_tile[lane][j] = qv;
    }
    __syncthreads();
#pragma unroll
    for (int r_sub = warp; r_sub < 32; r_sub += 8) {
      if (col0 + r_sub < rest) {
        w_col_i8[static_cast<int64_t>(col0 + r_sub) * k + k_base + lane] = s_tile[r_sub][lane];
      }
    }
    __syncthreads();
  }
}

template <typename V>
__device__ __noinline__ V ProjectExceptionalShexp(const V* x, const int8_t* w,
                                                  const __half* scales, int k, int inter, int col,
                                                  float limit, float alpha, float beta) {
  const int rest = 2 * inter;
  float gate = 0.0f;
  float up = 0.0f;
  for (int j = 0; j < k; ++j) {
    const int64_t w_off = static_cast<int64_t>(j) * rest + col;
    const int64_t s_off = static_cast<int64_t>(j / 32) * rest + col;
    V wg, wu;
    FromFloat(static_cast<float>(w[w_off]) * __half2float(scales[s_off]), wg);
    FromFloat(static_cast<float>(w[w_off + inter]) * __half2float(scales[s_off + inter]), wu);
    const float a = ToFloat(x[j]);
    gate = fmaf(a, ToFloat(wg), gate);
    up = fmaf(a, ToFloat(wu), up);
  }
  V g, u, out;
  FromFloat(gate, g);
  FromFloat(up, u);
  FromFloat(SwiGluActivation(ToFloat(g), ToFloat(u), limit, alpha, beta), out);
  return out;
}

template <typename V>
__global__ void __launch_bounds__(256)
    DequantShexpSwiGluVec4Kernel(const int32_t* __restrict__ c_i32, const float* __restrict__ x_amax,
                                 const float* __restrict__ w_sc, V* __restrict__ act_out,
                                 const V* __restrict__ x, const int8_t* __restrict__ w,
                                 const __half* __restrict__ scales, int64_t rows, int k, int inter,
                                 float limit, float alpha, float beta) {
  const int inter4 = inter >> 2;
  const int rest4 = inter4 * 2;
  const int64_t total = rows * inter4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int64_t row = idx / inter4;
  const int col4 = static_cast<int>(idx - row * inter4);
  const float amax = __ldg(&x_amax[row]);
  uint2 packed;
  V* out4 = reinterpret_cast<V*>(&packed);
  if (!isfinite(amax)) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out4[i] = ProjectExceptionalShexp(x + row * k, w, scales, k, inter, col4 * 4 + i, limit, alpha, beta);
    }
    reinterpret_cast<uint2*>(act_out)[idx] = packed;
    return;
  }
  const int4 g_i4 = reinterpret_cast<const int4*>(c_i32)[row * rest4 + col4];
  const int4 u_i4 = reinterpret_cast<const int4*>(c_i32)[row * rest4 + inter4 + col4];
  const float4 sg = __ldg(reinterpret_cast<const float4*>(w_sc) + col4);
  const float4 su = __ldg(reinterpret_cast<const float4*>(w_sc) + inter4 + col4);

  auto apply_one = [&](int32_t gi, float sgi, int32_t ui, float sui) -> V {
    V gv, uv, ov;
    FromFloat((static_cast<float>(gi) * (1.0f / 127.0f) * sgi) * amax, gv);
    FromFloat((static_cast<float>(ui) * (1.0f / 127.0f) * sui) * amax, uv);
    FromFloat(SwiGluActivation(ToFloat(gv), ToFloat(uv), limit, alpha, beta), ov);
    return ov;
  };
  out4[0] = apply_one(g_i4.x, sg.x, u_i4.x, su.x);
  out4[1] = apply_one(g_i4.y, sg.y, u_i4.y, su.y);
  out4[2] = apply_one(g_i4.z, sg.z, u_i4.z, su.z);
  out4[3] = apply_one(g_i4.w, sg.w, u_i4.w, su.w);
  reinterpret_cast<uint2*>(act_out)[idx] = packed;
}

}  // namespace

size_t RouterGateUpProjShexpW8A8ScratchBytes(int64_t rows, int64_t k, int64_t inter) {
  const size_t r = static_cast<size_t>(std::min(rows, kShexpPrefillChunkRows));
  const size_t kk = static_cast<size_t>(k);
  const size_t rest = static_cast<size_t>(2 * inter);
  return Align256Size(r * kk) +                                                        // x_i8
         Align256Size(r * sizeof(float)) +                                             // x_amax
         Align256Size(rest * kk) +                                                     // w_col_i8
         Align256Size(rest * sizeof(float)) +                                          // w_col_sc
         Align256Size(static_cast<size_t>(kShexpPackChunks) * rest * sizeof(float)) +  // col_max_part
         Align256Size(r * rest * sizeof(int32_t));                                     // c_i32
}

Status LaunchRouterGateUpProjShexpW8A8(cublasHandle_t cublas, cudaStream_t stream, bool is_bf16, const void* x,
                                       const void* w_router, const int8_t* w_shexp_q8, const void* s_shexp_f16,
                                       uint8_t* scratch, void* router_out, void* act_out, int64_t rows, int64_t k,
                                       int64_t router, int64_t inter, float limit, float alpha, float beta) {
  const int rest = static_cast<int>(2 * inter);
  const int ki = static_cast<int>(k);
  const auto chunk_rows = static_cast<size_t>(std::min(rows, kShexpPrefillChunkRows));
  uint8_t* p = scratch;
  auto take = [&p](size_t bytes) -> uint8_t* {
    uint8_t* out = p;
    p += Align256Size(bytes);
    return out;
  };
  int8_t* x_i8 = reinterpret_cast<int8_t*>(take(chunk_rows * static_cast<size_t>(k)));
  float* x_amax = reinterpret_cast<float*>(take(chunk_rows * sizeof(float)));
  int8_t* w_col_i8 = reinterpret_cast<int8_t*>(take(static_cast<size_t>(rest) * static_cast<size_t>(k)));
  float* w_col_sc = reinterpret_cast<float*>(take(static_cast<size_t>(rest) * sizeof(float)));
  float* col_max_part =
      reinterpret_cast<float*>(take(static_cast<size_t>(kShexpPackChunks) * static_cast<size_t>(rest) * sizeof(float)));
  int32_t* c_i32 = reinterpret_cast<int32_t*>(take(chunk_rows * static_cast<size_t>(rest) * sizeof(int32_t)));

  const float one_f = 1.0f;
  const float zero_f = 0.0f;
  const int32_t one_i = 1;
  const int32_t zero_i = 0;
  const cudaDataType_t type = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
  const dim3 pack_grid(static_cast<unsigned>((rest + 31) / 32), static_cast<unsigned>(kShexpPackChunks));
  // Repack weights once, then reuse the INT8 activations and INT32 accumulators across chunks.
  PackShexpColInt8MaxKernel<<<pack_grid, 256, 0, stream>>>(
      w_shexp_q8, static_cast<const __half*>(s_shexp_f16), col_max_part, ki, rest);
  PackShexpColInt8QuantKernel<<<pack_grid, 256, 0, stream>>>(
      w_shexp_q8, static_cast<const __half*>(s_shexp_f16), col_max_part, w_col_i8, w_col_sc, ki, rest);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  // The router logits select the experts: keep their split-K reduction in FP32, since FP32 compute alone still lets
  // cuBLAS reduce split-K partials in BF16/FP16 (as it does on SM 8.9 for prefill shapes).
  cublasMath_t previous_math_mode = CUBLAS_DEFAULT_MATH;
  CUBLAS_RETURN_IF_ERROR(cublasGetMathMode(cublas, &previous_math_mode));
  const auto math_mode =
      static_cast<cublasMath_t>(previous_math_mode | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
  if (math_mode != previous_math_mode) {
    CUBLAS_RETURN_IF_ERROR(cublasSetMathMode(cublas, math_mode));
  }
  auto restore_math_mode = gsl::finally([cublas, math_mode, previous_math_mode]() {
    if (math_mode != previous_math_mode) {
      ORT_IGNORE_RETURN_VALUE(CUBLAS_CALL(cublasSetMathMode(cublas, previous_math_mode)));
    }
  });

  for (int64_t start = 0; start < rows; start += kShexpPrefillChunkRows) {
    const int count = static_cast<int>(std::min(rows - start, kShexpPrefillChunkRows));
    const auto* x_chunk = static_cast<const uint16_t*>(x) + start * k;
    auto* router_chunk = static_cast<uint16_t*>(router_out) + start * router;
    auto* act_chunk = static_cast<uint16_t*>(act_out) + start * inter;
    CUBLAS_RETURN_IF_ERROR(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(router),
                                        count, ki, &one_f, w_router, type, static_cast<int>(router), x_chunk, type,
                                        ki, &zero_f, router_chunk, type, static_cast<int>(router),
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

    if (is_bf16) {
      QuantizeRouterXRowsInt8Kernel<__nv_bfloat16><<<count, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x_chunk), x_i8, x_amax, count, ki);
    } else {
      QuantizeRouterXRowsInt8Kernel<__half><<<count, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x_chunk), x_i8, x_amax, count, ki);
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    CUBLAS_RETURN_IF_ERROR(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, rest, count, ki, &one_i,
                                        w_col_i8, CUDA_R_8I, ki, x_i8, CUDA_R_8I, ki, &zero_i, c_i32, CUDA_R_32I,
                                        rest, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));

    const int64_t total_vec4 = count * (inter >> 2);
    const int blocks = static_cast<int>((total_vec4 + 255) / 256);
    if (is_bf16) {
      DequantShexpSwiGluVec4Kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
          c_i32, x_amax, w_col_sc, reinterpret_cast<__nv_bfloat16*>(act_chunk),
          reinterpret_cast<const __nv_bfloat16*>(x_chunk), w_shexp_q8, static_cast<const __half*>(s_shexp_f16),
          count, ki, static_cast<int>(inter), limit, alpha, beta);
    } else {
      DequantShexpSwiGluVec4Kernel<__half><<<blocks, 256, 0, stream>>>(
          c_i32, x_amax, w_col_sc, reinterpret_cast<__half*>(act_chunk), reinterpret_cast<const __half*>(x_chunk),
          w_shexp_q8, static_cast<const __half*>(s_shexp_f16), count, ki, static_cast<int>(inter), limit, alpha, beta);
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  }
  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
