// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifdef USE_TRELLIS
#include "contrib_ops/cuda/quantization/matmul_packed.h"

#include <algorithm>
#include <atomic>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits>
#include <mutex>
#include <type_traits>

#include "contrib_ops/cuda/quantization/trellis/cptc_codebook.cuh"
#include "contrib_ops/cuda/quantization/trellis/exl3_codebook.cuh"
#include "contrib_ops/cuda/quantization/trellis/trellis_kernels.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/platform/env_var_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

inline size_t AlignUp256(size_t n) {
  return (n + size_t{255}) & ~size_t{255};
}

inline char* AlignPtr256(void* p) {
  const auto addr = reinterpret_cast<uintptr_t>(p);
  return reinterpret_cast<char*>((addr + uintptr_t{255}) & ~uintptr_t{255});
}

bool IsSm90TrellisCublasPrefillEnabled() {
  static const bool enabled =
      ParseEnvironmentVariableWithDefault<int>("ORT_TRELLIS_SM90_CUBLAS_PREFILL", 1) != 0;
  return enabled;
}

bool CanUseSm90TrellisCublasPrefill(int sm_arch, int k, int n, int rows, int activation_type) {
  return IsSm90TrellisCublasPrefillEnabled() && sm_arch == 90 && rows >= 128 && activation_type == 0 &&
         (k % 128) == 0 && (n % 128) == 0 && n > 0 && n <= 32768;
}

constexpr int kDequant2DStride = 129;  // 128 + 1 float: gcd(129, 32) == 1 -> zero bank conflicts on rows & cols
constexpr size_t kDequant2DSmemBytes = 128 * kDequant2DStride * sizeof(float);

// MatMulPacked accepts code buffers at any byte offset, so tiles that are not 4-byte aligned use byte loads.
template <int kRateCode>
__device__ __forceinline__ void ExtractTileStatesForRate(const uint8_t* tw, int lane, uint32_t& s0, uint32_t& s1,
                                                         uint32_t& s2, uint32_t& s3, uint32_t& s4, uint32_t& s5,
                                                         uint32_t& s6, uint32_t& s7) {
  const trellis::LaneBitMeta<kRateCode> meta(lane);
  uint32_t words[trellis::LaneBitMeta<kRateCode>::kLoadWords];
  if ((reinterpret_cast<uintptr_t>(tw) & 3u) == 0) {
    trellis::LoadLaneWordsAligned<kRateCode>(reinterpret_cast<const uint32_t*>(tw), meta, words);
  } else {
    trellis::LoadLaneWordsUnaligned<kRateCode>(tw, meta, words);
  }
  trellis::ExtractTileStates<kRateCode>(words, meta, s0, s1, s2, s3, s4, s5, s6, s7);
}

template <typename CudaT, bool kIsCptc>
__global__ void __launch_bounds__(256, 3) DequantTrellis2DHadamardKernel(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ pre,
    const float* __restrict__ post,
    bool had_in,
    bool had_out,
    int rate_code,
    int tile_words,
    int k,
    int n,
    CudaT* __restrict__ w_out) {
  extern __shared__ float sm[];
  __shared__ int8_t cptc_lut[kIsCptc ? 128 : 1];
  if constexpr (kIsCptc) {
    if (threadIdx.x < 128) {
      cptc_lut[threadIdx.x] = trellis::CptcTableValueDev(static_cast<int>(threadIdx.x));
    }
    __syncthreads();
  }

  const int k_blks = k >> 7;
  const int blk = static_cast<int>(blockIdx.x);
  const int nb = blk / k_blks;
  const int kb = blk - nb * k_blks;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int q = lane & 3;
  const int n_tiles = n >> 4;

  const int nt = nb * 8 + warp;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

#pragma unroll 1
  for (int kt_l = 0; kt_l < 8; ++kt_l) {
    const int64_t tile_idx = static_cast<int64_t>(kb * 8 + kt_l) * n_tiles + nt;
    const uint8_t* tw = codes + tile_idx * tile_words * 4;
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    switch (rate_code) {
      case 1:
        ExtractTileStatesForRate<1>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      case 2:
        ExtractTileStatesForRate<2>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      case 3:
        ExtractTileStatesForRate<3>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      case 4:
        ExtractTileStatesForRate<4>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      case 5:
        ExtractTileStatesForRate<5>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      case 6:
        ExtractTileStatesForRate<6>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      case 7:
        ExtractTileStatesForRate<7>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      case 8:
        ExtractTileStatesForRate<8>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      case 9:
        ExtractTileStatesForRate<9>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      case 10:
        ExtractTileStatesForRate<10>(tw, lane, s0, s1, s2, s3, s4, s5, s6, s7);
        break;
      default:
        break;
    }
    const int c0 = kt_l * 16 + 2 * q;
    if constexpr (kIsCptc) {
      sm[r0 * kDequant2DStride + c0] = static_cast<float>(cptc_lut[trellis::CptcIndex(s0)]);
      sm[r0 * kDequant2DStride + c0 + 1] = static_cast<float>(cptc_lut[trellis::CptcIndex(s1)]);
      sm[r0 * kDequant2DStride + c0 + 8] = static_cast<float>(cptc_lut[trellis::CptcIndex(s2)]);
      sm[r0 * kDequant2DStride + c0 + 9] = static_cast<float>(cptc_lut[trellis::CptcIndex(s3)]);
      sm[r1 * kDequant2DStride + c0] = static_cast<float>(cptc_lut[trellis::CptcIndex(s4)]);
      sm[r1 * kDequant2DStride + c0 + 1] = static_cast<float>(cptc_lut[trellis::CptcIndex(s5)]);
      sm[r1 * kDequant2DStride + c0 + 8] = static_cast<float>(cptc_lut[trellis::CptcIndex(s6)]);
      sm[r1 * kDequant2DStride + c0 + 9] = static_cast<float>(cptc_lut[trellis::CptcIndex(s7)]);
    } else {
      const uint32_t h01 = trellis::DecodeMul1Pair(s0, s1);
      const uint32_t h23 = trellis::DecodeMul1Pair(s2, s3);
      const uint32_t h45 = trellis::DecodeMul1Pair(s4, s5);
      const uint32_t h67 = trellis::DecodeMul1Pair(s6, s7);
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
      const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&h45));
      const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&h67));
      sm[r0 * kDequant2DStride + c0] = f01.x;
      sm[r0 * kDequant2DStride + c0 + 1] = f01.y;
      sm[r0 * kDequant2DStride + c0 + 8] = f23.x;
      sm[r0 * kDequant2DStride + c0 + 9] = f23.y;
      sm[r1 * kDequant2DStride + c0] = f45.x;
      sm[r1 * kDequant2DStride + c0 + 1] = f45.y;
      sm[r1 * kDequant2DStride + c0 + 8] = f67.x;
      sm[r1 * kDequant2DStride + c0 + 9] = f67.y;
    }
  }
  __syncthreads();

  // Step 2: K-dimension Hadamard (if had_in) + pre scale + base weight scale.
  const float base_scale = (kIsCptc ? trellis::kCptcInvScale : 0.25f) * (had_in ? trellis::kInvSqrt128 : 1.0f);
  float su[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int k_idx = kb * 128 + lane + 32 * j;
    su[j] = ((pre != nullptr) ? __ldg(pre + k_idx) : 1.0f) * base_scale;
  }
#pragma unroll 1
  for (int r = warp; r < 128; r += 8) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = sm[r * kDequant2DStride + lane + 32 * j];
    if (had_in) {
      trellis::Hadamard128Warp(v, lane);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) sm[r * kDequant2DStride + lane + 32 * j] = v[j] * su[j];
  }
  __syncthreads();

  // Step 3: N-dimension Hadamard (if had_out) + post scale.
  const float out_norm = had_out ? trellis::kInvSqrt128 : 1.0f;
  float sv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int n_idx = nb * 128 + lane + 32 * j;
    sv[j] = ((post != nullptr) ? __ldg(post + n_idx) : 1.0f) * out_norm;
  }
  if (had_out || post != nullptr) {
#pragma unroll 1
    for (int c = warp; c < 128; c += 8) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = sm[(lane + 32 * j) * kDequant2DStride + c];
      if (had_out) {
        trellis::Hadamard128Warp(v, lane);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) sm[(lane + 32 * j) * kDequant2DStride + c] = v[j] * sv[j];
    }
    __syncthreads();
  }

  // Step 4: Coalesced 8-byte vectorized store to W_eff[N, K].
  const int c0 = lane * 4;
#pragma unroll 1
  for (int r = warp; r < 128; r += 8) {
    CudaT* dst_row = w_out + static_cast<int64_t>(nb * 128 + r) * k + kb * 128 + c0;
    const float f0 = sm[r * kDequant2DStride + c0];
    const float f1 = sm[r * kDequant2DStride + c0 + 1];
    const float f2 = sm[r * kDequant2DStride + c0 + 2];
    const float f3 = sm[r * kDequant2DStride + c0 + 3];
    if constexpr (std::is_same_v<CudaT, __nv_bfloat16>) {
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0, f1);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(f2, f3);
      *reinterpret_cast<uint2*>(dst_row) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    } else {
      const __half2 b0 = __floats2half2_rn(f0, f1);
      const __half2 b1 = __floats2half2_rn(f2, f3);
      *reinterpret_cast<uint2*>(dst_row) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
  }
}

template <auto Kernel>
Status PrepareDequant2DSmem() {
  static std::atomic<bool> configured[64] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 &&
      configured[dev].load(std::memory_order_acquire)) {
    return Status::OK();
  }
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (dev >= 0 && dev < 64 && configured[dev].load(std::memory_order_acquire)) {
    return Status::OK();
  }
  CUDA_RETURN_IF_ERROR(
      cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kDequant2DSmemBytes)));
  CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  if (dev >= 0 && dev < 64) {
    configured[dev].store(true, std::memory_order_release);
  }
  return Status::OK();
}

inline int TrellisTileWordsForRate(int rate_code) {
  if (rate_code >= 1 && rate_code <= 8) return rate_code * 8;
  if (rate_code == 9) return 20;
  if (rate_code == 10) return 28;
  return 0;
}

template <typename CudaT, bool kIsCptc>
Status LaunchDequant2DDispatch(cudaStream_t stream, int rate_code, const uint8_t* codes, const float* pre,
                               const float* post, bool had_in, bool had_out, int k, int n, CudaT* w_out) {
  const int tile_words = TrellisTileWordsForRate(rate_code);
  ORT_RETURN_IF_NOT(tile_words > 0, "Unsupported trellis rate_code: ", rate_code);
  constexpr auto kKernel = DequantTrellis2DHadamardKernel<CudaT, kIsCptc>;
  ORT_RETURN_IF_ERROR(PrepareDequant2DSmem<kKernel>());
  const unsigned int grid = static_cast<unsigned int>((n / 128) * (k / 128));
  kKernel<<<grid, 256, kDequant2DSmemBytes, stream>>>(
      codes, pre, post, had_in, had_out, rate_code, tile_words, k, n, w_out);
  return CUDA_CALL(cudaGetLastError());
}

template <typename CudaT, typename OutT>
Status RunSm90CublasTrellisPrefill(cublasHandle_t cublas, cudaStream_t stream, bool is_cptc, int rate_code,
                                   const uint8_t* codes, const float* pre, const float* post,
                                   bool had_in, bool had_out, int k, int n, int rows,
                                   const CudaT* a, OutT* y, int out_stride, void* ws_aligned) {
  auto* w_eff = reinterpret_cast<CudaT*>(ws_aligned);
  if (is_cptc) {
    ORT_RETURN_IF_ERROR(
        (LaunchDequant2DDispatch<CudaT, true>(stream, rate_code, codes, pre, post, had_in, had_out, k, n, w_eff)));
  } else {
    ORT_RETURN_IF_ERROR(
        (LaunchDequant2DDispatch<CudaT, false>(stream, rate_code, codes, pre, post, had_in, had_out, k, n, w_eff)));
  }
  constexpr cudaDataType_t kInDtype = std::is_same_v<CudaT, __nv_bfloat16> ? CUDA_R_16BF : CUDA_R_16F;
  constexpr cudaDataType_t kOutDtype =
      std::is_same_v<OutT, float> ? CUDA_R_32F : (std::is_same_v<OutT, __nv_bfloat16> ? CUDA_R_16BF : CUDA_R_16F);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha,
      w_eff, kInDtype, k,
      a, kInDtype, k,
      &beta,
      y, kOutDtype, out_stride,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  return Status::OK();
}

trellis::DeviceInfo MakeDeviceInfo(int sm_count, int sm_arch) {
  return trellis::DeviceInfo{sm_count > 0 ? sm_count : 1, sm_arch >= 80 ? sm_arch : 80};
}

trellis::MatrixView MakeMatrixView(const MatMulPackedTrellisParams& p) {
  trellis::MatrixView view{};
  view.codes = p.codes;
  view.pre = p.pre;
  view.post = p.post;
  view.rate_code = p.rate_code;
  view.k = p.k;
  view.n = p.n;
  view.had_in = p.had_in;
  view.had_out = p.had_out;
  view.codebook = p.is_cptc ? trellis::CodebookKind::kCptcInt8 : trellis::CodebookKind::kExl3Mul1;
  return view;
}

trellis::MatrixView MakeGroupMemberView(const MatMulPackedGroupMember& m, int k) {
  trellis::MatrixView view{};
  view.codes = m.codes;
  view.pre = m.pre;
  view.post = m.post;
  view.rate_code = m.rate_code;
  view.k = k;
  view.n = m.n;
  view.had_in = m.had_in;
  view.had_out = m.had_out;
  view.codebook = m.is_cptc ? trellis::CodebookKind::kCptcInt8 : trellis::CodebookKind::kExl3Mul1;
  return view;
}

size_t ComputeChunkWorkspaceBytes(const MatMulPackedTrellisParams& p, int rows) {
  if (rows <= 0) return 0;
  const trellis::DeviceInfo dev = MakeDeviceInfo(p.sm_count, p.sm_arch);
  size_t raw = 0;
  if (rows <= trellis::kMaxGemvRows) {
    raw = trellis::GetGemvWorkspaceBytes(p.k, p.n, rows);
  } else if (p.is_cptc) {
    raw = trellis::GetCptcGemmWorkspaceBytes(dev, p.k, p.n, rows);
  } else {
    raw = trellis::GetGemmWorkspaceBytes(dev, p.k, p.n, rows);
  }
  // The cuBLAS prefill only serves BF16 activations, so the workspace covers both it and the trellis kernels.
  if (CanUseSm90TrellisCublasPrefill(p.sm_arch, p.k, p.n, rows, p.activation_type)) {
    raw = std::max(raw, static_cast<size_t>(p.n) * static_cast<size_t>(p.k) * sizeof(uint16_t));
  }
  return raw > 0 ? (AlignUp256(raw) + size_t{256}) : size_t{0};
}

size_t ComputeGroupChunkWorkspaceBytes(const MatMulPackedGroupParams& p, int rows) {
  if (rows <= 0 || p.count <= 0) return 0;
  const trellis::DeviceInfo dev = MakeDeviceInfo(p.sm_count, p.sm_arch);
  if (rows <= trellis::kMaxGemvRows) {
    trellis::MatrixView views[kMaxTrellisGroupMembers]{};
    for (int i = 0; i < p.count; ++i) {
      views[i] = MakeGroupMemberView(p.members[i], p.k);
    }
    const size_t raw = trellis::GetGemvGroupWorkspaceBytes(p.count, views, rows);
    return raw > 0 ? (AlignUp256(raw) + size_t{256}) : size_t{0};
  }
  size_t max_bytes = 0;
  for (int i = 0; i < p.count; ++i) {
    size_t raw = p.members[i].is_cptc ? trellis::GetCptcGemmWorkspaceBytes(dev, p.k, p.members[i].n, rows)
                                      : trellis::GetGemmWorkspaceBytes(dev, p.k, p.members[i].n, rows);
    if (CanUseSm90TrellisCublasPrefill(p.sm_arch, p.k, p.members[i].n, rows, p.members[i].activation_type)) {
      raw = std::max(raw, static_cast<size_t>(p.members[i].n) * static_cast<size_t>(p.k) * sizeof(uint16_t));
    }
    if (raw == 0) return 0;
    max_bytes = std::max(max_bytes, raw);
  }
  return max_bytes > 0 ? (AlignUp256(max_bytes) + size_t{256}) : size_t{0};
}

template <typename CudaT, typename OutT>
Status DispatchMatMulPackedExl3(
    cublasHandle_t cublas,
    cudaStream_t stream,
    const CudaT* a,
    const MatMulPackedTrellisParams& p,
    void* scratch_w,
    size_t scratch_bytes,
    OutT* y,
    int64_t m) {
  if (m == 0) return Status::OK();
  size_t required_bytes = 0;
  ORT_RETURN_IF_ERROR(GetMatMulPackedTrellisWorkspaceBytes(p, m, required_bytes));
  ORT_RETURN_IF_NOT(scratch_w != nullptr && scratch_bytes >= required_bytes,
                    "MatMulPacked EXL3 scratch workspace is smaller than required");
  char* ws_aligned = AlignPtr256(scratch_w);
  const size_t ws_usable = scratch_bytes - static_cast<size_t>(ws_aligned - static_cast<char*>(scratch_w));

  const trellis::DeviceInfo dev = MakeDeviceInfo(p.sm_count, p.sm_arch);
  const trellis::MatrixView mat = MakeMatrixView(p);
  constexpr trellis::ElementType kInType =
      std::is_same_v<CudaT, __nv_bfloat16> ? trellis::ElementType::kBFloat16 : trellis::ElementType::kFloat16;
  constexpr trellis::ElementType kOutType =
      std::is_same_v<OutT, float>
          ? trellis::ElementType::kFloat32
          : (std::is_same_v<OutT, __nv_bfloat16> ? trellis::ElementType::kBFloat16 : trellis::ElementType::kFloat16);
  const trellis::EpilogueParams epilogue{p.activation_type, p.softcap, kInType};
  // The cuBLAS prefill folds the FP32 pre/post scales into a materialized 16-bit weight; only BF16 keeps FP32 range
  // there, so FP16 activations use the trellis kernels, which apply the scales in FP32.
  constexpr bool kCublasPrefillType = std::is_same_v<CudaT, __nv_bfloat16>;

  constexpr int64_t kMaxChunkRows = 65535;
  for (int64_t m0 = 0; m0 < m; m0 += kMaxChunkRows) {
    const int chunk = static_cast<int>(std::min<int64_t>(kMaxChunkRows, m - m0));
    const CudaT* a_chunk = a + m0 * static_cast<int64_t>(p.k);
    OutT* y_chunk = y + m0 * static_cast<int64_t>(p.n);
    if (kCublasPrefillType && cublas != nullptr &&
        CanUseSm90TrellisCublasPrefill(p.sm_arch, p.k, p.n, chunk, p.activation_type)) {
      ORT_RETURN_IF_ERROR((RunSm90CublasTrellisPrefill<CudaT, OutT>(
          cublas, stream, p.is_cptc, p.rate_code, p.codes, p.pre, p.post, p.had_in, p.had_out,
          p.k, p.n, chunk, a_chunk, y_chunk, p.n, ws_aligned)));
    } else if (chunk <= trellis::kMaxGemvRows) {
      ORT_RETURN_IF_ERROR(trellis::LaunchGemv(stream, dev, mat, a_chunk, kInType, p.k, chunk, y_chunk, kOutType, p.n,
                                              epilogue, ws_aligned, ws_usable));
    } else if (p.is_cptc) {
      ORT_RETURN_IF_ERROR(trellis::LaunchCptcGemm(stream, dev, mat, a_chunk, kInType, p.k, chunk, y_chunk, kOutType, p.n,
                                                  epilogue, ws_aligned, ws_usable));
    } else {
      ORT_RETURN_IF_ERROR(trellis::LaunchGemm(stream, dev, mat, a_chunk, kInType, p.k, chunk, y_chunk, kOutType, p.n,
                                              epilogue, ws_aligned, ws_usable));
    }
  }
  return Status::OK();
}

template <typename CudaT>
Status DispatchMatMulPackedExl3Group(
    cublasHandle_t cublas,
    cudaStream_t stream,
    const CudaT* a,
    const MatMulPackedGroupParams& p,
    void* scratch_w,
    size_t scratch_bytes,
    void* const* outputs,
    int64_t m) {
  if (m == 0) return Status::OK();
  size_t required_bytes = 0;
  ORT_RETURN_IF_ERROR(GetMatMulPackedGroupWorkspaceBytes(p, m, required_bytes));
  ORT_RETURN_IF_NOT(scratch_w != nullptr && scratch_bytes >= required_bytes,
                    "MatMulPackedGroup scratch workspace is smaller than required");
  char* ws_aligned = AlignPtr256(scratch_w);
  const size_t ws_usable = scratch_bytes - static_cast<size_t>(ws_aligned - static_cast<char*>(scratch_w));

  const trellis::DeviceInfo dev = MakeDeviceInfo(p.sm_count, p.sm_arch);
  constexpr trellis::ElementType kType =
      std::is_same_v<CudaT, __nv_bfloat16> ? trellis::ElementType::kBFloat16 : trellis::ElementType::kFloat16;
  // See DispatchMatMulPackedExl3: the cuBLAS prefill is range-safe only for BF16 weights.
  constexpr bool kCublasPrefillType = std::is_same_v<CudaT, __nv_bfloat16>;

  trellis::MatrixView views[kMaxTrellisGroupMembers]{};
  trellis::EpilogueParams epilogues[kMaxTrellisGroupMembers]{};
  int64_t out_strides[kMaxTrellisGroupMembers]{};
  for (int i = 0; i < p.count; ++i) {
    views[i] = MakeGroupMemberView(p.members[i], p.k);
    epilogues[i] = trellis::EpilogueParams{p.members[i].activation_type, 0.0f, kType};
    out_strides[i] = p.members[i].out_stride;
  }

  constexpr int64_t kMaxChunkRows = 65535;
  for (int64_t m0 = 0; m0 < m; m0 += kMaxChunkRows) {
    const int chunk = static_cast<int>(std::min<int64_t>(kMaxChunkRows, m - m0));
    const CudaT* a_chunk = a + m0 * static_cast<int64_t>(p.k);

    void* outs[kMaxTrellisGroupMembers]{};
    for (int i = 0; i < p.count; ++i) {
      const auto& gm = p.members[i];
      CudaT* out_base = static_cast<CudaT*>(outputs[gm.output_index]);
      outs[i] = out_base + m0 * static_cast<int64_t>(gm.out_stride) + gm.col_offset;
    }

    if (chunk <= trellis::kMaxGemvRows) {
      ORT_RETURN_IF_ERROR(trellis::LaunchGemvGroup(stream, dev, p.count, views, a_chunk, kType, p.k, chunk, outs, kType,
                                                   out_strides, ws_aligned, ws_usable, epilogues));
    } else {
      for (int i = 0; i < p.count; ++i) {
        const auto& gm = p.members[i];
        if (kCublasPrefillType && cublas != nullptr &&
            CanUseSm90TrellisCublasPrefill(p.sm_arch, p.k, gm.n, chunk, gm.activation_type)) {
          ORT_RETURN_IF_ERROR((RunSm90CublasTrellisPrefill<CudaT, CudaT>(
              cublas, stream, gm.is_cptc, gm.rate_code, gm.codes, gm.pre, gm.post, gm.had_in, gm.had_out,
              p.k, gm.n, chunk, a_chunk, static_cast<CudaT*>(outs[i]), static_cast<int>(out_strides[i]), ws_aligned)));
        } else if (gm.is_cptc) {
          ORT_RETURN_IF_ERROR(trellis::LaunchCptcGemm(stream, dev, views[i], a_chunk, kType, p.k, chunk, outs[i], kType,
                                                      out_strides[i], epilogues[i], ws_aligned, ws_usable));
        } else {
          ORT_RETURN_IF_ERROR(trellis::LaunchGemm(stream, dev, views[i], a_chunk, kType, p.k, chunk, outs[i], kType,
                                                  out_strides[i], epilogues[i], ws_aligned, ws_usable));
        }
      }
    }
  }
  return Status::OK();
}

}  // namespace

Status GetMatMulPackedTrellisKernelSupport(int device_id, bool& supported) {
  return trellis::CheckKernelPtxSupport(device_id, supported);
}

Status GetMatMulPackedTrellisWorkspaceBytes(const MatMulPackedTrellisParams& params, int64_t m,
                                            size_t& workspace_bytes) {
  if (m == 0) {
    workspace_bytes = 0;
    return Status::OK();
  }
  constexpr int64_t kMaxChunkRows = 65535;
  const int main_rows = static_cast<int>(std::min<int64_t>(m, kMaxChunkRows));
  const size_t main_bytes = ComputeChunkWorkspaceBytes(params, main_rows);
  const int64_t remainder = m % kMaxChunkRows;
  const size_t tail_bytes =
      (m > kMaxChunkRows && remainder > 0) ? ComputeChunkWorkspaceBytes(params, static_cast<int>(remainder)) : 0;
  workspace_bytes = std::max(main_bytes, tail_bytes);
  ORT_RETURN_IF_NOT(main_bytes > 0 && (m <= kMaxChunkRows || remainder == 0 || tail_bytes > 0) &&
                        workspace_bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()),
                    "MatMulPacked EXL3 workspace size computation failed");
  return Status::OK();
}

Status LaunchMatMulPackedTrellisCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedTrellisParams& params,
    void* scratch_w,
    size_t scratch_bytes,
    void* y,
    int64_t m) {
  if (is_bf16) {
    if (params.output_float) {
      return DispatchMatMulPackedExl3<__nv_bfloat16, float>(
          cublas, stream, static_cast<const __nv_bfloat16*>(a), params, scratch_w, scratch_bytes,
          static_cast<float*>(y), m);
    }
    return DispatchMatMulPackedExl3<__nv_bfloat16, __nv_bfloat16>(
        cublas, stream, static_cast<const __nv_bfloat16*>(a), params, scratch_w, scratch_bytes,
        static_cast<__nv_bfloat16*>(y), m);
  }
  if (params.output_float) {
    return DispatchMatMulPackedExl3<half, float>(
        cublas, stream, static_cast<const half*>(a), params, scratch_w, scratch_bytes, static_cast<float*>(y), m);
  }
  return DispatchMatMulPackedExl3<half, half>(
      cublas, stream, static_cast<const half*>(a), params, scratch_w, scratch_bytes, static_cast<half*>(y), m);
}

Status GetMatMulPackedGroupWorkspaceBytes(
    const MatMulPackedGroupParams& params, int64_t m, size_t& workspace_bytes) {
  if (m == 0) {
    workspace_bytes = 0;
    return Status::OK();
  }
  constexpr int64_t kMaxChunkRows = 65535;
  const int main_rows = static_cast<int>(std::min<int64_t>(m, kMaxChunkRows));
  const size_t main_bytes = ComputeGroupChunkWorkspaceBytes(params, main_rows);
  const int64_t remainder = m % kMaxChunkRows;
  const size_t tail_bytes =
      (m > kMaxChunkRows && remainder > 0) ? ComputeGroupChunkWorkspaceBytes(params, static_cast<int>(remainder)) : 0;
  workspace_bytes = std::max(main_bytes, tail_bytes);
  ORT_RETURN_IF_NOT(main_bytes > 0 && (m <= kMaxChunkRows || remainder == 0 || tail_bytes > 0) &&
                        workspace_bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()),
                    "MatMulPackedGroup workspace size computation failed");
  return Status::OK();
}

Status LaunchMatMulPackedGroupCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedGroupParams& params,
    void* scratch_w,
    size_t scratch_bytes,
    void* const* outputs,
    int64_t m) {
  if (is_bf16) {
    return DispatchMatMulPackedExl3Group<__nv_bfloat16>(
        cublas, stream, static_cast<const __nv_bfloat16*>(a), params, scratch_w, scratch_bytes, outputs, m);
  }
  return DispatchMatMulPackedExl3Group<half>(
      cublas, stream, static_cast<const half*>(a), params, scratch_w, scratch_bytes, outputs, m);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
#endif  // USE_TRELLIS
