/*
 * Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/details.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/fp8_prefill.cuh"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/int8_tc_gemv.cuh"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/overlap_launch.cuh"
#include "contrib_ops/cuda/math/swiglu_activation.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"
#include "core/common/common.h"
#include "core/providers/cuda/shared_inc/cuda_utils.h"

#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace onnxruntime::llm {
namespace kernels {
namespace fpA_intB_gemv {

// This code are only relevant for CUDA architectures where the fpA_intB_gemv is intended to run (sm_75 and above).
// Therefore, we conditionally compile this block only when __CUDA_ARCH__ >= 750.
// This prevents compilation errors that half2 requires target sm_53 or higher.
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)) || !defined(__CUDA_ARCH__)

template <typename DetailsA>
struct MathWrapper {
};

template <>
struct MathWrapper<FP16DetailsA> {
  using Type = typename FP16DetailsA::Type;
  using Type2 = typename FP16DetailsA::Type2;

  __device__ __forceinline__ static Type2 to_vec2(Type const& v) {
    return __half2half2(v);
  }

  __device__ __forceinline__ static float2 to_float2(Type2 const& v) {
    return __half22float2(v);
  }

  __device__ __forceinline__ static Type2 fma2(Type2 const& a, Type2 const& b, Type2 const& c) {
    return __hfma2(a, b, c);
  }

  __device__ __forceinline__ static Type2 mul2(Type2 const& a, Type2 const& b) {
    return __hmul2(a, b);
  }
};

template <>
struct MathWrapper<BF16DetailsA> {
  using Type = typename BF16DetailsA::Type;
  using Type2 = typename BF16DetailsA::Type2;

  __device__ __forceinline__ static Type2 to_vec2(Type const& v) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    return __bfloat162bfloat162(v);
#else
    uint32_t val = 0;
    Type2 ret = reinterpret_cast<Type2&>(val);
    return ret;
#endif
  }

  __device__ __forceinline__ static float2 to_float2(Type2 const& v) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    return __bfloat1622float2(v);
#else
    return float2{0.f, 0.f};
#endif
  }

  __device__ __forceinline__ static Type2 fma2(Type2 const& a, Type2 const& b, Type2 const& c) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    return __hfma2(a, b, c);
#else
    return to_vec2(static_cast<Type>(0.f));
#endif
  }

  __device__ __forceinline__ static Type2 mul2(Type2 const& a, Type2 const& b) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    return __hmul2(a, b);
#else
    return to_vec2(static_cast<Type>(0.f));
#endif
  }
};

template <typename Details, int M, int K, bool Enable>
__device__ __forceinline__ void apply_scale(void* act, void* act_scale) {
  using Type2 = typename MathWrapper<typename Details::TypeDetailsA>::Type2;
  static_assert(K % 2 == 0);
  [[maybe_unused]] static constexpr int VecK = K / 2;
  if constexpr (Enable) {
    Type2* pa = reinterpret_cast<Type2*>(act);
    Type2* pb = reinterpret_cast<Type2*>(act_scale);
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int k = 0; k < VecK; ++k) {
        pa[m * VecK + k] = MathWrapper<typename Details::TypeDetailsA>::mul2(pa[m * VecK + k], pb[k]);
      }
    }
  }
}

template <typename Details, int N, int K, bool EnableZero, bool ApplyAlphaInAdvance>
__device__ __forceinline__ void dequantize(void* w, void* quantized_w, void* scales, void* zeros, float alpha) {
  using Type = typename MathWrapper<typename Details::TypeDetailsA>::Type;
  using Type2 = typename MathWrapper<typename Details::TypeDetailsA>::Type2;
  using Converter = typename ConverterWrapper<Details>::Converter;
  static_assert(K % 2 == 0);
  static constexpr int VecK = K / 2;
#pragma unroll
  for (int n = 0; n < N; ++n) {
    Converter::convert<K>(reinterpret_cast<uint8_t*>(quantized_w) + n * K / Details::kElemsPerByteW,
                          reinterpret_cast<Type*>(w) + n * K);
    Type2 vec_scale, vec_zero;
    if constexpr (ApplyAlphaInAdvance) {
      // For W4A8, we assume scales/zero is always half data type, no matter activation dtype is bf16 or fp16
      Type scales_ = static_cast<float>(reinterpret_cast<half*>(scales)[n]) * alpha;
      vec_scale = MathWrapper<typename Details::TypeDetailsA>::to_vec2(scales_);
      vec_zero = MathWrapper<typename Details::TypeDetailsA>::to_vec2(static_cast<Type>(0.f));
      if constexpr (EnableZero) {
        vec_zero = MathWrapper<typename Details::TypeDetailsA>::to_vec2(
            static_cast<float>(reinterpret_cast<half*>(zeros)[n]) * alpha);
      }
    } else {
      vec_scale = MathWrapper<typename Details::TypeDetailsA>::to_vec2(reinterpret_cast<Type*>(scales)[n]);
      vec_zero = MathWrapper<typename Details::TypeDetailsA>::to_vec2(static_cast<Type>(0.f));
      if constexpr (EnableZero) {
        vec_zero = MathWrapper<typename Details::TypeDetailsA>::to_vec2(reinterpret_cast<Type*>(zeros)[n]);
      }
    }
#pragma unroll
    for (int k = 0; k < VecK; ++k) {
      reinterpret_cast<Type2*>(w)[n * VecK + k] = MathWrapper<typename Details::TypeDetailsA>::fma2(
          reinterpret_cast<Type2*>(w)[n * VecK + k], vec_scale, vec_zero);
    }
  }
}

template <typename Details, int K>
__device__ __forceinline__ void pack_to_vec2(void* dst, void* src, int n) {
  using Type = typename MathWrapper<typename Details::TypeDetailsA>::Type;
  typename Details::LayoutDetails::Mapper mapper;
  int n0 = n & ~0x1, n1 = n & 0x1;
  for (int k = 0; k < K; ++k) {
    int physical_idx = mapper(k);
    reinterpret_cast<Type*>(dst)[n0 * K + k * 2 + n1] = reinterpret_cast<Type*>(src)[physical_idx];
  }
}

template <typename Details, int M, int N, int K,
          typename AccT = typename MathWrapper<typename Details::TypeDetailsA>::Type>
__device__ __forceinline__ void mma(void* acc, void* w_pack2, void* act) {
  using Type = typename MathWrapper<typename Details::TypeDetailsA>::Type;
  using Type2 = typename MathWrapper<typename Details::TypeDetailsA>::Type2;
  static_assert(N % 2 == 0);
  static constexpr int VecN = N / 2;
  if constexpr (std::is_same_v<AccT, float>) {
    // fp32 accumulation: keep the per-thread K-dimension dot product in float to avoid
    // the precision loss of accumulating a long chain in 16-bit (especially bf16).
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int n = 0; n < VecN; ++n) {
        float2 acc2 = reinterpret_cast<float2*>(acc)[m * VecN + n];
#pragma unroll
        for (int k = 0; k < K; ++k) {
          float const a = static_cast<float>(reinterpret_cast<Type*>(act)[m * K + k]);
          float2 const w = MathWrapper<typename Details::TypeDetailsA>::to_float2(
              reinterpret_cast<Type2*>(w_pack2)[n * K + k]);
          acc2.x += w.x * a;
          acc2.y += w.y * a;
        }
        reinterpret_cast<float2*>(acc)[m * VecN + n] = acc2;
      }
    }
  } else {
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int n = 0; n < VecN; ++n) {
#pragma unroll
        for (int k = 0; k < K; ++k) {
          reinterpret_cast<Type2*>(acc)[m * VecN + n] = MathWrapper<typename Details::TypeDetailsA>::fma2(
              reinterpret_cast<Type2*>(w_pack2)[n * K + k],
              MathWrapper<typename Details::TypeDetailsA>::to_vec2(reinterpret_cast<Type*>(act)[m * K + k]),
              reinterpret_cast<Type2*>(acc)[m * VecN + n]);
        }
      }
    }
  }
}

// Reduces the per-lane partial dot product across the lanes that share an output column.
//
// A lane's column is ((tid / ThreadsPerInterleavedTile) % Interleave), so the lane-id bits in
// [ThreadsPerInterleavedTile, ThreadsPerInterleavedTile * Interleave) select the column and must
// NOT be summed across; every other bit is a K offset and must be. Descending masks keep the
// float accumulation order of the hand-written Interleave in {1,2,4} sequence this replaces.
template <int Interleave, int ThreadsPerInterleavedTile, typename T>
__device__ __forceinline__ T warp_reduce_sum(T& val) {
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    if (mask < ThreadsPerInterleavedTile || mask >= ThreadsPerInterleavedTile * Interleave) {
      val += __shfl_xor_sync(~0, val, mask);
    }
  }
  return val;
}

template <typename Details, int CtaM, int CtaN, int Threads, bool EnableBias, bool ApplyAlphaInAdvance,
          typename AccT = typename MathWrapper<typename Details::TypeDetailsA>::Type,
          bool RoundInt2ProjectionBeforeBias = false>
__device__ __forceinline__ void epilogue(void* out, int stride, void* tile_acc, void* bias, float alpha,
                                         bool swiglu = false) {
  using Type = typename MathWrapper<typename Details::TypeDetailsA>::Type;
  static constexpr int Interleave = Details::kInterleave;
  static constexpr int ThreadsPerInterleavedTile = Details::kThreadsPerInterleavedTile;
  static constexpr int WarpSize = Details::kWarpSize;
  static constexpr int WarpNum = Threads / WarpSize;
  static_assert(Threads % WarpSize == 0);
  __shared__ float shmem[CtaM * CtaN * Interleave * WarpNum];
  int tid = threadIdx.x;
  int warp_id = tid / WarpSize, lane_id = tid % WarpSize;
#pragma unroll
  for (int m = 0; m < CtaM; ++m) {
#pragma unroll
    for (int n = 0; n < CtaN; ++n) {
      float v = static_cast<float>(reinterpret_cast<AccT*>(tile_acc)[m * CtaN + n]);
      v = warp_reduce_sum<Interleave, ThreadsPerInterleavedTile>(v);
      if (lane_id < Interleave * ThreadsPerInterleavedTile && lane_id % ThreadsPerInterleavedTile == 0) {
        shmem[warp_id * CtaM * CtaN * Interleave + m * CtaN * Interleave + n * Interleave + lane_id / ThreadsPerInterleavedTile] = v;
      }
    }
  }
  __syncthreads();
  if constexpr (!EnableBias && !RoundInt2ProjectionBeforeBias && (CtaN * Interleave) % 8 == 0) {
    if (swiglu) {
      // Blocks of 4 gate and 4 up columns: output column 4 j + i = SwiGLU(column 8 j + i, column 8 j + 4 + i), each
      // rounded to the activation type first like a separate MatMulNBits + SwiGLU. `out` is the half-width row base.
      constexpr int Half = CtaN * Interleave / 2;
      for (int ii = tid; ii < CtaM * Half; ii += Threads) {
        const int m = ii / Half, o = ii % Half;
        const int gate = (o >> 2) * 8 + (o & 3);
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int jj = 0; jj < WarpNum; ++jj) {
          g += shmem[jj * CtaM * CtaN * Interleave + m * CtaN * Interleave + gate];
          u += shmem[jj * CtaM * CtaN * Interleave + m * CtaN * Interleave + gate + 4];
        }
        const float g_t = static_cast<float>(static_cast<Type>(ApplyAlphaInAdvance ? g : alpha * g));
        const float u_t = static_cast<float>(static_cast<Type>(ApplyAlphaInAdvance ? u : alpha * u));
        reinterpret_cast<Type*>(out)[m * stride + o] = static_cast<Type>(
            onnxruntime::contrib::cuda::SwiGluActivation<Type>(g_t, u_t, 0.f, 1.f, 0.f));
      }
      return;
    }
  }
#pragma unroll
  for (int ii = tid; ii < CtaM * CtaN * Interleave; ii += Threads) {
    int m = ii / (CtaN * Interleave), n = ii % (CtaN * Interleave);
    float val = 0.f, v_bias = 0.f;
    if constexpr (EnableBias) {
      v_bias = static_cast<float>(reinterpret_cast<Type*>(bias)[n]);
    }
#pragma unroll
    for (int jj = 0; jj < WarpNum; ++jj) {
      val += shmem[jj * CtaM * CtaN * Interleave + ii];
    }
    if constexpr (RoundInt2ProjectionBeforeBias && Details::TypeDetailsW::kElemBits == 2) {
      // Match the INT2 grouped-prefill boundary: round the projection to the activation type before adding bias.
      val = static_cast<float>(static_cast<Type>(val));
    }
    if constexpr (ApplyAlphaInAdvance) {
      reinterpret_cast<Type*>(out)[m * stride + n] = static_cast<Type>(val + v_bias);
    } else {
      reinterpret_cast<Type*>(out)[m * stride + n] = static_cast<Type>(alpha * val + v_bias);
    }
  }
}

template <int N, typename T>
__device__ __forceinline__ void fill(void* tile, T v) {
#pragma unroll
  for (int ii = 0; ii < N; ++ii) {
    reinterpret_cast<T*>(tile)[ii] = v;
  }
}
#endif  // (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)) || !defined(__CUDA_ARCH__)

template <typename Details, int CtaM, int CtaN, int Threads, int GroupSize, bool EnableActScale, bool EnableZero,
          bool EnableBias, bool ApplyAlphaInAdvance, typename TypeA = typename Details::TypeDetailsA::Type>
__global__ void kernel(TypeA* act, TypeA* act_scale, uint8_t* weight, TypeA* scales, TypeA* zeros, TypeA* bias,
                       TypeA* out, float alpha, int m, int n, int k, bool swiglu = false) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  // Lets a programmatic-dependent-launch successor (the hyper-connection down kernel) start and prefetch its constant
  // weights while this kernel runs; it reads our output only after griddepcontrol.wait. No-op for plain launches.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750))
  // Under programmatic dependent launch, pull this block's first weight tile toward L2 while the producer of the
  // activations finishes, then wait for it (a no-op for a plain launch).
#if (__CUDA_ARCH__ >= 900)
  {
    constexpr int kPrefetchBytes = Details::kStepK * Threads / Details::kElemsPerByteW;
    const int64_t first = static_cast<int64_t>(blockIdx.y) * CtaN * k * Details::kInterleave / Details::kElemsPerByteW;
    const int64_t row_bytes = static_cast<int64_t>(k) * Details::kInterleave / Details::kElemsPerByteW;
    for (int i = 0; i < CtaN; ++i) {
      const int64_t off = first + i * row_bytes + static_cast<int64_t>(threadIdx.x) * 128;
      if (threadIdx.x * 128 < kPrefetchBytes) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(weight + off));
      }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif
  // ArgType          ArgName          DataType           Shape                 Layout
  // input            act              fp16/bf16          [m, k]                RowMajor
  // input            act_scale        fp16/bf16          [1, k]                RowMajor
  // input            weight           int4b/int8b        [k, n]                ColumnMajor or ColumnMajorInterleaved
  // input            scales           fp16/bf16          [k / GroupSize, n]    RowMajor
  // input            zeros            fp16/bf16          [k / GroupSize, n]    RowMajor
  // input            bias             fp16/bf16          [1, n]                RowMajor
  // output           out              fp16/bf16          [m, n]                RowMajor

  using AccessTypeA = typename Details::AccessTypeA;
  using AccessTypeW = typename Details::AccessTypeW;

  static constexpr bool Mandatory = true;
  static constexpr int StepK = Details::kStepK;
  static constexpr int CtaK = StepK * Threads;
  static_assert(CtaN % 2 == 0);
  if constexpr (GroupSize != 0) {
    static_assert((CtaK / Details::kInterleave) % GroupSize == 0);
    // One scale per thread covers its whole StepK run of weights.
    static_assert(GroupSize % StepK == 0);
  }

  int const origin_k = k, interleaved_k = k * Details::kInterleave;

  int const tile_id_m = blockIdx.x, tile_id_n = blockIdx.y, tid = threadIdx.x;
  int const offset_m = tile_id_m * CtaM, interleaved_offset_n = tile_id_n * CtaN;
  int const real_offset_n = interleaved_offset_n * Details::kInterleave + ((tid * StepK / Details::LayoutDetails::kTileSize) % Details::kInterleave);
  int const real_offset_k = (tid * StepK / (Details::kInterleave * Details::LayoutDetails::kTileSize)) * Details::LayoutDetails::kTileSize + ((tid * StepK) % Details::LayoutDetails::kTileSize);

  GMemIterator<Mandatory, AccessTypeA, CtaM, Details::kAccessNumA, TypeA> act_iterator(
      act, offset_m * origin_k + real_offset_k, CtaK / Details::kInterleave, origin_k);
  GMemIterator<EnableActScale, AccessTypeA, 1, Details::kAccessNumA, TypeA> act_scale_iterator(
      act_scale, real_offset_k, CtaK / Details::kInterleave, 0);
  GMemIterator<Mandatory, AccessTypeW, CtaN, Details::kAccessNumW, uint8_t> weight_iterator(
      weight,
      (interleaved_offset_n * interleaved_k + tid * StepK) / Details::kElemsPerByteW, CtaK / Details::kElemsPerByteW,
      interleaved_k / Details::kElemsPerByteW);

  // Kept as CtaN scalar loads rather than the vectorized ScalesAccess/load_scales form used by
  // the FP4 MoE GEMV: that form needs kInterleave == 1 to make the CtaN scales contiguous, and
  // every layout reaching this dense kernel is ColumnMajorInterleaved (kInterleave 2, 4 or 8).
  GMemIterator<Mandatory, TypeA, CtaN, 1, TypeA> scales_iterator(
      scales,
      (GroupSize != 0 ? real_offset_k / GroupSize * n : 0) + real_offset_n,
      (GroupSize != 0 ? CtaK / Details::kInterleave / GroupSize * n : 0), Details::kInterleave);

  GMemIterator<EnableZero, TypeA, CtaN, 1, TypeA> zeros_iterator(
      zeros,
      (GroupSize != 0 ? real_offset_k / GroupSize * n : 0) + real_offset_n,
      (GroupSize != 0 ? CtaK / Details::kInterleave / GroupSize * n : 0), Details::kInterleave);

  if (swiglu) {
    out += offset_m * (n / 2) + tile_id_n * CtaN * Details::kInterleave / 2;
  } else {
    out += offset_m * n + tile_id_n * CtaN * Details::kInterleave;
  }
  if constexpr (EnableBias) {
    bias += tile_id_n * CtaN * Details::kInterleave;
  }

  TypeA tile_acc[CtaM * CtaN];
  fill<CtaM * CtaN>(tile_acc, static_cast<TypeA>(0.f));

  for (int idx_k = tid * StepK, iter = 0; idx_k < interleaved_k; idx_k += CtaK, ++iter) {
    TypeA vec_act_scale[StepK];
    TypeA vec_scale[CtaN], vec_zero[CtaN];
    TypeA tile_a[StepK], tile_w[StepK], tile_w_pack2[CtaN * StepK];
    uint8_t tile_w_quantized[StepK / Details::kElemsPerByteW];
#pragma unroll
    for (int i = 0; i < CtaN; ++i) {
      scales_iterator.load(vec_scale + i, iter, i);
      zeros_iterator.load(vec_zero + i, iter, i);
    }
    act_scale_iterator.load(vec_act_scale, iter);
#pragma unroll
    for (int i = 0; i < CtaN; ++i) {
      weight_iterator.load(tile_w_quantized, iter, i);
      dequantize<Details, 1, StepK, EnableZero, ApplyAlphaInAdvance>(
          tile_w, tile_w_quantized, vec_scale + i, vec_zero + i, alpha);
      pack_to_vec2<Details, StepK>(tile_w_pack2, tile_w, i);
    }
#pragma unroll
    for (int i = 0; i < CtaM; ++i) {
      act_iterator.load(tile_a, iter, i);
      apply_scale<Details, 1, StepK, EnableActScale>(tile_a, vec_act_scale);
      mma<Details, 1, CtaN, StepK>(tile_acc + i * CtaN, tile_w_pack2, tile_a);
    }
  }
  epilogue<Details, CtaM, CtaN, Threads, EnableBias, ApplyAlphaInAdvance>(out, swiglu ? n / 2 : n, tile_acc, bias,
                                                                          alpha, swiglu);
#endif
}

// Dequantizes scale-only groupwise weights in the interleaved layout of Details into a row-major [n_cols, k] matrix of
// the activation type, so that a large-M product can run as one cuBLAS GEMM. The indexing mirrors `kernel` above, so
// out[c][j] is exactly the weight that the GEMV multiplies with activation j of output column c, and the value is
// rounded the same way (converter output times the scale in the activation type). `weight` and `scales` point at the
// first column of a slice of whole blocks (CtaN * kInterleave columns); `scales` keeps the row stride scale_stride.
// With Fp8Out, out is [n_cols, k] FP8 E4M3 bytes instead: each weight (rounded as above) times col_inv_scale[c], a
// power of two, rounded to E4M3 (saturating).
template <typename Details, int CtaN, int Threads, int GroupSize, bool Fp8Out = false,
          typename TypeA = typename Details::TypeDetailsA::Type>
__global__ void __launch_bounds__(Threads)
    dequantize_kernel(const uint8_t* __restrict__ weight, const TypeA* __restrict__ scales, void* __restrict__ out,
                      const float* __restrict__ col_inv_scale, int scale_stride, int k) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
  using AccessTypeW = typename Details::AccessTypeW;
  static constexpr int StepK = Details::kStepK;
  static constexpr int CtaK = StepK * Threads;
  static constexpr int kBytesW = StepK / Details::kElemsPerByteW;
  static constexpr int kTile = Details::LayoutDetails::kTileSize;
  static_assert((CtaK / Details::kInterleave) % GroupSize == 0 && GroupSize % StepK == 0);
  static_assert(kBytesW % sizeof(AccessTypeW) == 0 && (StepK * sizeof(TypeA)) % 16 == 0);
  static_assert(!Fp8Out || StepK % 16 == 0);
  typename Details::LayoutDetails::Mapper mapper;
  const int interleaved_k = k * Details::kInterleave;
  const int tid = threadIdx.x;
  const int interleaved_offset_n = blockIdx.x * CtaN;
  const int real_offset_n = interleaved_offset_n * Details::kInterleave + ((tid * StepK / kTile) % Details::kInterleave);
  const int real_offset_k = (tid * StepK / (Details::kInterleave * kTile)) * kTile + ((tid * StepK) % kTile);
  for (int idx_k = tid * StepK, iter = 0; idx_k < interleaved_k; idx_k += CtaK, ++iter) {
    const int k0 = real_offset_k + iter * (CtaK / Details::kInterleave);
#pragma unroll
    for (int i = 0; i < CtaN; ++i) {
      const int col = real_offset_n + i * Details::kInterleave;
      alignas(16) uint8_t quantized[kBytesW];
      const AccessTypeW* src = reinterpret_cast<const AccessTypeW*>(
          weight + (static_cast<int64_t>(interleaved_offset_n + i) * interleaved_k + idx_k) / Details::kElemsPerByteW);
#pragma unroll
      for (int a = 0; a < static_cast<int>(kBytesW / sizeof(AccessTypeW)); ++a) {
        reinterpret_cast<AccessTypeW*>(quantized)[a] = src[a];
      }
      TypeA scale = scales[static_cast<int64_t>(k0 / GroupSize) * scale_stride + col];
      TypeA w[StepK];
      dequantize<Details, 1, StepK, false, false>(w, quantized, &scale, nullptr, 1.f);
      alignas(16) TypeA ordered[StepK];
#pragma unroll
      for (int j = 0; j < StepK; ++j) {
        ordered[j] = w[mapper(j)];
      }
      if constexpr (Fp8Out) {
        const float inv = col_inv_scale[col];
        alignas(16) uint32_t packed[StepK / 4];
#pragma unroll
        for (int j = 0; j < StepK / 4; ++j) {
          packed[j] = fp8::PackE4M3x4(static_cast<float>(ordered[4 * j]), static_cast<float>(ordered[4 * j + 1]),
                                      static_cast<float>(ordered[4 * j + 2]), static_cast<float>(ordered[4 * j + 3]),
                                      inv);
        }
        uint4* dst = reinterpret_cast<uint4*>(static_cast<uint8_t*>(out) + static_cast<int64_t>(col) * k + k0);
#pragma unroll
        for (int v = 0; v < StepK / 16; ++v) {
          dst[v] = reinterpret_cast<const uint4*>(packed)[v];
        }
      } else {
        uint4* dst = reinterpret_cast<uint4*>(static_cast<TypeA*>(out) + static_cast<int64_t>(col) * k + k0);
#pragma unroll
        for (int v = 0; v < static_cast<int>(StepK * sizeof(TypeA) / 16); ++v) {
          dst[v] = reinterpret_cast<const uint4*>(ordered)[v];
        }
      }
    }
  }
#endif
}

// Columns per block of dequantize_kernel launches (a slice must hold whole blocks).
template <typename Details>
constexpr int dequantize_block_columns() {
  return 4 * Details::kInterleave;
}

// With a non-null col_inv_scale, writes FP8 E4M3 (dequantize_kernel's Fp8Out) instead of the activation type.
template <typename Details>
bool launch_dequantize_interleaved(const void* weight, const void* scales, void* out, int n_cols, int k,
                                   int group_size, int scale_stride, cudaStream_t s, const float* col_inv_scale) {
  using T = typename Details::TypeDetailsA::Type;
  constexpr int kCtaN = 4;
  constexpr int kThreads = 128;
  constexpr int kColumns = dequantize_block_columns<Details>();
  static_assert(kColumns == kCtaN * Details::kInterleave);
  if (n_cols <= 0 || n_cols % kColumns != 0 || k <= 0 || k % Details::LayoutDetails::kTileSize != 0) {
    return false;
  }
  // dequantize_kernel has a body only for sm_80+. Reject images built for older architectures (SASS for an older
  // device, or older PTX JIT-compiled on a newer one) so the caller falls back instead of reading unwritten scratch.
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  if (!sm80_image.Get([](int /*device*/) {
        return onnxruntime::cuda::KernelImagesAtLeast(80, dequantize_kernel<Details, kCtaN, kThreads, 32>,
                                                      dequantize_kernel<Details, kCtaN, kThreads, 64>,
                                                      dequantize_kernel<Details, kCtaN, kThreads, 128>);
      })) {
    return false;
  }
  const dim3 grid(n_cols / kColumns);
  const auto* w = static_cast<const uint8_t*>(weight);
  const auto* sc = static_cast<const T*>(scales);
  const auto launch = [&](auto group) {
    constexpr int kGroup = decltype(group)::value;
    if (col_inv_scale != nullptr) {
      dequantize_kernel<Details, kCtaN, kThreads, kGroup, true>
          <<<grid, kThreads, 0, s>>>(w, sc, out, col_inv_scale, scale_stride, k);
    } else {
      dequantize_kernel<Details, kCtaN, kThreads, kGroup, false>
          <<<grid, kThreads, 0, s>>>(w, sc, out, nullptr, scale_stride, k);
    }
  };
  switch (group_size) {
    case 32:
      launch(std::integral_constant<int, 32>{});
      break;
    case 64:
      launch(std::integral_constant<int, 64>{});
      break;
    case 128:
      launch(std::integral_constant<int, 128>{});
      break;
    default:
      return false;
  }
  return cudaGetLastError() == cudaSuccess;
}

#define INSTANTIATE_DEQUANTIZE_INTERLEAVED(A, B, Layout, ConverterInterleave, KTile)                    \
  template bool launch_dequantize_interleaved<KernelDetails<A, B, Layout, ConverterInterleave, KTile>>( \
      const void*, const void*, void*, int, int, int, int, cudaStream_t, const float*);

// Physical half2 index, in the converter's output order, of the activation half2 pair `q` (logical K
// elements 2q and 2q + 1). The layout mapper keeps element pairs adjacent (group size is even).
template <typename Details>
__host__ __device__ constexpr int PairedPhysicalPair(int q) {
  constexpr int g = Details::LayoutDetails::kElementGroupSizeA;
  constexpr int w = Details::LayoutDetails::kElementGroupSizeW;
  constexpr int off = Details::LayoutDetails::kGroupOffsetA;
  static_assert(g % 2 == 0, "K pairs must stay adjacent under the layout mapper");
  int const i = 2 * q;
  return (i % g + (i % off) / g * w + i / off * g) / 2;
}

// fp16 variant of `kernel` that multiplies converter-order weight pairs (K, K+1) by the activation pairs
// directly. It needs no scalar repack of the weights and no broadcast of the activations, which removes
// about a third of the per-tile instructions. Each accumulator half2 holds two partial K sums that are added
// in float at the end. Scale-only (no zero point, bias or activation scale) kernels only.
template <typename Details, int CtaM, int CtaN, int Threads, int GroupSize>
__global__ void kernel_paired(half* act, uint8_t* weight, half* scales, half* out, int n, int k) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750))
  using AccessTypeA = typename Details::AccessTypeA;
  using AccessTypeW = typename Details::AccessTypeW;

  static constexpr int StepK = Details::kStepK;
  static constexpr int NumPairs = StepK / 2;
  static constexpr int CtaK = StepK * Threads;
  static_assert(CtaN % 2 == 0);
  static_assert((CtaK / Details::kInterleave) % GroupSize == 0);
  static_assert(GroupSize % StepK == 0);

  int const origin_k = k, interleaved_k = k * Details::kInterleave;

  int const tile_id_m = blockIdx.x, tile_id_n = blockIdx.y, tid = threadIdx.x;
  int const offset_m = tile_id_m * CtaM, interleaved_offset_n = tile_id_n * CtaN;
  int const real_offset_n = interleaved_offset_n * Details::kInterleave + ((tid * StepK / Details::LayoutDetails::kTileSize) % Details::kInterleave);
  int const real_offset_k = (tid * StepK / (Details::kInterleave * Details::LayoutDetails::kTileSize)) * Details::LayoutDetails::kTileSize + ((tid * StepK) % Details::LayoutDetails::kTileSize);

  GMemIterator<true, AccessTypeA, CtaM, Details::kAccessNumA, half> act_iterator(
      act, offset_m * origin_k + real_offset_k, CtaK / Details::kInterleave, origin_k);
  GMemIterator<true, AccessTypeW, CtaN, Details::kAccessNumW, uint8_t> weight_iterator(
      weight,
      (interleaved_offset_n * interleaved_k + tid * StepK) / Details::kElemsPerByteW, CtaK / Details::kElemsPerByteW,
      interleaved_k / Details::kElemsPerByteW);
  GMemIterator<true, half, CtaN, 1, half> scales_iterator(
      scales, real_offset_k / GroupSize * n + real_offset_n, CtaK / Details::kInterleave / GroupSize * n,
      Details::kInterleave);

  out += offset_m * n + tile_id_n * CtaN * Details::kInterleave;

  half2 acc[CtaM][CtaN];
#pragma unroll
  for (int m = 0; m < CtaM; ++m) {
#pragma unroll
    for (int j = 0; j < CtaN; ++j) {
      acc[m][j] = __half2half2(__float2half(0.f));
    }
  }

  for (int idx_k = tid * StepK, iter = 0; idx_k < interleaved_k; idx_k += CtaK, ++iter) {
    half vec_scale[CtaN];
    half2 w2[CtaN][NumPairs];
#pragma unroll
    for (int i = 0; i < CtaN; ++i) {
      scales_iterator.load(vec_scale + i, iter, i);
    }
#pragma unroll
    for (int i = 0; i < CtaN; ++i) {
      uint8_t quantized[StepK / Details::kElemsPerByteW];
      half tile_w[StepK];
      weight_iterator.load(quantized, iter, i);
      ConverterWrapper<Details>::Converter::template convert<StepK>(quantized, tile_w);
      half2 const scale2 = __half2half2(vec_scale[i]);
#pragma unroll
      for (int p = 0; p < NumPairs; ++p) {
        w2[i][p] = __hmul2(reinterpret_cast<half2*>(tile_w)[p], scale2);
      }
    }
#pragma unroll
    for (int m = 0; m < CtaM; ++m) {
      half tile_a[StepK];
      act_iterator.load(tile_a, iter, m);
#pragma unroll
      for (int j = 0; j < CtaN; ++j) {
#pragma unroll
        for (int q = 0; q < NumPairs; ++q) {
          acc[m][j] = __hfma2(w2[j][PairedPhysicalPair<Details>(q)], reinterpret_cast<half2*>(tile_a)[q], acc[m][j]);
        }
      }
    }
  }

  half tile_acc[CtaM * CtaN];
#pragma unroll
  for (int m = 0; m < CtaM; ++m) {
#pragma unroll
    for (int j = 0; j < CtaN; ++j) {
      tile_acc[m * CtaN + j] = __float2half(__low2float(acc[m][j]) + __high2float(acc[m][j]));
    }
  }
  epilogue<Details, CtaM, CtaN, Threads, false, false>(out, n, tile_acc, nullptr, 1.f);
#endif
}

template <typename Details, int CtaM, int CtaN, int Threads, int GroupSize>
void exec_kernel_paired(Params& params, cudaStream_t s) {
  if (params.m % CtaM || params.n % (CtaN * Details::kInterleave)) {
    ORT_THROW("launch failed");
  }
  dim3 grid(params.m / CtaM, params.n / (CtaN * Details::kInterleave));
  dim3 block(Threads);
  kernel_paired<Details, CtaM, CtaN, Threads, GroupSize><<<grid, block, 0, s>>>(
      reinterpret_cast<half*>(params.act),
      reinterpret_cast<uint8_t*>(params.weight),
      reinterpret_cast<half*>(params.scales),
      reinterpret_cast<half*>(params.out),
      params.n, params.k);
  if (params.debug) {
    std::printf("[fpA_intB_debug] GEMV launch: paired_k=1 M=%d\n", params.m);
    std::fflush(stdout);
  }
}

// Whether the tensor-core INT8 kernel (int8_tc_gemv.cuh) can run this launch. The kernel reads 16-byte vectors of the
// activations and the weights, handles 1..8 rows, and needs whole 16-column tiles and whole 64-wide K tiles. Its
// epilogue has no alpha multiplier (the scalar epilogue computes alpha * acc + bias), so only alpha == 1 may use it.
inline bool CanUseInt8TensorCore(const Params& params, int group_size) {
  return params.tensor_core && params.alpha == 1.f && params.device_sm >= 89 && params.device_sm_count > 0 &&
         params.m >= 1 && params.m <= dense_tc::kMaxRows && params.n % dense_tc::kMmaColumns == 0 &&
         params.k % dense_tc::kTileK == 0 && params.k % group_size == 0 &&
         reinterpret_cast<uintptr_t>(params.act) % 16 == 0 && reinterpret_cast<uintptr_t>(params.weight) % 16 == 0;
}

template <int GroupSize>
bool exec_kernel_tc(Params& params, cudaStream_t s, dense_tc::Overlap overlap) {
  const dense_tc::LaunchConfig config = dense_tc::LaunchInt8TcGemvAuto<GroupSize>(
      reinterpret_cast<const __nv_bfloat16*>(params.act), reinterpret_cast<const uint8_t*>(params.weight),
      reinterpret_cast<const __nv_bfloat16*>(params.scales), reinterpret_cast<__nv_bfloat16*>(params.out), params.m,
      params.n, params.k, params.device_sm, params.device_sm_count, s, overlap, params.prefetch_steps);
  if (config.k_warps == 0) return false;
  params.overlapped = config.overlap;
  if (params.debug) {
    std::printf(
        "[fpA_intB_debug] GEMV launch: tensor_core=1 M=%d KWarps=%d Depth=%d BlocksPerSm=%d overlap=%d "
        "prefetch_steps=%d\n",
        params.m, config.k_warps, config.depth, config.blocks_per_sm, params.overlapped,
        params.overlapped ? params.prefetch_steps : 0);
    std::fflush(stdout);
  }
  return true;
}

template <typename Details, int CtaM, int CtaN, int Threads, int GroupSize, bool EnableActScale, bool EnableZero,
          bool EnableBias, bool ApplyAlphaInAdvance>
void exec_kernel(Params& params, cudaStream_t s) {
  using T = typename Details::TypeDetailsA::Type;
  if (params.m % CtaM || params.n % (CtaN * Details::kInterleave)) {
    ORT_THROW("launch failed");
  }
  // The fused SwiGLU epilogue needs whole blocks of 4 gate + 4 up columns in every tile and no bias.
  if (params.swiglu && (EnableBias || (CtaN * Details::kInterleave) % 8 != 0)) {
    ORT_THROW("fpA_intB GEMV: fused SwiGLU is unsupported for this tile");
  }
  dim3 grid(params.m / CtaM, params.n / (CtaN * Details::kInterleave));
  dim3 block(Threads);
  params.overlapped = params.programmatic_launch &&
                      CanOverlap<kernel<Details, CtaM, CtaN, Threads, GroupSize, EnableActScale, EnableZero, EnableBias,
                                        ApplyAlphaInAdvance>>();
  const cudaError_t launch_status = (LaunchGemvKernel(
      params.overlapped,
      kernel<Details, CtaM, CtaN, Threads, GroupSize, EnableActScale, EnableZero, EnableBias, ApplyAlphaInAdvance>,
      grid, block, s,
      reinterpret_cast<T*>(params.act),
      reinterpret_cast<T*>(params.act_scale),
      reinterpret_cast<uint8_t*>(params.weight),
      reinterpret_cast<T*>(params.scales),
      reinterpret_cast<T*>(params.zeros),
      reinterpret_cast<T*>(params.bias),
      reinterpret_cast<T*>(params.out),
      params.alpha,
      params.m, params.n, params.k, params.swiglu));
  if (launch_status != cudaSuccess) {
    ORT_THROW("fpA_intB GEMV launch failed: ", cudaGetErrorString(launch_status));
  }
  if (params.debug) {
    std::printf("[fpA_intB_debug] GEMV launch: paired_k=0 M=%d CtaN=%d overlap=%d\n", params.m, CtaN,
                params.overlapped);
    std::fflush(stdout);
  }
}

template <typename Details, int GroupSize, bool EnableActScale, bool EnableZero, bool EnableBias, bool ApplyAlphaInAdvance>
void dispatcher(Params& params, cudaStream_t s) {
  // Each block keeps a CtaN * StepK half tile of dequantized weights in registers, so CtaN is
  // halved for the 2-bit layout, whose StepK is 64 instead of the 4/8-bit 32/16. That holds the
  // register footprint (and the columns covered per block, CtaN * kInterleave) at the value the
  // 4-bit kernel was tuned for.
  static constexpr int CtaN = Details::kStepK >= 64 ? (EnableZero ? 2 : 4) : (EnableZero ? 4 : 8);
  // From M = 4 on, the M x StepK activation tile and the CtaM x CtaN accumulators push the 4/8-bit
  // kernel to ~250 registers (two 128-thread blocks per SM), and the N = 5120 decode projections
  // then launch only 160 blocks. Halving CtaN frees registers and doubles the block count; on
  // RTX 4090 it makes the M = 4..8 GEMVs 2-12% faster with DRAM-resident weights. The 2-bit layout
  // already uses the narrow tile.
  static constexpr int CtaNLargeM = Details::kStepK >= 64 ? CtaN : (CtaN / 2 < 2 ? 2 : CtaN / 2);
  // For single-row INT4 decode with group size 32 and no explicit zero points, use a narrower
  // N tile to launch more blocks and more threads per block to parallelize the K reduction.
  // Other configurations retain the default tile and 128-thread launch.
  static constexpr bool NarrowInt4Decode = !EnableZero && Details::kElemsPerByteW == 2 && GroupSize == 32;
  static constexpr int CtaNDecode = NarrowInt4Decode ? 2 : CtaN;
  static constexpr int DecodeThreads = NarrowInt4Decode ? 256 : 128;

  // Paired-K kernel (fp16, int4, scale-only, SM80-interleaved layout). It is only requested through the
  // profiler's optional tactic, and covers the M = 5..8 range that one profiled M bucket serves.
  if constexpr (Details::kStepK == 32 && Details::kInterleave == 4 && !EnableZero && !EnableBias &&
                !EnableActScale && !ApplyAlphaInAdvance && CtaNLargeM == 4 &&
                std::is_same_v<typename Details::TypeDetailsA, FP16DetailsA>) {
    if (params.paired_k && !params.swiglu && params.m >= 5 && params.m <= 8) {
      if (params.m == 8) {
        exec_kernel_paired<Details, 8, CtaNLargeM, 128, GroupSize>(params, s);
      } else if (params.m == 7) {
        exec_kernel_paired<Details, 7, CtaNLargeM, 128, GroupSize>(params, s);
      } else if (params.m == 6) {
        exec_kernel_paired<Details, 6, CtaNLargeM, 128, GroupSize>(params, s);
      } else {
        exec_kernel_paired<Details, 5, CtaNLargeM, 128, GroupSize>(params, s);
      }
      return;
    }
  }

#define DISPATCHER_FOR_M(target_m, CtaM, TileN, Threads)                                            \
  do {                                                                                              \
    if (params.m == target_m) {                                                                     \
      exec_kernel<Details, CtaM, TileN, Threads, GroupSize, EnableActScale, EnableZero, EnableBias, \
                  ApplyAlphaInAdvance>(params, s);                                                  \
      return;                                                                                       \
    }                                                                                               \
  } while (0);

  // Tensor-core kernel for the BF16 / symmetric INT8 / SM80-interleaved layout (the Qwen3.8 dense projections), which
  // the scalar kernel serves at about a third of the DRAM bandwidth on SM 9.0 because it converts, scales and
  // multiplies every weight once per row.
  if constexpr (std::is_same_v<typename Details::TypeDetailsA, BF16DetailsA> &&
                std::is_same_v<typename Details::TypeDetailsW, Int8DetailsW> && Details::kInterleave == 2 &&
                Details::kStepK == 16 && Details::kUseInterleavedConverter &&
                Details::LayoutDetails::kTileSize == 64 && !EnableZero && !EnableBias && !EnableActScale &&
                !ApplyAlphaInAdvance) {
    const auto overlap =
        params.CanLoadWeightsEarly() ? dense_tc::Overlap::kIfAvailable : dense_tc::Overlap::kNever;
    if (!params.swiglu && CanUseInt8TensorCore(params, GroupSize) && exec_kernel_tc<GroupSize>(params, s, overlap)) {
      return;
    }
  }

  // Tensor-core kernel for BF16 / FP16 activations with symmetric group-32 INT4 weights in the SM80-interleaved layout
  // at 2..16 rows on SM 9.x and 1..8 rows on SM 8.9 (int4_tc_gemv.cuh). The scalar kernel converts and multiplies every
  // weight once per row, so it is issue bound from M = 2 on. On SM 9.x the single-row decode keeps the scalar kernel's
  // tuned variants; on an RTX 4090 the tensor-core kernel is faster there as well.
  if constexpr ((std::is_same_v<typename Details::TypeDetailsA, BF16DetailsA> ||
                 std::is_same_v<typename Details::TypeDetailsA, FP16DetailsA>) &&
                std::is_same_v<typename Details::TypeDetailsW, Int4DetailsW> && Details::kInterleave == 4 &&
                Details::kStepK == 32 && Details::kUseInterleavedConverter &&
                Details::LayoutDetails::kTileSize == 64 && GroupSize == 32 && !EnableZero && !EnableBias &&
                !EnableActScale && !ApplyAlphaInAdvance) {
    constexpr bool kBf16 = std::is_same_v<typename Details::TypeDetailsA, BF16DetailsA>;
    const bool tensor_core_rows = params.device_sm == 89
                                      ? (params.m >= 1 && params.m <= 8)
                                      : (params.device_sm >= 90 && params.device_sm < 100 && params.m >= 2);
    if (params.decode_variant == 0 && params.tensor_core && tensor_core_rows &&
        (kBf16 ? LaunchBf16Int4TcGemv(params, s) : LaunchFp16Int4TcGemv(params, s))) {
      if (params.debug) {
        std::printf("[fpA_intB_debug] GEMV launch: int4 tensor_core=1 M=%d overlap=%d\n", params.m,
                    params.overlapped);
        std::fflush(stdout);
      }
      return;
    }
  }

  if (params.decode_variant != 0) {
    if constexpr (NarrowInt4Decode && Details::kStepK == 32 && Details::kInterleave == 4 &&
                  !EnableActScale && !EnableBias && !ApplyAlphaInAdvance) {
      ORT_ENFORCE(params.m == 1 && IsInt4DecodeGeometryLegal(params.decode_variant, params.n, params.k,
                                                             Details::kInterleave),
                  "Unsupported INT4 decode geometry");
      switch (params.decode_variant) {
        case 2:
          DISPATCHER_FOR_M(1, 1, 2, 128);
          break;
        case 3:
          DISPATCHER_FOR_M(1, 1, 2, 256);
          break;
        case 4:
          DISPATCHER_FOR_M(1, 1, 4, 128);
          break;
        case 5:
          DISPATCHER_FOR_M(1, 1, 4, 256);
          break;
        case 6:
          DISPATCHER_FOR_M(1, 1, 8, 128);
          break;
        case 7:
          DISPATCHER_FOR_M(1, 1, 8, 256);
          break;
      }
    } else {
      ORT_THROW("INT4 decode geometry requires the symmetric group32 interleave4 layout");
    }
  }

  if constexpr (NarrowInt4Decode) {
    if (params.m == 1) {
      if (params.n >= 64 && params.n <= 8192 && params.k >= 64 && params.k <= 4096 &&
          (params.n <= 256 || params.k >= 2560) &&
          params.n % (CtaNDecode * Details::kInterleave) == 0 &&
          params.n / (CtaNDecode * Details::kInterleave) <= 65535) {
        exec_kernel<Details, 1, CtaNDecode, DecodeThreads, GroupSize, EnableActScale, EnableZero, EnableBias,
                    ApplyAlphaInAdvance>(params, s);
        return;
      }
      exec_kernel<Details, 1, CtaN, 128, GroupSize, EnableActScale, EnableZero, EnableBias,
                  ApplyAlphaInAdvance>(params, s);
      return;
    }
  }
  DISPATCHER_FOR_M(1, 1, CtaNDecode, DecodeThreads);
  DISPATCHER_FOR_M(2, 2, CtaN, 128);
  DISPATCHER_FOR_M(3, 3, CtaN, 128);
  DISPATCHER_FOR_M(4, 4, CtaNLargeM, 128);
  DISPATCHER_FOR_M(5, 5, CtaNLargeM, 128);
  DISPATCHER_FOR_M(6, 6, CtaNLargeM, 128);
  DISPATCHER_FOR_M(7, 7, CtaNLargeM, 128);
  // M = 8 is the DFlash2 verify batch. With the default tile its small-N projections launch only
  // grid.y = n / (CtaNLargeM * kInterleave) blocks, too few to fill the GPU, so a half-width tile
  // (CtaN = CtaNLargeM / 2) doubles the block count. The tile only decides which block covers which
  // columns; each output keeps the same K reduction, so results are bit-identical.
  // Only the SM80-interleaved INT4 (StepK 32) and INT8 (StepK 16) layouts without zero points qualify. The
  // Hopper layout (kInterleave 1) and the zero-point kernels (CtaNLargeM 2) keep the default tile.
  // A100 and H200 (reported by the caller in params.device_sm / device_sm_count) use same-shape
  // timing-qualified rules for FP16/BF16 and INT4/INT8 with group size 32 / 64 / 128; on H200 INT8 always keeps
  // the default tile. Activation scales and alpha-in-advance were not timed and keep the default tile there. A
  // bias epilogue goes to the rule: A100 keeps the default tile, and H200 narrows its INT4 window because the
  // half-width kernel is 6 - 32% slower than the default one with a bias except where the wave gain pays for it.
  // In particular, A100 INT4 N = 4320 fills its 108 * 5 narrow-tile block slots; N = 4336 starts a second wave,
  // and H200 INT4 N = 5280 fills 132 * 5 slots. Other and unreported devices retain the device-independent
  // cutoffs.
  if constexpr (((Details::kStepK == 32 && Details::kInterleave == 4) ||
                 (Details::kStepK == 16 && Details::kInterleave == 2)) &&
                !EnableZero && CtaNLargeM == 4) {
    const M8GemvDevice device = GetM8GemvDevice(params.device_sm, params.device_sm_count);
    constexpr bool kTimedEpilogue = !EnableActScale && !ApplyAlphaInAdvance &&
                                    (GroupSize == 32 || GroupSize == 64 || GroupSize == 128);
    if ((device == M8GemvDevice::kUnmeasured || kTimedEpilogue) &&
        PickM8GemvCtaN(device, params.m, params.n, params.k, GroupSize, Details::kInterleave, EnableBias,
                       CtaNLargeM) == CtaNLargeM / 2) {
      exec_kernel<Details, 8, CtaNLargeM / 2, 128, GroupSize, EnableActScale, EnableZero, EnableBias,
                  ApplyAlphaInAdvance>(params, s);
      return;
    }
    if constexpr (Details::kStepK == 32 && Details::kInterleave == 4 &&
                  std::is_same_v<typename Details::TypeDetailsA, FP16DetailsA>) {
      // Opt-in wave-aware tile (sm_12x only). Its SM count comes from the reported device as well.
      int const pick = PickGemvCtaN(params.wave_aware, params.m, params.n, Details::kInterleave, CtaNLargeM,
                                    GemvPickSmCount(params.device_sm, params.device_sm_count));
      if (pick == CtaNLargeM / 2) {
        exec_kernel<Details, 8, CtaNLargeM / 2, 128, GroupSize, EnableActScale, EnableZero, EnableBias,
                    ApplyAlphaInAdvance>(params, s);
        return;
      }
      if (pick == CtaNLargeM * 2) {
        exec_kernel<Details, 8, CtaNLargeM * 2, 128, GroupSize, EnableActScale, EnableZero, EnableBias,
                    ApplyAlphaInAdvance>(params, s);
        return;
      }
    }
  }
  DISPATCHER_FOR_M(8, 8, CtaNLargeM, 128);
  DISPATCHER_FOR_M(9, 9, CtaNLargeM, 128);
  DISPATCHER_FOR_M(10, 10, CtaNLargeM, 128);
  DISPATCHER_FOR_M(11, 11, CtaNLargeM, 128);
  DISPATCHER_FOR_M(12, 12, CtaNLargeM, 128);
  DISPATCHER_FOR_M(13, 13, CtaNLargeM, 128);
  DISPATCHER_FOR_M(14, 14, CtaNLargeM, 128);
  DISPATCHER_FOR_M(15, 15, CtaNLargeM, 128);
  ORT_THROW("unsupported m");
#undef DISPATCHER_FOR_M
}

template <typename Details, int GroupSize>
void check_pointer(Params& params, cudaStream_t s) {
  assert(!params.act_scale);               // act_scale is not supported for now.
  assert(!params.apply_alpha_in_advance);  // apply_alpha_in_advance is not supported for now.

#if USE_COMPACT_FPA_INTB_GEMM
  ORT_ENFORCE(!params.zeros && !params.bias,
              "Compact fpA_intB GEMV does not support zero points or bias");
  dispatcher<Details, GroupSize, false, false, false, false>(params, s);
#else
  if (params.zeros && params.bias) {
    dispatcher<Details, GroupSize, false, true, true, false>(params, s);
  } else if (!params.zeros && params.bias) {
    dispatcher<Details, GroupSize, false, false, true, false>(params, s);
  } else if (params.zeros && !params.bias) {
    dispatcher<Details, GroupSize, false, true, false, false>(params, s);
  } else {
    dispatcher<Details, GroupSize, false, false, false, false>(params, s);
  }
#endif
}

template <bool isGroupwise, typename Details>
void select_gs(Params& params, cudaStream_t s) {
#if USE_COMPACT_FPA_INTB_GEMM
  constexpr bool kCompact = true;
#else
  constexpr bool kCompact = false;
#endif
  if constexpr (isGroupwise) {
    // A thread dequantizes kStepK consecutive weights with a single scale, so a group smaller
    // than kStepK has no valid instantiation (kStepK is 64 for 2-bit weights).
    if (params.groupsize == 32) {
      if constexpr (Details::kStepK <= 32) {
        check_pointer<Details, 32>(params, s);
        return;
      }
    } else if (params.groupsize == 64) {
      // The compact set carries block_size 64 for 2-bit only, since 2-bit cannot use 32.
      if constexpr (!kCompact || Details::kStepK >= 64) {
        check_pointer<Details, 64>(params, s);
        return;
      }
    } else if (params.groupsize == 128) {
      if constexpr (!kCompact) {
        check_pointer<Details, 128>(params, s);
        return;
      }
    }
  }

  ORT_THROW("unsupported block_size: ", params.groupsize);
}

#define INSTANTIATE_WEIGHT_ONLY_CUDA_DISPATCHERS(KType, A, B, Layout, ConverterInterleave, KTile) \
  template void select_gs<kernel_type_traits<KType>::isGroupwise,                                 \
                          KernelDetails<A, B, Layout, ConverterInterleave, KTile>>(Params & params, cudaStream_t s);

}  // namespace fpA_intB_gemv
}  // namespace kernels
}  // namespace onnxruntime::llm
