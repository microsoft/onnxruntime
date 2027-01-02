// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Dequantizes symmetric group-wise INT8 weights in the SM80-interleaved layout of fpA_intB_gemv
// (ColumnMajorInterleaved, 64-wide K tiles, two real columns per interleaved row) into a row-major [n, k] matrix of
// the activation type, so that a large-M product can run as a plain cuBLAS GEMM.
//
// The CUTLASS fpA_intB GEMM dequantizes in registers inside its mainloop and reaches roughly 300 TFLOPS on H200 for
// the Qwen3.8 projections, while a BF16 cuBLAS GEMM reaches ~750. Materializing the weights once per call costs
// 3 * n * k bytes of DRAM traffic (about 35 us for the 84 MB in_proj matrix), which is below 5% of the GEMM once M is
// a few hundred rows.
//
// Layout (see int8_tc_gemv.cuh): the pair p of real columns (2p, 2p + 1) starts at byte p * 2k. K tile tau (64 wide),
// column c of the pair and 16-byte chunk t start at tau * 128 + c * 64 + t * 16. Word w of a chunk holds the logical K
// offsets (2w, 2w + 8, 2w + 1, 2w + 9) of the chunk in its bytes 0..3, i.e. the even bytes are K 0..7 and the odd bytes
// are K 8..15. The stored byte is q = value + 128; scales are [k / group_size, n].
//
// Numerics: (q - 128) * scale is exact in FP32 (an 8-bit integer times a 16-bit float), so the single rounding to the
// output type is the same rounding of (q - 128) * scale that the GEMV kernels and the CUTLASS converter apply.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onnxruntime::llm::kernels::fpA_intB_gemv {
namespace dequant {

constexpr int kChunkK = 16;  // K values per 16-byte chunk
constexpr int kThreads = 256;

#if defined(__CUDACC__)

template <typename T>
struct Convert;

template <>
struct Convert<__nv_bfloat16> {
  using Pair = __nv_bfloat162;
  __device__ static __forceinline__ float ToFloat(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
  }
  __device__ static __forceinline__ float Round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
  }
  __device__ static __forceinline__ uint32_t Pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
  }
};

template <>
struct Convert<half> {
  using Pair = half2;
  __device__ static __forceinline__ float ToFloat(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
  }
  __device__ static __forceinline__ float Round(float x) {
    return __half2float(__float2half_rn(x));
  }
  __device__ static __forceinline__ uint32_t Pack(float lo, float hi) {
    const half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
  }
};

__device__ __forceinline__ uint4 LoadWeights(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

// Bytes {b0, b1} of `word` as (q - 128) * scale values packed as two output-type lanes.
template <typename T>
__device__ __forceinline__ uint32_t DequantPair(uint32_t word, int shift_lo, int shift_hi, float scale) {
  const float lo = static_cast<float>(static_cast<int>((word >> shift_lo) & 0xFFu) - 128) * scale;
  const float hi = static_cast<float>(static_cast<int>((word >> shift_hi) & 0xFFu) - 128) * scale;
  return Convert<T>::Pack(lo, hi);
}

// One thread converts the 16 K values of one chunk for both columns of a pair. Consecutive threads take consecutive
// chunks of the same column pair, so a warp reads whole 128-byte lines (both columns) and writes 1 KB runs per row.
template <typename T>
__global__ void __launch_bounds__(kThreads)
    DequantizeInt8InterleavedKernel(const uint8_t* __restrict__ weight, const T* __restrict__ scales,
                                    T* __restrict__ out, int n, int k, int chunk_group_shift) {
  const int chunks_per_row = k / kChunkK;
  const int idx = blockIdx.x * kThreads + threadIdx.x;  // the launcher guarantees n / 2 * chunks_per_row < 2^31
  if (idx >= (n / 2) * chunks_per_row) {
    return;
  }
  const int pair = idx / chunks_per_row;
  const int chunk = idx - pair * chunks_per_row;
  const int tile = chunk >> 2;
  const int t = chunk & 3;

  const uint8_t* wp = weight + static_cast<int64_t>(pair) * 2 * k + static_cast<int64_t>(tile) * 128 + t * 16;
  const uint4 q0 = LoadWeights(wp);
  const uint4 q1 = LoadWeights(wp + 64);

  const uint32_t scale_pair =
      __ldg(reinterpret_cast<const uint32_t*>(scales + static_cast<int64_t>(chunk >> chunk_group_shift) * n + 2 * pair));
  const float s0 = Convert<T>::ToFloat(static_cast<uint16_t>(scale_pair & 0xFFFFu));
  const float s1 = Convert<T>::ToFloat(static_cast<uint16_t>(scale_pair >> 16));

  const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
  const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
  // Even bytes of a word are K (2w, 2w + 1) and odd bytes are K (2w + 8, 2w + 9) of the chunk.
  uint32_t lo0[4], hi0[4], lo1[4], hi1[4];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    lo0[w] = DequantPair<T>(w0[w], 0, 16, s0);
    hi0[w] = DequantPair<T>(w0[w], 8, 24, s0);
    lo1[w] = DequantPair<T>(w1[w], 0, 16, s1);
    hi1[w] = DequantPair<T>(w1[w], 8, 24, s1);
  }

  T* o0 = out + static_cast<int64_t>(2 * pair) * k + static_cast<int64_t>(chunk) * kChunkK;
  T* o1 = o0 + k;
  reinterpret_cast<uint4*>(o0)[0] = make_uint4(lo0[0], lo0[1], lo0[2], lo0[3]);
  reinterpret_cast<uint4*>(o0)[1] = make_uint4(hi0[0], hi0[1], hi0[2], hi0[3]);
  reinterpret_cast<uint4*>(o1)[0] = make_uint4(lo1[0], lo1[1], lo1[2], lo1[3]);
  reinterpret_cast<uint4*>(o1)[1] = make_uint4(hi1[0], hi1[1], hi1[2], hi1[3]);
}

// The 16 K values of chunk `chunk` (K / 16) of a column as INT8 codes (value + 128) in the byte order of the INT8
// layout. A row of either layout holds 2 k bytes: 2 columns of INT8 or 4 of INT4. INT4 stores value + 8 in a nibble,
// and two chunks share a 16-byte vector.
template <int Bits>
__device__ __forceinline__ uint4 LoadInt8Codes(const uint8_t* weight, int k, int column, int chunk) {
  static_assert(Bits == 8 || Bits == 4);
  constexpr int kColumns = 16 / Bits;
  const int t = chunk & 3;
  const uint4 q = LoadWeights(weight + static_cast<int64_t>(column / kColumns) * 2 * k +
                              column % kColumns * (128 / kColumns) + static_cast<int64_t>(chunk >> 2) * 128 +
                              (Bits == 4 ? t >> 1 : t) * 16);
  if constexpr (Bits == 8) {
    return q;
  } else {
    const auto expand = [&](uint32_t word) {
      word >>= (t & 1) * 8;
      return ((word & 0x000F000Fu) | ((word & 0x00F000F0u) << 4)) + 0x78787878u;
    };
    return make_uint4(expand(q.x), expand(q.y), expand(q.z), expand(q.w));
  }
}

// Scales the values of a row or column whose largest magnitude is `maximum` to [-127, 127]. 127 / maximum overflows for
// BF16 maxima below 2^-121, so small maxima and their values are multiplied by 2^64 first, which is exact. inverse is 0
// without a finite nonzero maximum.
struct Int8Range {
  bool small;
  float inverse;

  __device__ __forceinline__ explicit Int8Range(float maximum)
      : small(maximum < 0x1p-64f),
        inverse(maximum > 0.0f && isfinite(maximum) ? 127.0f / Enlarge(maximum) : 0.0f) {}
  __device__ __forceinline__ float Enlarge(float value) const { return small ? value * 0x1p64f : value; }
  __device__ __forceinline__ float operator()(float value) const { return Enlarge(value) * inverse; }
};

__device__ __forceinline__ int8_t QuantizeFloatToInt8(float x) {
  const int v = __float2int_rn(x);
  return static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
}

__device__ __forceinline__ uint32_t PackInt8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ int WordMaxAbsSigned(uint32_t word) {
  int m = 0;
#pragma unroll
  for (int sh = 0; sh < 32; sh += 8) {
    int v = static_cast<int>((word >> sh) & 0xFFu) - 128;
    v = v < 0 ? -v : v;
    if (v > m) m = v;
  }
  return m;
}

__device__ __forceinline__ uint4 RequantChunkToInt8x16(const uint4& q, float factor) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
  auto qbyte = [&](int wi, int sh) -> int8_t {
    const float val = static_cast<float>(static_cast<int>((w[wi] >> sh) & 0xFFu) - 128) * factor;
    return QuantizeFloatToInt8(val);
  };
  const uint32_t p0 = PackInt8x4(qbyte(0, 0), qbyte(0, 16), qbyte(1, 0), qbyte(1, 16));
  const uint32_t p1 = PackInt8x4(qbyte(2, 0), qbyte(2, 16), qbyte(3, 0), qbyte(3, 16));
  const uint32_t p2 = PackInt8x4(qbyte(0, 8), qbyte(0, 24), qbyte(1, 8), qbyte(1, 24));
  const uint32_t p3 = PackInt8x4(qbyte(2, 8), qbyte(2, 24), qbyte(3, 8), qbyte(3, 24));
  return make_uint4(p0, p1, p2, p3);
}

// One CTA (128 threads) unpacks a pair of rows (2 * pair, 2 * pair + 1) from SM80-interleaved
// groupwise INT8 or INT4 into per-row symmetric INT8 [n, k] + FP32 row scales [n] for W8A8 INT8 Tensor Core GEMM.
template <typename T, int Bits>
__global__ void __launch_bounds__(128)
    DequantizeInt8InterleavedToRowInt8Kernel(const uint8_t* __restrict__ weight, const T* __restrict__ scales,
                                             int8_t* __restrict__ w_i8, float* __restrict__ w_scales,
                                             int n, int k, int chunk_group_shift) {
  const int pair = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int chunks_per_row = k / kChunkK;

  // Cache up to 2 chunks per thread in registers (covers K <= 4096 in a single DRAM read pass).
  uint4 reg_q0[2], reg_q1[2];
  float reg_s0[2], reg_s1[2];
  const bool use_reg_cache = chunks_per_row <= 256;

  uint32_t local_max0 = 0;
  uint32_t local_max1 = 0;
  int reg_idx = 0;
  for (int chunk = tid; chunk < chunks_per_row; chunk += 128) {
    const uint4 q0 = LoadInt8Codes<Bits>(weight, k, 2 * pair, chunk);
    const uint4 q1 = LoadInt8Codes<Bits>(weight, k, 2 * pair + 1, chunk);
    const uint32_t scale_pair =
        __ldg(reinterpret_cast<const uint32_t*>(scales + static_cast<int64_t>(chunk >> chunk_group_shift) * n + 2 * pair));
    const float s0 = Convert<T>::ToFloat(static_cast<uint16_t>(scale_pair & 0xFFFFu));
    const float s1 = Convert<T>::ToFloat(static_cast<uint16_t>(scale_pair >> 16));
    if (use_reg_cache) {
      reg_q0[reg_idx] = q0;
      reg_q1[reg_idx] = q1;
      reg_s0[reg_idx] = s0;
      reg_s1[reg_idx] = s1;
      ++reg_idx;
    }
    const int m0 = max(max(WordMaxAbsSigned(q0.x), WordMaxAbsSigned(q0.y)),
                       max(WordMaxAbsSigned(q0.z), WordMaxAbsSigned(q0.w)));
    const int m1 = max(max(WordMaxAbsSigned(q1.x), WordMaxAbsSigned(q1.y)),
                       max(WordMaxAbsSigned(q1.z), WordMaxAbsSigned(q1.w)));
    // Reduce magnitude bits so a NaN scale (including Inf * 0) isn't discarded.
    local_max0 = max(local_max0, __float_as_uint(fabsf(s0 * static_cast<float>(m0))));
    local_max1 = max(local_max1, __float_as_uint(fabsf(s1 * static_cast<float>(m1))));
  }

  for (int off = 16; off > 0; off >>= 1) {
    local_max0 = max(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, off));
    local_max1 = max(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, off));
  }
  __shared__ uint32_t sm0[4], sm1[4];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    sm0[warp] = local_max0;
    sm1[warp] = local_max1;
  }
  __syncthreads();
  const float row_max0 = __uint_as_float(max(max(sm0[0], sm0[1]), max(sm0[2], sm0[3])));
  const float row_max1 = __uint_as_float(max(max(sm1[0], sm1[1]), max(sm1[2], sm1[3])));
  if (tid == 0) {
    // A finite group scale can also overflow when the dequantized weight is rounded back to T.
    const float rounded0 = Convert<T>::Round(row_max0);
    const float rounded1 = Convert<T>::Round(row_max1);
    w_scales[2 * pair] = isfinite(rounded0) ? row_max0 * (1.0f / 127.0f) : rounded0;
    w_scales[2 * pair + 1] = isfinite(rounded1) ? row_max1 * (1.0f / 127.0f) : rounded1;
  }
  const Int8Range range0(row_max0);
  const Int8Range range1(row_max1);

  int8_t* o0_base = w_i8 + static_cast<int64_t>(2 * pair) * k;
  int8_t* o1_base = o0_base + k;
  reg_idx = 0;
  for (int chunk = tid; chunk < chunks_per_row; chunk += 128) {
    uint4 q0, q1;
    float s0, s1;
    if (use_reg_cache) {
      q0 = reg_q0[reg_idx];
      q1 = reg_q1[reg_idx];
      s0 = reg_s0[reg_idx];
      s1 = reg_s1[reg_idx];
      ++reg_idx;
    } else {
      q0 = LoadInt8Codes<Bits>(weight, k, 2 * pair, chunk);
      q1 = LoadInt8Codes<Bits>(weight, k, 2 * pair + 1, chunk);
      const uint32_t scale_pair =
          __ldg(reinterpret_cast<const uint32_t*>(scales + static_cast<int64_t>(chunk >> chunk_group_shift) * n + 2 * pair));
      s0 = Convert<T>::ToFloat(static_cast<uint16_t>(scale_pair & 0xFFFFu));
      s1 = Convert<T>::ToFloat(static_cast<uint16_t>(scale_pair >> 16));
    }
    *reinterpret_cast<uint4*>(o0_base + static_cast<int64_t>(chunk) * kChunkK) =
        RequantChunkToInt8x16(q0, range0.inverse != 0.0f ? range0(s0) : 0.0f);
    *reinterpret_cast<uint4*>(o1_base + static_cast<int64_t>(chunk) * kChunkK) =
        RequantChunkToInt8x16(q1, range1.inverse != 0.0f ? range1(s1) : 0.0f);
  }
}

// Per-row symmetric INT8 quantization of FP16/BF16 activation matrix [m, k] -> a_i8 [m, k] + a_scales [m].
template <typename T>
__global__ void __launch_bounds__(256)
    QuantizeRowsToInt8Kernel(const T* __restrict__ a, int8_t* __restrict__ a_i8, float* __restrict__ a_scales,
                             int m, int k) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int vec_k = k >> 3;  // 8 elements (16 bytes) per vector load
  const uint4* a_row = reinterpret_cast<const uint4*>(a + static_cast<int64_t>(row) * k);

  // Unsigned magnitudes order NaNs above infinity, so one reduction also flags NaN rows.
  uint32_t local_max = 0;
  for (int v = tid; v < vec_k; v += 256) {
    const uint4 raw = a_row[v];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float lo = Convert<T>::ToFloat(static_cast<uint16_t>(words[i] & 0xFFFFu));
      const float hi = Convert<T>::ToFloat(static_cast<uint16_t>(words[i] >> 16));
      local_max = max(local_max, max(__float_as_uint(lo) & 0x7fffffffu, __float_as_uint(hi) & 0x7fffffffu));
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_max = max(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  __shared__ uint32_t sm[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) sm[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    uint32_t row_max = lane < 8 ? sm[lane] : 0u;
    for (int off = 4; off > 0; off >>= 1) {
      row_max = max(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));
    }
    if (lane == 0) {
      sm[0] = row_max;
      a_scales[row] = __uint_as_float(row_max) * (1.0f / 127.0f);
    }
  }
  __syncthreads();
  const float row_max = __uint_as_float(sm[0]);
  const Int8Range range(row_max);

  uint2* out_row = reinterpret_cast<uint2*>(a_i8 + static_cast<int64_t>(row) * k);
  if (!isfinite(row_max)) {
    for (int v = tid; v < vec_k; v += 256) {
      out_row[v] = make_uint2(0, 0);
    }
    return;
  }
  for (int v = tid; v < vec_k; v += 256) {
    const uint4 raw = a_row[v];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    auto q2 = [&](uint32_t w, int8_t& q0, int8_t& q1) {
      q0 = QuantizeFloatToInt8(range(Convert<T>::ToFloat(static_cast<uint16_t>(w & 0xFFFFu))));
      q1 = QuantizeFloatToInt8(range(Convert<T>::ToFloat(static_cast<uint16_t>(w >> 16))));
    };
    int8_t b0, b1, b2, b3, b4, b5, b6, b7;
    q2(words[0], b0, b1);
    q2(words[1], b2, b3);
    q2(words[2], b4, b5);
    q2(words[3], b6, b7);
    out_row[v] = make_uint2(PackInt8x4(b0, b1, b2, b3), PackInt8x4(b4, b5, b6, b7));
  }
}

template <typename T, int Bits>
__device__ __noinline__ float ProjectNonFinite(const T* a, const uint8_t* weight, const T* scales,
                                               int col, int n, int k, int group_size) {
  const auto* a_bits = reinterpret_cast<const uint16_t*>(a);
  const auto* scale_bits = reinterpret_cast<const uint16_t*>(scales);
  float acc = 0.0f;
  for (int chunk = 0; chunk < k / kChunkK; ++chunk) {
    const uint4 q = LoadInt8Codes<Bits>(weight, k, col, chunk);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    const int base = chunk * kChunkK;
    const float scale = Convert<T>::ToFloat(scale_bits[static_cast<int64_t>(base / group_size) * n + col]);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
      for (int byte = 0; byte < 4; ++byte) {
        const int offset = 2 * w + (byte & 1) * 8 + (byte >> 1);
        const int quant = static_cast<int>((words[w] >> (8 * byte)) & 0xFFu) - 128;
        const float dequantized = Convert<T>::Round(static_cast<float>(quant) * scale);
        acc = fmaf(Convert<T>::ToFloat(a_bits[base + offset]), dequantized, acc);
      }
    }
  }
  return acc;
}

// sum * row_scale * column_scale in FP32 for finite scales. |sum| < 2^31, so sum * row_scale can only overflow from
// row_scale = 2^97 on. Such a scale is multiplied last: then the products overflow only if the result does. They lose
// no bits below the normal range either, because sum is an integer.
struct RowScale {
  float first;
  float last;

  __device__ __forceinline__ explicit RowScale(float row_scale)
      : first(row_scale < 0x1p96f ? row_scale : 1.0f), last(row_scale < 0x1p96f ? 1.0f : row_scale) {}
  __device__ __forceinline__ float operator()(int32_t sum, float column_scale) const {
    return static_cast<float>(sum) * first * column_scale * last;
  }
};

// Vectorized epilogue for finite rows/columns, with a floating-point projection for exceptional outputs.
template <typename T, int Bits>
__global__ void __launch_bounds__(256)
    DequantizeInt32GemmOutputKernel(const int32_t* __restrict__ c_i32, const float* __restrict__ a_scales,
                                    const float* __restrict__ w_scales, const T* __restrict__ a,
                                    const uint8_t* __restrict__ weight, const T* __restrict__ scales,
                                    T* __restrict__ out, int m, int n, int k, int group_size) {
  const int n4 = n >> 2;
  const int64_t total = static_cast<int64_t>(m) * n4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / n4);
  const int col4 = static_cast<int>(idx - static_cast<int64_t>(row) * n4);
  const int4 acc = reinterpret_cast<const int4*>(c_i32)[idx];
  const float sa = __ldg(&a_scales[row]);
  const float4 sw = __ldg(reinterpret_cast<const float4*>(w_scales) + col4);
  const RowScale scale_sum(sa);
  const auto project = [&](int lane, int32_t sum, float s) {
    if (isfinite(sa) && isfinite(s)) return scale_sum(sum, s);
    if (isnan(sa)) return sa;
    if (isnan(s)) return s;
    return ProjectNonFinite<T, Bits>(a + static_cast<int64_t>(row) * k, weight, scales, 4 * col4 + lane, n, k,
                                     group_size);
  };
  const uint32_t p0 = Convert<T>::Pack(project(0, acc.x, sw.x), project(1, acc.y, sw.y));
  const uint32_t p1 = Convert<T>::Pack(project(2, acc.z, sw.z), project(3, acc.w, sw.w));
  reinterpret_cast<uint2*>(out)[idx] = make_uint2(p0, p1);
}

#endif  // __CUDACC__

}  // namespace dequant
}  // namespace onnxruntime::llm::kernels::fpA_intB_gemv
