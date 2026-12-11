// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/quantization/matmul_packed_ptq1.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace matmul_packed_ptq1 {

namespace {

template <typename CudaT, typename OutT>
__device__ __forceinline__ OutT Ptq1FinalizeScalar(
    float sum, const float* global_scale, int activation_type, float softcap) {
  const float scaled = global_scale ? (sum * *global_scale) : sum;
  if (activation_type == 0) {
    if constexpr (std::is_same_v<OutT, float>) {
      return scaled;
    } else {
      return gguf_cuda::FloatToCudaType<OutT>(scaled);
    }
  }
  const float v = gguf_cuda::CudaTypeToFloat<CudaT>(gguf_cuda::FloatToCudaType<CudaT>(scaled));
  float res = v;
  if (activation_type == 1) {
    const float pos = v < 0.0f ? 0.0f : v;
    res = pos * pos;
  } else if (activation_type == 2) {
    res = v / (1.0f + expf(-v));
  } else if (activation_type == 3 && softcap > 0.0f) {
    res = softcap * tanhf(v / softcap);
  }
  if constexpr (std::is_same_v<OutT, float>) {
    return res;
  } else {
    return gguf_cuda::FloatToCudaType<OutT>(res);
  }
}

struct Ptq1U31Div {
  uint32_t d{1};
  uint32_t magic{1};
  uint32_t shift{0};
  bool is_one{true};

  static Ptq1U31Div Make(uint32_t divisor) {
    Ptq1U31Div res{};
    res.d = divisor ? divisor : 1u;
    if (res.d == 1u) {
      res.is_one = true;
      return res;
    }
    res.is_one = false;
    uint32_t l = 0;
    while ((uint64_t{1} << l) < res.d) {
      ++l;
    }
    const uint64_t two_pow = uint64_t{1} << (31u + l);
    res.magic = static_cast<uint32_t>((two_pow + res.d - 1u) / res.d);
    res.shift = 31u + l;
    return res;
  }

  __device__ __forceinline__ int Div(int n) const {
    if (is_one) return n;
    return static_cast<int>((static_cast<uint64_t>(static_cast<uint32_t>(n)) * magic) >> shift);
  }
};

inline bool CanUseMatMulPackedPtq1Fast(const MatMulPackedParams& params) {
  static const bool enabled = []() {
    const char* v = std::getenv("ORT_MATMUL_PACKED_PTQ1_FAST");
    return v == nullptr || std::atoi(v) != 0;
  }();
  return enabled &&
         params.ggml_type == gguf_quant::kGgmlTypePTQ1_0 &&
         params.bf16_tc_supported &&
         params.global_scale == nullptr &&
         (params.k % 128) == 0;
}

inline constexpr int kPtq1PlanarThreads = 128;
inline constexpr int kPtq1PlanarMaxRows = 16;
inline constexpr int kPtq1PlanarSmemFloats = 4096;  // 16 KiB target
inline constexpr size_t kPtq1MaxStaticSmemBytes = 48u * 1024u;

inline constexpr int Ptq1PlanarRowsPerItem(int m_cols) {
  return m_cols <= 4 ? 4 : 2;
}

inline int Ptq1PlanarRowsPerCta(int bpr, int m_cols, int n_rows, int rows_per_item) {
  int rmax = kPtq1PlanarSmemFloats / std::max(1, m_cols * (bpr + 1));
  rmax = std::clamp(rmax, rows_per_item, kPtq1PlanarMaxRows);
  rmax -= (rmax % rows_per_item);
  if (rmax < rows_per_item) rmax = rows_per_item;

  int best = rows_per_item;
  double best_util = 0.0;
  for (int r = rows_per_item; r <= rmax; r += rows_per_item) {
    const int items = (r / rows_per_item) * bpr;
    const int iters = (items + kPtq1PlanarThreads - 1) / kPtq1PlanarThreads;
    const double util = static_cast<double>(items) / static_cast<double>(iters * kPtq1PlanarThreads);
    if (util > best_util + 1e-9) {
      best_util = util;
      best = r;
    }
    if (util > 0.999) break;
  }
  (void)n_rows;
  return best;
}

inline size_t Ptq1PlanarSmemBytes(int bpr, int m_cols, int n_rows) {
  const int rpi = Ptq1PlanarRowsPerItem(m_cols);
  const int rpc = Ptq1PlanarRowsPerCta(bpr, m_cols, n_rows, rpi);
  return static_cast<size_t>(m_cols) * static_cast<size_t>(rpc) * static_cast<size_t>(bpr + 1) * sizeof(float);
}

// Choose BM = 64 whenever M <= 64, or when M <= 256 and N <= 2048 so narrow projections fill all SMs without
// doubling weight reads on wide projections at M = 128.
inline int ChoosePtq1MmqTileM(int m, int n) {
  if (m <= 64 || (m <= 256 && n <= 2048)) {
    return 64;
  }
  return 128;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define ORT_PTQ1_SM80_ONLY(stmt) __trap()
#else
#define ORT_PTQ1_SM80_ONLY(stmt) stmt
#endif

__device__ __forceinline__ void Ptq1PdlWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void Ptq1PdlLaunchDependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t Ptq1LoadU32Unaligned(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

template <bool kAligned4>
__device__ __forceinline__ uint32_t Ptq1LoadWeightWord(const uint8_t* blk, int word_idx) {
  if constexpr (kAligned4) {
    return __ldg(reinterpret_cast<const uint32_t*>(blk) + word_idx);
  } else {
    return Ptq1LoadU32Unaligned(blk + word_idx * 4);
  }
}

__device__ __forceinline__ int Ptq1Int4Lane(const int4& v, int idx) {
  switch (idx & 3) {
    case 0:
      return v.x;
    case 1:
      return v.y;
    case 2:
      return v.z;
    default:
      return v.w;
  }
}

__device__ __forceinline__ uint32_t Ptq1TritStep(uint32_t& vlo, uint32_t& vhi) {
  const uint32_t wlo = vlo * 3u;
  const uint32_t whi = vhi * 3u;
  vlo = wlo & 0x00FF00FFu;
  vhi = whi & 0x00FF00FFu;
  return __byte_perm(wlo, whi, 0x7531u);
}

__device__ __forceinline__ int Ptq1TritsToSignedBytes(uint32_t digits) {
  return static_cast<int>(((digits ^ 0x80808080u) - 0x01010101u) ^ 0x80808080u);
}

// Per-32-element INT8 activation scale. fmaxf drops NaN and a non-finite amax quantizes every element to 0, so a NaN
// scale is used for any non-finite sub-block to keep NaN/Inf activations from producing finite outputs.
__device__ __forceinline__ float Ptq1ActivationScale(float amax, float xi) {
  const bool non_finite = __any_sync(0xffffffffu, !isfinite(xi));
  return non_finite ? __int_as_float(0x7fffffff) : amax * (1.0f / 127.0f);
}

__device__ __forceinline__ int Ptq1QuantizeElem(float xi, float amax, float inv_d) {
  if (!(amax > 0.0f) || !isfinite(amax) || !isfinite(xi)) return 0;
  const float scaled = isfinite(inv_d) ? (xi * inv_d) : (__fdiv_rn(xi, amax) * 127.0f);
  return max(-127, min(127, __float2int_rn(scaled)));
}

// ============================================================================
// Part 1: PTQ1_0 Decode & Small-Batch (1 <= M <= 8) Planar Q8_1 + 2D __dp4a
// ============================================================================

template <typename CudaT, bool kUsePdl>
__global__ __launch_bounds__(256) void QuantizePtq1PlanarKernel(
    const CudaT* __restrict__ a,
    uint8_t* __restrict__ y_planar,
    int k,
    int nblk) {
  __shared__ alignas(16) int8_t s_q[2][128];
  __shared__ alignas(16) uint32_t s_ds[2][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int kb_local = warp >> 2;
  const int sub = warp & 3;
  const int kb = static_cast<int>(blockIdx.x) * 2 + kb_local;
  const int row = static_cast<int>(blockIdx.y);

  if constexpr (kUsePdl) {
    Ptq1PdlWait();
  }

  float xi = 0.0f;
  if (kb < nblk) {
    const int col = kb * 128 + sub * 32 + lane;
    xi = gguf_cuda::CudaTypeToFloat<CudaT>(a[static_cast<int64_t>(row) * k + col]);
  }

  if constexpr (kUsePdl) {
    // Allow the dependent GEMV kernel to start issuing constant weight loads immediately.
    Ptq1PdlLaunchDependents();
  }

  if (kb < nblk) {
    float amax = fabsf(xi);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = Ptq1ActivationScale(amax, xi);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = Ptq1QuantizeElem(xi, amax, inv_d);
    s_q[kb_local][sub * 32 + lane] = static_cast<int8_t>(q);

    int isum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      isum += __shfl_xor_sync(0xffffffffu, isum, off);
    }
    if (lane == 0) {
      const uint16_t d_bits = __half_as_ushort(__float2half(d));
      const uint16_t sum_bits = static_cast<uint16_t>(static_cast<int16_t>(isum));
      s_ds[kb_local][sub] = static_cast<uint32_t>(d_bits) | (static_cast<uint32_t>(sum_bits) << 16);
    }
  }
  __syncthreads();

  int4* y_row = reinterpret_cast<int4*>(y_planar + static_cast<int64_t>(row) * nblk * 144);
  if (tid < 16) {
    const int b_loc = tid >> 3;
    const int plane = tid & 7;
    const int kb_out = static_cast<int>(blockIdx.x) * 2 + b_loc;
    if (kb_out < nblk) {
      y_row[plane * nblk + kb_out] = reinterpret_cast<const int4*>(s_q[b_loc])[plane];
    }
  } else if (tid < 18) {
    const int b_loc = tid - 16;
    const int kb_out = static_cast<int>(blockIdx.x) * 2 + b_loc;
    if (kb_out < nblk) {
      y_row[8 * nblk + kb_out] = *reinterpret_cast<const int4*>(s_ds[b_loc]);
    }
  }
}

template <int ROWS, bool kAligned4>
__device__ __forceinline__ void Ptq1LoadBlockWords(
    const uint8_t* const (&bq)[ROWS],
    uint32_t (&w)[ROWS][7]) {
#pragma unroll
  for (int i = 0; i < ROWS; ++i) {
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      w[i][k] = Ptq1LoadWeightWord<kAligned4>(bq[i], k);
    }
  }
}

template <int M_COLS, int ROWS>
__device__ __forceinline__ void Ptq1PlanarBlockDotFromWords(
    const uint32_t (&w)[ROWS][7],
    const int4* const (&ycol)[M_COLS],
    int kbx,
    int nblk,
    float (&result)[M_COLS][ROWS]) {
  int4 dsraw[M_COLS];
#pragma unroll
  for (int j = 0; j < M_COLS; ++j) {
    dsraw[j] = __ldg(ycol[j] + 8 * nblk + kbx);
  }

  int sumi[M_COLS][ROWS];
  float acc[M_COLS][ROWS];
#pragma unroll
  for (int j = 0; j < M_COLS; ++j) {
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
      sumi[j][i] = 0;
      acc[j][i] = 0.0f;
    }
  }

  auto fold = [&](int sub) {
#pragma unroll
    for (int j = 0; j < M_COLS; ++j) {
      const uint32_t ds_u32 = static_cast<uint32_t>(Ptq1Int4Lane(dsraw[j], sub));
      const float d8 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds_u32 & 0xFFFFu)));
      const int isum = static_cast<int>(static_cast<int16_t>(static_cast<uint16_t>(ds_u32 >> 16)));
#pragma unroll
      for (int i = 0; i < ROWS; ++i) {
        acc[j][i] = __fmaf_rn(d8, static_cast<float>(sumi[j][i] - isum), acc[j][i]);
        sumi[j][i] = 0;
      }
    }
  };

  uint32_t vlo[ROWS][4];
  uint32_t vhi[ROWS][4];
#pragma unroll
  for (int i = 0; i < ROWS; ++i) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      vlo[i][g] = __byte_perm(w[i][g], 0u, 0x4140u);
      vhi[i][g] = __byte_perm(w[i][g], 0u, 0x4342u);
    }
  }

#pragma unroll
  for (int t = 0; t < 5; ++t) {
    int4 u[M_COLS];
#pragma unroll
    for (int j = 0; j < M_COLS; ++j) {
      u[j] = __ldg(ycol[j] + t * nblk + kbx);
    }
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int q = static_cast<int>(Ptq1TritStep(vlo[i][g], vhi[i][g]));
#pragma unroll
        for (int j = 0; j < M_COLS; ++j) {
          sumi[j][i] = __dp4a(q, Ptq1Int4Lane(u[j], g), sumi[j][i]);
        }
      }
    }
    if (t == 1) fold(0);
    if (t == 3) fold(1);
  }

  uint32_t vlo2[ROWS][2];
  uint32_t vhi2[ROWS][2];
#pragma unroll
  for (int i = 0; i < ROWS; ++i) {
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      vlo2[i][g] = __byte_perm(w[i][4 + g], 0u, 0x4140u);
      vhi2[i][g] = __byte_perm(w[i][4 + g], 0u, 0x4342u);
    }
  }

  int4 u2[M_COLS];
#pragma unroll
  for (int t = 0; t < 5; ++t) {
    if ((t & 1) == 0) {
#pragma unroll
      for (int j = 0; j < M_COLS; ++j) {
        u2[j] = __ldg(ycol[j] + (5 + (t >> 1)) * nblk + kbx);
      }
    }
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const int q = static_cast<int>(Ptq1TritStep(vlo2[i][g], vhi2[i][g]));
        const int w_idx = (20 + 2 * t + g) & 3;
#pragma unroll
        for (int j = 0; j < M_COLS; ++j) {
          sumi[j][i] = __dp4a(q, Ptq1Int4Lane(u2[j], w_idx), sumi[j][i]);
        }
      }
    }
    if (t == 1) fold(2);
  }

  float d_w[ROWS];
#pragma unroll
  for (int i = 0; i < ROWS; ++i) {
    const uint32_t w6 = w[i][6];
    d_w[i] = __half2float(__ushort_as_half(static_cast<uint16_t>(w6 >> 16)));
    uint32_t v = __byte_perm(w6, 0u, 0x4140u);
#pragma unroll
    for (int t = 0; t < 4; t += 2) {
      const uint32_t w0 = v * 3u;
      v = w0 & 0x00FF00FFu;
      const uint32_t w1 = v * 3u;
      v = w1 & 0x00FF00FFu;
      const int q = static_cast<int>(__byte_perm(w0, w1, 0x7531u));
#pragma unroll
      for (int j = 0; j < M_COLS; ++j) {
        sumi[j][i] = __dp4a(q, Ptq1Int4Lane(u2[j], 2 + (t >> 1)), sumi[j][i]);
      }
    }
  }
  fold(3);

#pragma unroll
  for (int j = 0; j < M_COLS; ++j) {
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
      result[j][i] = __fmul_rn(d_w[i], acc[j][i]);
    }
  }
}

template <typename CudaT, typename OutT, int M_COLS, int ROWS, bool kAligned4, bool kUsePdl>
__global__ __launch_bounds__(kPtq1PlanarThreads, (M_COLS <= 2 ? 4 : (M_COLS <= 4 ? 3 : 2))) void MatMulPackedPtq1GemvKernel(
    const uint8_t* __restrict__ y_planar,
    MatMulPackedParams p,
    OutT* __restrict__ out,
    int rows_per_cta,
    Ptq1U31Div bpr_div,
    Ptq1U31Div rpc_div) {
  extern __shared__ float partials[];  // [M_COLS][rows_per_cta][bpr + 1]

  const int bpr = p.k >> 7;
  const int bprp = bpr + 1;
  const int nblk = bpr;
  const int row0 = rows_per_cta * static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int n_rows_cta = min(rows_per_cta, p.n - row0);
  if (n_rows_cta <= 0) return;

  const int4* ycol[M_COLS];
#pragma unroll
  for (int j = 0; j < M_COLS; ++j) {
    ycol[j] = reinterpret_cast<const int4*>(y_planar + static_cast<int64_t>(j) * nblk * 144);
  }

  const int n_items = (rows_per_cta / ROWS) * bpr;

  if constexpr (kUsePdl) {
    // Issue the first wave's constant weight loads BEFORE waiting on the activation quantizer.
    uint32_t w_first[ROWS][7];
    int rg0 = 0;
    int kbx0 = 0;
    const bool has_first = (tid < n_items);
    if (has_first) {
      rg0 = bpr_div.Div(tid);
      kbx0 = tid - rg0 * bpr;
      const uint8_t* bq0[ROWS];
#pragma unroll
      for (int i = 0; i < ROWS; ++i) {
        int r = rg0 * ROWS + i;
        r = (r < n_rows_cta) ? r : (n_rows_cta - 1);
        bq0[i] = p.b_data + static_cast<int64_t>(row0 + r) * p.row_bytes + static_cast<int64_t>(kbx0) * 28;
      }
      Ptq1LoadBlockWords<ROWS, kAligned4>(bq0, w_first);
    }

    Ptq1PdlWait();

    if (has_first) {
      float dots0[M_COLS][ROWS];
      Ptq1PlanarBlockDotFromWords<M_COLS, ROWS>(w_first, ycol, kbx0, nblk, dots0);
#pragma unroll
      for (int j = 0; j < M_COLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
          partials[(j * rows_per_cta + rg0 * ROWS + i) * bprp + kbx0] = dots0[j][i];
        }
      }
    }

    for (int idx = tid + kPtq1PlanarThreads; idx < n_items; idx += kPtq1PlanarThreads) {
      const int rg = bpr_div.Div(idx);
      const int kbx = idx - rg * bpr;
      const uint8_t* bq[ROWS];
#pragma unroll
      for (int i = 0; i < ROWS; ++i) {
        int r = rg * ROWS + i;
        r = (r < n_rows_cta) ? r : (n_rows_cta - 1);
        bq[i] = p.b_data + static_cast<int64_t>(row0 + r) * p.row_bytes + static_cast<int64_t>(kbx) * 28;
      }
      uint32_t w[ROWS][7];
      Ptq1LoadBlockWords<ROWS, kAligned4>(bq, w);
      float dots[M_COLS][ROWS];
      Ptq1PlanarBlockDotFromWords<M_COLS, ROWS>(w, ycol, kbx, nblk, dots);
#pragma unroll
      for (int j = 0; j < M_COLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
          partials[(j * rows_per_cta + rg * ROWS + i) * bprp + kbx] = dots[j][i];
        }
      }
    }
  } else {
    for (int idx = tid; idx < n_items; idx += kPtq1PlanarThreads) {
      const int rg = bpr_div.Div(idx);
      const int kbx = idx - rg * bpr;
      const uint8_t* bq[ROWS];
#pragma unroll
      for (int i = 0; i < ROWS; ++i) {
        int r = rg * ROWS + i;
        r = (r < n_rows_cta) ? r : (n_rows_cta - 1);
        bq[i] = p.b_data + static_cast<int64_t>(row0 + r) * p.row_bytes + static_cast<int64_t>(kbx) * 28;
      }
      uint32_t w[ROWS][7];
      Ptq1LoadBlockWords<ROWS, kAligned4>(bq, w);
      float dots[M_COLS][ROWS];
      Ptq1PlanarBlockDotFromWords<M_COLS, ROWS>(w, ycol, kbx, nblk, dots);
#pragma unroll
      for (int j = 0; j < M_COLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
          partials[(j * rows_per_cta + rg * ROWS + i) * bprp + kbx] = dots[j][i];
        }
      }
    }
  }

  __syncthreads();

  if constexpr (kUsePdl) {
    Ptq1PdlLaunchDependents();
  }

  // Fast 4-accumulator per-(col, row) epilogue: identical summation order across all M_COLS = 1..8
  // because each output's (s0 + s1) + (s2 + s3) depends solely on bpr (K / 128).
  const int total_outputs = M_COLS * rows_per_cta;
  for (int p_idx = tid; p_idx < total_outputs; p_idx += kPtq1PlanarThreads) {
    const int j = rpc_div.Div(p_idx);
    const int r = p_idx - j * rows_per_cta;
    const int row = row0 + r;
    if (row < p.n) {
      const float* sp = partials + (j * rows_per_cta + r) * bprp;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      int kbx = 0;
      for (; kbx + 4 <= bpr; kbx += 4) {
        s0 += sp[kbx + 0];
        s1 += sp[kbx + 1];
        s2 += sp[kbx + 2];
        s3 += sp[kbx + 3];
      }
      for (; kbx < bpr; ++kbx) {
        s0 += sp[kbx];
      }
      const float sum = (s0 + s1) + (s2 + s3);
      out[static_cast<int64_t>(j) * p.n + row] =
          Ptq1FinalizeScalar<CudaT, OutT>(
              sum, p.global_scale, p.activation_type, p.softcap);
    }
  }
}

#define ORT_PTQ1_LAUNCH_OPT_PDL(use_pdl_flag, grid_dim, block_dim, smem_bytes, cuda_stream, kern_pdl, kern_std, ...) \
  do {                                                                                                               \
    bool launched_pdl_ = false;                                                                                      \
    if (use_pdl_flag) {                                                                                              \
      cudaLaunchConfig_t cfg_{};                                                                                     \
      cfg_.gridDim = (grid_dim);                                                                                     \
      cfg_.blockDim = (block_dim);                                                                                   \
      cfg_.dynamicSmemBytes = (smem_bytes);                                                                          \
      cfg_.stream = (cuda_stream);                                                                                   \
      cudaLaunchAttribute attr_[1];                                                                                  \
      attr_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;                                              \
      attr_[0].val.programmaticStreamSerializationAllowed = 1;                                                       \
      cfg_.attrs = attr_;                                                                                            \
      cfg_.numAttrs = 1;                                                                                             \
      if (cudaLaunchKernelEx(&cfg_, kern_pdl, __VA_ARGS__) == cudaSuccess) {                                         \
        launched_pdl_ = true;                                                                                        \
      } else {                                                                                                       \
        static_cast<void>(cudaGetLastError());                                                                       \
      }                                                                                                              \
    }                                                                                                                \
    if (!launched_pdl_) {                                                                                            \
      kern_std<<<(grid_dim), (block_dim), (smem_bytes), (cuda_stream)>>>(__VA_ARGS__);                               \
    }                                                                                                                \
  } while (0)

template <typename CudaT, typename OutT, int M_COLS>
void LaunchMatMulPackedPtq1GemvCols(
    cudaStream_t stream,
    bool use_pdl,
    const uint8_t* y_planar,
    const MatMulPackedParams& params,
    OutT* y) {
  constexpr int kRows = Ptq1PlanarRowsPerItem(M_COLS);
  const int bpr = params.k >> 7;
  const int rows_per_cta = Ptq1PlanarRowsPerCta(bpr, M_COLS, params.n, kRows);
  const size_t smem = static_cast<size_t>(M_COLS) * static_cast<size_t>(rows_per_cta) *
                      static_cast<size_t>(bpr + 1) * sizeof(float);
  const Ptq1U31Div bpr_div = Ptq1U31Div::Make(static_cast<uint32_t>(bpr));
  const Ptq1U31Div rpc_div = Ptq1U31Div::Make(static_cast<uint32_t>(rows_per_cta));
  const dim3 grid(static_cast<unsigned int>((params.n + rows_per_cta - 1) / rows_per_cta));
  const dim3 block(kPtq1PlanarThreads);
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(params.b_data) & 3u) == 0u) &&
                        ((params.row_bytes & 3) == 0);
  const bool gemv_pdl = use_pdl && params.b_is_constant;
  if (aligned4) {
    ORT_PTQ1_LAUNCH_OPT_PDL(
        gemv_pdl, grid, block, smem, stream,
        (MatMulPackedPtq1GemvKernel<CudaT, OutT, M_COLS, kRows, true, true>),
        (MatMulPackedPtq1GemvKernel<CudaT, OutT, M_COLS, kRows, true, false>),
        y_planar, params, y, rows_per_cta, bpr_div, rpc_div);
  } else {
    ORT_PTQ1_LAUNCH_OPT_PDL(
        gemv_pdl, grid, block, smem, stream,
        (MatMulPackedPtq1GemvKernel<CudaT, OutT, M_COLS, kRows, false, true>),
        (MatMulPackedPtq1GemvKernel<CudaT, OutT, M_COLS, kRows, false, false>),
        y_planar, params, y, rows_per_cta, bpr_div, rpc_div);
  }
}

// ============================================================================
// Part 2: PTQ1_0 Prefill (M > 8) INT8 Tensor-Core (m16n8k32.s32.s8.s8.s32) MMQ
// ============================================================================

inline constexpr int kPtq1MmqMagic = 0x4B400000;
inline constexpr int kPtq1MmqRowInts = 36;

__device__ __forceinline__ void Ptq1Cp16Async(uint32_t smem, const void* gmem) {
  ORT_PTQ1_SM80_ONLY(asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem), "l"(gmem)));
}

__device__ __forceinline__ void Ptq1CpCommit() {
  ORT_PTQ1_SM80_ONLY(asm volatile("cp.async.commit_group;"));
}

template <int kKeepGroups>
__device__ __forceinline__ void Ptq1CpWait() {
  ORT_PTQ1_SM80_ONLY(asm volatile("cp.async.wait_group %0;" ::"n"(kKeepGroups)));
}

__device__ __forceinline__ void Ptq1LdsmX4(int (&r)[4], uint32_t smem_addr) {
  ORT_PTQ1_SM80_ONLY(asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr)));
}

__device__ __forceinline__ void Ptq1LdsmX2(int (&r)[2], uint32_t smem_addr) {
  ORT_PTQ1_SM80_ONLY(asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(smem_addr)));
}

__device__ __forceinline__ void Ptq1MmaS8Magic(int (&d)[4], const int (&a)[4], int b0, int b1) {
  ORT_PTQ1_SM80_ONLY({
    const int m = kPtq1MmqMagic;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(m));
  });
}

__device__ __forceinline__ float Ptq1LdsF32(uint32_t smem_addr) {
  float v = 0.0f;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(smem_addr));
  return v;
}

__device__ __forceinline__ void Ptq1StsB32(uint32_t smem_addr, int v) {
  asm volatile("st.shared.b32 [%0], %1;" ::"r"(smem_addr), "r"(v) : "memory");
}

template <typename CudaT, bool kUsePdl>
__global__ __launch_bounds__(256) void QuantizePtq1MmqKernel(
    const CudaT* __restrict__ a,
    int32_t* __restrict__ y_mmq,
    int m,
    int m_pad,
    int k,
    unsigned int* __restrict__ splitk_counters,
    int num_splitk_counters) {
  __shared__ alignas(16) int32_t s_rec[8][kPtq1MmqRowInts];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int kb = static_cast<int>(blockIdx.x);
  const int col0 = static_cast<int>(blockIdx.y) * 8;
  const int col = col0 + warp;

  if constexpr (kUsePdl) {
    Ptq1PdlWait();
  }

  // The MMQ kernel that follows reads these split-K counters only after it has waited for this grid to complete.
  if (blockIdx.x == 0 && blockIdx.y == 0) {
    for (int i = tid; i < num_splitk_counters; i += 256) {
      splitk_counters[i] = 0u;
    }
  }

  float x_vals[4] = {};
  if (col < m) {
    const CudaT* a_row = a + static_cast<int64_t>(col) * k + kb * 128;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      x_vals[s] = gguf_cuda::CudaTypeToFloat<CudaT>(a_row[s * 32 + lane]);
    }
  }

  if constexpr (kUsePdl) {
    Ptq1PdlLaunchDependents();
  }

  if (col < m) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float xi = x_vals[s];
      float amax = fabsf(xi);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const float d = Ptq1ActivationScale(amax, xi);
      const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const int q = Ptq1QuantizeElem(xi, amax, inv_d);

      const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
      const uint32_t q01 = qb | (__shfl_down_sync(0xffffffffu, qb, 1) << 8);
      const uint32_t q0123 = q01 | (__shfl_down_sync(0xffffffffu, q01, 2) << 16);
      if ((lane & 3) == 0) {
        s_rec[warp][4 + s * 8 + (lane >> 2)] = static_cast<int32_t>(q0123);
      }
      if (lane == 0) {
        s_rec[warp][s] = __float_as_int(d);
      }
    }
  } else if (col < m_pad) {
    for (int i = lane; i < kPtq1MmqRowInts; i += 32) {
      s_rec[warp][i] = 0;
    }
  }
  __syncthreads();

  const int n_rows_cta = min(8, m_pad - col0);
  if (n_rows_cta > 0 && tid < n_rows_cta * 9) {
    const int r_loc = tid / 9;
    const int vec_idx = tid - r_loc * 9;
    int4* dst = reinterpret_cast<int4*>(
        y_mmq + (static_cast<int64_t>(kb) * m_pad + col0 + r_loc) * kPtq1MmqRowInts);
    dst[vec_idx] = reinterpret_cast<const int4*>(s_rec[r_loc])[vec_idx];
  }
}

// ============================================================================
// Fused input FastWalshHadamard (block 1024) + INT8 activation quantization
// ============================================================================

// One 1024-element block of A transformed with FastWalshHadamard1024Kernel's arithmetic by 128 threads: the signs
// multiply A, H runs in FP32, the result is scaled by inv_sqrt and rounded to CudaT, so the quantized values equal
// those of a separate FastWalshHadamard node. On return s_h[r][c] holds block element r * 32 + c (32 rows of one
// 32-element quantization group each) and the block is synchronized.
template <typename CudaT, bool kUsePdl>
__device__ __forceinline__ void Ptq1Fwht1024ToShared(const CudaT* __restrict__ xr, const float* __restrict__ signs,
                                                     float inv_sqrt, float (*s_h)[33]) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float v[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int idx = warp * 256 + e * 32 + lane;
    float val = gguf_cuda::CudaTypeToFloat<CudaT>(xr[idx]);
    if (signs != nullptr) {
      val *= __ldg(signs + idx);
    }
    v[e] = val;
  }
  if constexpr (kUsePdl) {
    Ptq1PdlLaunchDependents();
  }
#pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    const bool hi = (lane & h) != 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float other = __shfl_xor_sync(0xffffffffu, v[e], h);
      v[e] = hi ? (other - v[e]) : (v[e] + other);
    }
  }
#pragma unroll
  for (int base = 0; base < 8; base += 2) {
    const float a = v[base];
    const float b = v[base + 1];
    v[base] = a + b;
    v[base + 1] = a - b;
  }
#pragma unroll
  for (int base = 0; base < 8; base += 4) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float a = v[base + j];
      const float b = v[base + j + 2];
      v[base + j] = a + b;
      v[base + j + 2] = a - b;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = v[j];
    const float b = v[j + 4];
    v[j] = a + b;
    v[j + 4] = a - b;
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    s_h[warp * 8 + e][lane] = v[e];
  }
  __syncthreads();
  float out[8];
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int r_sub = warp + pass * 4;
    const float a0 = s_h[r_sub][lane];
    const float a1 = s_h[r_sub + 8][lane];
    const float a2 = s_h[r_sub + 16][lane];
    const float a3 = s_h[r_sub + 24][lane];
    const float t0 = a0 + a1;
    const float t1 = a0 - a1;
    const float t2 = a2 + a3;
    const float t3 = a2 - a3;
    const float u[4] = {t0 + t2, t1 + t3, t0 - t2, t1 - t3};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      out[pass * 4 + m] = gguf_cuda::CudaTypeToFloat<CudaT>(gguf_cuda::FloatToCudaType<CudaT>(u[m] * inv_sqrt));
    }
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      s_h[warp + pass * 4 + m * 8][lane] = out[pass * 4 + m];
    }
  }
  __syncthreads();
}

// Q8_1 quantization of 8 elements of a 32-element group by each of the group's 4 adjacent lanes (QuantizePtq1*Kernel's
// arithmetic): returns the 8 int8 values packed little-endian, the group scale d (NaN for a non-finite group) and isum.
__device__ __forceinline__ uint2 Ptq1QuantizeGroupOf4(const float (&x)[8], float& d, int& isum) {
  float amax = 0.0f;
  bool non_finite = false;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    amax = fmaxf(amax, fabsf(x[i]));
    non_finite |= !isfinite(x[i]);
  }
  int nf = non_finite ? 1 : 0;
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    nf |= __shfl_xor_sync(0xffffffffu, nf, off);
  }
  d = nf ? __int_as_float(0x7fffffff) : amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f && nf == 0) ? (127.0f / amax) : 0.0f;
  uint32_t packed[2] = {0u, 0u};
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int q = (nf == 0) ? Ptq1QuantizeElem(x[i], amax, inv_d) : 0;
    sum += q;
    packed[i >> 2] |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (8 * (i & 3));
  }
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  isum = sum;
  return make_uint2(packed[0], packed[1]);
}

// Decode/verify (M <= 8) planar Q8_1 layout of QuantizePtq1PlanarKernel; grid (K / 1024, M), 128 threads.
template <typename CudaT, bool kUsePdl>
__global__ __launch_bounds__(128) void QuantizePtq1PlanarFwhtKernel(
    const CudaT* __restrict__ a,
    const float* __restrict__ signs,
    float inv_sqrt,
    uint8_t* __restrict__ y_planar,
    int k,
    int nblk) {
  __shared__ float s_h[32][33];
  __shared__ alignas(16) int8_t s_q[8][128];
  __shared__ alignas(16) uint32_t s_ds[8][4];
  const int tid = static_cast<int>(threadIdx.x);
  const int blk = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);

  if constexpr (kUsePdl) {
    Ptq1PdlWait();
  }
  Ptq1Fwht1024ToShared<CudaT, kUsePdl>(a + static_cast<int64_t>(row) * k + blk * 1024,
                                       signs != nullptr ? signs + blk * 1024 : nullptr, inv_sqrt, s_h);
  // Thread t quantizes elements 8 * (t % 4) .. + 7 of group t / 4 (the block's element (t / 4) * 32 + ...).
  const int grp = tid >> 2;
  const int part = tid & 3;
  float x[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[i] = s_h[grp][part * 8 + i];
  }
  float d = 0.0f;
  int isum = 0;
  const uint2 q8 = Ptq1QuantizeGroupOf4(x, d, isum);
  *reinterpret_cast<uint2*>(&s_q[grp >> 2][(grp & 3) * 32 + part * 8]) = q8;
  if (part == 0) {
    const uint16_t d_bits = __half_as_ushort(__float2half(d));
    const uint16_t sum_bits = static_cast<uint16_t>(static_cast<int16_t>(isum));
    s_ds[grp >> 2][grp & 3] = static_cast<uint32_t>(d_bits) | (static_cast<uint32_t>(sum_bits) << 16);
  }
  __syncthreads();

  int4* y_row = reinterpret_cast<int4*>(y_planar + static_cast<int64_t>(row) * nblk * 144);
  if (tid < 72) {
    const int kb_loc = tid / 9;
    const int plane = tid - kb_loc * 9;
    const int kb = blk * 8 + kb_loc;
    y_row[plane * nblk + kb] = plane < 8 ? reinterpret_cast<const int4*>(s_q[kb_loc])[plane]
                                         : *reinterpret_cast<const int4*>(s_ds[kb_loc]);
  }
}

// Prefill (M > 8) MMQ record layout of QuantizePtq1MmqKernel; grid (K / 1024, m_pad), 128 threads.
template <typename CudaT, bool kUsePdl>
__global__ __launch_bounds__(128) void QuantizePtq1MmqFwhtKernel(
    const CudaT* __restrict__ a,
    const float* __restrict__ signs,
    float inv_sqrt,
    int32_t* __restrict__ y_mmq,
    int m,
    int m_pad,
    int k,
    unsigned int* __restrict__ splitk_counters,
    int num_splitk_counters) {
  __shared__ float s_h[32][33];
  __shared__ alignas(16) int32_t s_rec[8][kPtq1MmqRowInts];
  const int tid = static_cast<int>(threadIdx.x);
  const int blk = static_cast<int>(blockIdx.x);
  const int col = static_cast<int>(blockIdx.y);

  if constexpr (kUsePdl) {
    Ptq1PdlWait();
  }
  // The MMQ kernel that follows reads these stream-K counters only after it has waited for this grid to complete.
  if (blockIdx.x == 0 && blockIdx.y == 0) {
    for (int i = tid; i < num_splitk_counters; i += 128) {
      splitk_counters[i] = 0u;
    }
  }

  if (col < m) {
    Ptq1Fwht1024ToShared<CudaT, kUsePdl>(a + static_cast<int64_t>(col) * k + blk * 1024,
                                         signs != nullptr ? signs + blk * 1024 : nullptr, inv_sqrt, s_h);
    const int grp = tid >> 2;
    const int part = tid & 3;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[i] = s_h[grp][part * 8 + i];
    }
    float d = 0.0f;
    int isum = 0;
    const uint2 q8 = Ptq1QuantizeGroupOf4(x, d, isum);
    const int s = grp & 3;
    *reinterpret_cast<uint2*>(&s_rec[grp >> 2][4 + s * 8 + part * 2]) = q8;
    if (part == 0) {
      s_rec[grp >> 2][s] = __float_as_int(d);
    }
  } else {
    if constexpr (kUsePdl) {
      Ptq1PdlLaunchDependents();
    }
    for (int i = tid; i < 8 * kPtq1MmqRowInts; i += 128) {
      (&s_rec[0][0])[i] = 0;
    }
  }
  __syncthreads();

  if (tid < 72) {
    const int kb_loc = tid / 9;
    const int vec_idx = tid - kb_loc * 9;
    const int kb = blk * 8 + kb_loc;
    int4* dst = reinterpret_cast<int4*>(y_mmq + (static_cast<int64_t>(kb) * m_pad + col) * kPtq1MmqRowInts);
    dst[vec_idx] = reinterpret_cast<const int4*>(s_rec[kb_loc])[vec_idx];
  }
}
struct Ptq1MmqXRaw {
  uint32_t w0;
  uint32_t w1;
};

template <bool kAligned4>
__device__ __forceinline__ void Ptq1MmqXLoad(Ptq1MmqXRaw& r, const uint8_t* blk, int kq) {
  r.w0 = Ptq1LoadWeightWord<kAligned4>(blk, kq < 3 ? (2 * kq) : 6);
  r.w1 = (kq < 3) ? Ptq1LoadWeightWord<kAligned4>(blk, 2 * kq + 1) : 0u;
}

__device__ __forceinline__ void Ptq1MmqUnpackWord(uint32_t packed, int lane7, uint32_t row_smem) {
  uint32_t v_lo = __byte_perm(packed, 0u, 0x4140u);
  if (lane7 == 6) {
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const uint32_t first = v_lo * 3u;
      const uint32_t second = (first & 0x00FF00FFu) * 3u;
      v_lo = second & 0x00FF00FFu;
      const uint32_t digits = __byte_perm(first, second, 0x7531u);
      Ptq1StsB32(row_smem + 4u * static_cast<uint32_t>(30 + pair), Ptq1TritsToSignedBytes(digits));
    }
    return;
  }
  uint32_t v_hi = __byte_perm(packed, 0u, 0x4342u);
  const int dst_base = (lane7 < 4) ? lane7 : (16 + lane7);
  const int dst_stride = (lane7 < 4) ? 4 : 2;
#pragma unroll
  for (int t = 0; t < 5; ++t) {
    const uint32_t w_lo = v_lo * 3u;
    const uint32_t w_hi = v_hi * 3u;
    v_lo = w_lo & 0x00FF00FFu;
    v_hi = w_hi & 0x00FF00FFu;
    const uint32_t digits = __byte_perm(w_lo, w_hi, 0x7531u);
    Ptq1StsB32(row_smem + 4u * static_cast<uint32_t>(dst_base + t * dst_stride),
               Ptq1TritsToSignedBytes(digits));
  }
}

__device__ __forceinline__ void Ptq1MmqXStore(const Ptq1MmqXRaw& r, uint32_t row_smem, int kq) {
  if (kq < 3) {
    Ptq1MmqUnpackWord(r.w0, 2 * kq, row_smem);
    Ptq1MmqUnpackWord(r.w1, 2 * kq + 1, row_smem);
  } else {
    Ptq1MmqUnpackWord(r.w0, 6, row_smem);
    const float d_w = __half2float(__ushort_as_half(static_cast<uint16_t>(r.w0 >> 16)));
    Ptq1StsB32(row_smem + 4u * 32u, __float_as_int(d_w));
  }
}

template <int G>
__device__ __forceinline__ void Ptq1MmqYLoad(uint32_t dst_smem, const uint8_t* src_gmem, int m_grp) {
  constexpr int kChunks16B = (32 * kPtq1MmqRowInts * static_cast<int>(sizeof(int32_t))) / 16;  // 288
#pragma unroll
  for (int c0 = 0; c0 < kChunks16B; c0 += G) {
    const int c = c0 + m_grp;
    if (c0 + G <= kChunks16B || c < kChunks16B) {
      Ptq1Cp16Async(dst_smem + static_cast<uint32_t>(16 * c), src_gmem + 16 * c);
    }
  }
}

template <int RT>
__device__ __forceinline__ void Ptq1MmqComputeKBlock(
    float (&acc)[RT][4][4],
    uint32_t xs,
    uint32_t ys) {
  constexpr uint32_t kXS = 4u * kPtq1MmqRowInts;
  constexpr uint32_t kYS = 4u * kPtq1MmqRowInts;
  const uint32_t lane = threadIdx.x;
  const uint32_t g = lane >> 2;
  const uint32_t c = lane & 3u;

  const uint32_t xa = xs + (lane & 15u) * kXS + (lane >> 4) * 16u;
  const uint32_t ya = ys + (lane & 7u) * kYS + 16u + ((lane >> 3) & 1u) * 16u;
  const uint32_t xd = xs + g * kXS + 128u;
  const uint32_t yd = ys + (2u * c) * kYS;

  float dA[RT][2];
  float ndA[RT][2];
#pragma unroll
  for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      dA[rt][h] = Ptq1LdsF32(xd + static_cast<uint32_t>(rt * 16 + 8 * h) * kXS);
      ndA[rt][h] = -12582912.0f * dA[rt][h];
    }
  }

  // Keep one sub-block's A fragments live at a time (lower register pressure at 2 CTAs/SM).
#pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    int A[RT][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
      Ptq1LdsmX4(A[rt], xa + static_cast<uint32_t>(rt * 16) * kXS + static_cast<uint32_t>(s * 32));
    }
#pragma unroll
    for (int ct = 0; ct < 4; ++ct) {
      const float dB0 = Ptq1LdsF32(yd + static_cast<uint32_t>(ct * 8) * kYS + static_cast<uint32_t>(4 * s));
      const float dB1 = Ptq1LdsF32(yd + static_cast<uint32_t>(ct * 8 + 1) * kYS + static_cast<uint32_t>(4 * s));
      int B[2];
      Ptq1LdsmX2(B, ya + static_cast<uint32_t>(ct * 8) * kYS + static_cast<uint32_t>(s * 32));
#pragma unroll
      for (int rt = 0; rt < RT; ++rt) {
        int C[4];
        Ptq1MmaS8Magic(C, A[rt], B[0], B[1]);
        const float t0 = __fmaf_rn(__int_as_float(C[0]), dA[rt][0], ndA[rt][0]);
        const float t1 = __fmaf_rn(__int_as_float(C[1]), dA[rt][0], ndA[rt][0]);
        const float t2 = __fmaf_rn(__int_as_float(C[2]), dA[rt][1], ndA[rt][1]);
        const float t3 = __fmaf_rn(__int_as_float(C[3]), dA[rt][1], ndA[rt][1]);
        acc[rt][ct][0] = __fmaf_rn(t0, dB0, acc[rt][ct][0]);
        acc[rt][ct][1] = __fmaf_rn(t1, dB1, acc[rt][ct][1]);
        acc[rt][ct][2] = __fmaf_rn(t2, dB0, acc[rt][ct][2]);
        acc[rt][ct][3] = __fmaf_rn(t3, dB1, acc[rt][ct][3]);
      }
    }
  }
}

// Stream-K work partition (as in PrismML llama.cpp's mmq-pq2-j128): the grid is one persistent wave and CTA b runs the
// (tile, K-block) range [b * W / G, (b + 1) * W / G) of W = tiles * nblk, with tiles ordered m-tile fastest. A segment
// that covers a whole tile stores it directly. Any other segment stores an FP32 partial in slot (b, first ? 0 : 1) and
// adds its K-block count to the tile's counter; the segment that completes the count sums the partials of all
// contributing CTAs in K order before the epilogue, so results are deterministic for a given grid size.
struct Ptq1MmqStreamK {
  int enabled{0};
  int m_tiles{1};
  int64_t work{0};                  // tiles * nblk; >= gridDim.x so that every CTA owns at least one K-block
  float* partial{nullptr};          // [gridDim.x][2][BM * 64]
  unsigned int* counters{nullptr};  // [tiles], zeroed by QuantizePtq1MmqKernel
};

template <typename CudaT, typename OutT, int BM, bool kAligned4, bool kUsePdl>
__global__ __launch_bounds__(256, (BM == 64 ? 3 : 2)) void MatMulPackedPtq1MmqKernel(
    const int32_t* __restrict__ y_mmq,
    MatMulPackedParams p,
    OutT* __restrict__ out,
    int m_rt,
    int m_pad,
    Ptq1MmqStreamK sk) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  constexpr int kBN = 64;
  constexpr int kWC = BM / 32;
  constexpr int kWR = 8 / kWC;
  constexpr int kRT = (kBN / kWR) / 16;
  constexpr int kG = 256 / kWC;
  constexpr int kTileElems = BM * kBN;
  constexpr uint32_t kXS = 4u * kPtq1MmqRowInts;
  constexpr uint32_t kYS = 4u * kPtq1MmqRowInts;
  constexpr uint32_t kYBytes = static_cast<uint32_t>(BM) * kYS;
  constexpr uint32_t kXBytes = static_cast<uint32_t>(kBN) * kXS;
  constexpr uint32_t kSmemBytes = 2u * kYBytes + kXBytes;

  __shared__ alignas(16) uint8_t s_raw[kSmemBytes];
  __shared__ int s_is_last;
  const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(s_raw));
  float (*s_ep)[65] = reinterpret_cast<float (*)[65]>(s_raw);

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int wr = warp / kWC;
  const int wc = warp % kWC;
  const int m_grp = wr * 32 + lane;
  const int w_row_local = tid >> 2;
  const int kq = tid & 3;
  const int nblk = p.k >> 7;
  const int64_t y_kb_bytes = static_cast<int64_t>(m_pad) * kYS;
  const uint32_t row_smem = smem + 2u * kYBytes + static_cast<uint32_t>(w_row_local) * kXS;
  const uint32_t ycp = smem + static_cast<uint32_t>(wc * 32) * kYS;
  const uint32_t xw = smem + 2u * kYBytes + static_cast<uint32_t>(wr * kRT * 16) * kXS;
  const uint32_t yw = smem + static_cast<uint32_t>(wc * 32) * kYS;

  float acc[kRT][4][4];

  // Accumulates K-blocks [kb_start, kb_stop) of tile (row0, col0) into acc, then leaves acc in s_ep.
  auto run_segment = [&](int row0, int col0, int kb_start, int kb_stop, bool wait_pdl) {
#pragma unroll
    for (int rt = 0; rt < kRT; ++rt) {
#pragma unroll
      for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          acc[rt][ct][l] = 0.0f;
        }
      }
    }
    const int clamped_w_row = min(row0 + w_row_local, p.n - 1);
    const uint8_t* xblk = p.b_data + static_cast<int64_t>(clamped_w_row) * p.row_bytes +
                          static_cast<int64_t>(kb_start) * 28;
    const uint8_t* yb = reinterpret_cast<const uint8_t*>(y_mmq) + static_cast<int64_t>(kb_start) * y_kb_bytes +
                        static_cast<int64_t>(col0 + wc * 32) * kYS;
    const int nb = kb_stop - kb_start;

    Ptq1MmqXRaw xr{};
    // Constant weights may be loaded BEFORE waiting on QuantizePtq1MmqKernel.
    Ptq1MmqXLoad<kAligned4>(xr, xblk, kq);
    if constexpr (kUsePdl) {
      if (wait_pdl) Ptq1PdlWait();
    }
    __syncthreads();  // the previous segment's epilogue no longer reads s_ep
    Ptq1MmqYLoad<kG>(ycp, yb, m_grp);
    Ptq1CpCommit();
    Ptq1MmqXStore(xr, row_smem, kq);
    if (nb > 1) {
      yb += y_kb_bytes;
      xblk += 28;
      Ptq1MmqYLoad<kG>(ycp + kYBytes, yb, m_grp);
      Ptq1CpCommit();
      Ptq1MmqXLoad<kAligned4>(xr, xblk, kq);
      Ptq1CpWait<1>();
    } else {
      Ptq1CpWait<0>();
    }
    __syncthreads();

    for (int kb = 0; kb < nb; ++kb) {
      const uint32_t cur = static_cast<uint32_t>(kb & 1);
      Ptq1MmqComputeKBlock<kRT>(acc, xw, yw + cur * kYBytes);
      if (kb + 1 >= nb) break;
      __syncthreads();
      Ptq1MmqXStore(xr, row_smem, kq);
      if (kb + 2 < nb) {
        yb += y_kb_bytes;
        xblk += 28;
        Ptq1MmqYLoad<kG>(ycp + cur * kYBytes, yb, m_grp);
        Ptq1CpCommit();
        Ptq1MmqXLoad<kAligned4>(xr, xblk, kq);
        Ptq1CpWait<1>();
      } else {
        Ptq1CpWait<0>();
      }
      __syncthreads();
    }
    __syncthreads();

    const int g = lane >> 2;
    const int c = lane & 3;
#pragma unroll
    for (int rt = 0; rt < kRT; ++rt) {
#pragma unroll
      for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          const int m_loc = wc * 32 + ct * 8 + 2 * c + (l & 1);
          const int n_loc = wr * (kRT * 16) + rt * 16 + 8 * (l >> 1) + g;
          s_ep[m_loc][n_loc] = acc[rt][ct][l];
        }
      }
    }
    __syncthreads();
  };

  auto store_tile = [&](int row0, int col0) {
    for (int idx = tid; idx < kTileElems; idx += 256) {
      const int m_loc = idx >> 6;
      const int n_loc = idx & 63;
      const int m_glob = col0 + m_loc;
      const int n_glob = row0 + n_loc;
      if (m_glob < m_rt && n_glob < p.n) {
        out[static_cast<int64_t>(m_glob) * p.n + n_glob] =
            Ptq1FinalizeScalar<CudaT, OutT>(s_ep[m_loc][n_loc], p.global_scale, p.activation_type, p.softcap);
      }
    }
  };

  if (!sk.enabled) {
    const int row0 = static_cast<int>(blockIdx.x) * kBN;
    const int col0 = static_cast<int>(blockIdx.y) * BM;
    run_segment(row0, col0, 0, nblk, true);
    if constexpr (kUsePdl) {
      Ptq1PdlLaunchDependents();
    }
    store_tile(row0, col0);
    return;
  }

  const int64_t grid = gridDim.x;
  const int64_t b = blockIdx.x;
  const int64_t kbc_stop = (b + 1) * sk.work / grid;
  int64_t kbc = b * sk.work / grid;
  bool first = true;
  while (kbc < kbc_stop) {
    const int64_t t = kbc / nblk;
    const int kb_start = static_cast<int>(kbc - t * nblk);
    const int64_t kb_stop64 = kb_start + (kbc_stop - kbc);
    const int kb_stop = static_cast<int>(kb_stop64 < nblk ? kb_stop64 : nblk);
    const int row0 = static_cast<int>(t / sk.m_tiles) * kBN;
    const int col0 = static_cast<int>(t % sk.m_tiles) * BM;
    run_segment(row0, col0, kb_start, kb_stop, first);

    if (kb_start == 0 && kb_stop == nblk) {
      store_tile(row0, col0);
    } else {
      float* slot = sk.partial + (b * 2 + (first ? 0 : 1)) * kTileElems;
      for (int idx = tid; idx < kTileElems; idx += 256) {
        const int m_loc = idx >> 6;
        const int n_loc = idx & 63;
        if (col0 + m_loc < m_rt && row0 + n_loc < p.n) {
          __stcg(slot + idx, s_ep[m_loc][n_loc]);
        }
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        const unsigned int len = static_cast<unsigned int>(kb_stop - kb_start);
        const unsigned int prev = atomicAdd(sk.counters + t, len);
        s_is_last = (prev + len == static_cast<unsigned int>(nblk)) ? 1 : 0;
      }
      __syncthreads();
      if (s_is_last) {
        __threadfence();
        // Contributors are the CTAs whose ranges intersect [t * nblk, (t + 1) * nblk), in K order. A contributor that
        // starts inside the tile stored its first segment (slot 0); one that started earlier stored its last (slot 1).
        const int64_t t_begin = t * nblk;
        const int64_t t_end = t_begin + nblk;
        const int64_t c_first = ((t_begin + 1) * grid + sk.work - 1) / sk.work - 1;
        const int64_t c_last = (t_end * grid + sk.work - 1) / sk.work - 1;
        for (int idx = tid; idx < kTileElems; idx += 256) {
          const int m_loc = idx >> 6;
          const int n_loc = idx & 63;
          const int m_glob = col0 + m_loc;
          const int n_glob = row0 + n_loc;
          if (m_glob < m_rt && n_glob < p.n) {
            float sum = 0.0f;
            for (int64_t cb = c_first; cb <= c_last; ++cb) {
              const int which = (cb * sk.work / grid >= t_begin) ? 0 : 1;
              sum += __ldcg(sk.partial + (cb * 2 + which) * kTileElems + idx);
            }
            out[static_cast<int64_t>(m_glob) * p.n + n_glob] =
                Ptq1FinalizeScalar<CudaT, OutT>(sum, p.global_scale, p.activation_type, p.softcap);
          }
        }
      }
    }
    first = false;
    kbc = (t + 1) * nblk;
  }
}
// ============================================================================
// Part 3: FP16 / BF16 Tensor-Core Warp-K-Split Q4_0 Decode (1 <= M <= 8)
// Weights are rounded to the activation dtype (the default MatMulPacked contract); accumulation is FP32.
// ============================================================================

__device__ __forceinline__ void MmaFp16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  ORT_PTQ1_SM80_ONLY(asm(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n" : "+f"(d[0]),
      "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)));
}

__device__ __forceinline__ uint4 PackFloat8ToFp16x2(const float (&v)[8]) {
  uint4 res;
  *reinterpret_cast<__half2*>(&res.x) = __floats2half2_rn(v[0], v[1]);
  *reinterpret_cast<__half2*>(&res.y) = __floats2half2_rn(v[2], v[3]);
  *reinterpret_cast<__half2*>(&res.z) = __floats2half2_rn(v[4], v[5]);
  *reinterpret_cast<__half2*>(&res.w) = __floats2half2_rn(v[6], v[7]);
  return res;
}

template <typename CudaT>
__device__ __forceinline__ void Q4_0TcMma(float (&acc)[4], const float (&w_lo)[8], const float (&w_hi)[8],
                                          const uint4& b_vec) {
  if constexpr (std::is_same_v<CudaT, __half>) {
    const uint4 e_vec = PackFloat8ToFp16x2(w_lo);
    const uint4 o_vec = PackFloat8ToFp16x2(w_hi);
    MmaFp16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
    MmaFp16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
  } else {
    const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
    const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
    gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
    gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
  }
}

// Q4_0 sub-block l (8 values) of the 18-byte block at blk in shared memory, with DecodeGgufSubBlock8Impl's arithmetic.
__device__ __forceinline__ void Q4_0DecodeSharedSubBlock8(const uint8_t* blk, int l, float (&out)[8]) {
  const auto* h = reinterpret_cast<const uint16_t*>(blk);
  const float d = __half2float(__ushort_as_half(h[0]));
  const int shift = (l >> 1) * 4;
  const int w0 = 1 + (l & 1) * 4;  // u16 index of qs[(l & 1) * 8]
  const uint32_t q0 = static_cast<uint32_t>(h[w0]) | (static_cast<uint32_t>(h[w0 + 1]) << 16);
  const uint32_t q1 = static_cast<uint32_t>(h[w0 + 2]) | (static_cast<uint32_t>(h[w0 + 3]) << 16);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = static_cast<float>(static_cast<int>((q0 >> (8 * j + shift)) & 0xFu) - 8) * d;
    out[j + 4] = static_cast<float>(static_cast<int>((q1 >> (8 * j + shift)) & 0xFu) - 8) * d;
  }
}

inline constexpr int kQ4StageBlocks = 32;                     // 1024 K values per stage
inline constexpr int kQ4StageRowBytes = kQ4StageBlocks * 18;  // 576 = 36 x 16 bytes

// kStaged: the CTA's 16 weight rows are copied 1024 K values at a time into double-buffered shared memory with
// coalesced 16-byte cp.async (requires 16-byte aligned rows and K % 1024 == 0) instead of each lane reading its
// 18-byte blocks from global memory. Every warp still visits its blocks in the same order, so results are identical.
template <typename CudaT, typename OutT, int KW, bool kStaged>
__global__ __launch_bounds__(KW * 32) void MatMulPackedQ4_0TcWarpKSplitKernel(
    const CudaT* __restrict__ a,
    MatMulPackedParams p,
    OutT* __restrict__ y,
    int m_rt) {
  constexpr int kThreads = KW * 32;
  __shared__ float s_red[KW][16][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int n_out_base = static_cast<int>(blockIdx.x) * 16;
  const int r_lo = n_out_base + g;
  const int r_hi = r_lo + 8;
  const bool valid_lo = (r_lo < p.n);
  const bool valid_hi = (r_hi < p.n);
  const uint8_t* row_ptr_lo = p.b_data + static_cast<int64_t>(valid_lo ? r_lo : 0) * p.row_bytes;
  const uint8_t* row_ptr_hi = p.b_data + static_cast<int64_t>(valid_hi ? r_hi : 0) * p.row_bytes;

  const bool a_valid = (g < m_rt);
  const bool a_aligned = ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u);
  const CudaT* a_row = a + static_cast<int64_t>(a_valid ? g : 0) * p.k;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int num_sb32 = p.k >> 5;
  auto load_act = [&](int sb32_idx) {
    const CudaT* a_ptr = a_row + sb32_idx * 32 + t * 8;
    return a_valid ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr)) : gguf_cuda::LoadU4Dev(a_ptr))
                   : make_uint4(0u, 0u, 0u, 0u);
  };
  if constexpr (kStaged) {
    __shared__ alignas(16) uint8_t s_w[2][16][kQ4StageRowBytes];
    const int num_stages = num_sb32 / kQ4StageBlocks;
    auto load_stage = [&](int stage, int buf) {
      for (int i = tid; i < 16 * (kQ4StageRowBytes / 16); i += kThreads) {
        const int r = i / (kQ4StageRowBytes / 16);
        const int v = i - r * (kQ4StageRowBytes / 16);
        const int row = min(n_out_base + r, p.n - 1);
        const uint8_t* src = p.b_data + static_cast<int64_t>(row) * p.row_bytes +
                             static_cast<int64_t>(stage) * kQ4StageRowBytes + v * 16;
        Ptq1Cp16Async(static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[buf][r][v * 16])), src);
      }
      Ptq1CpCommit();
    };
    load_stage(0, 0);
    for (int stage = 0; stage < num_stages; ++stage) {
      const int buf = stage & 1;
      if (stage + 1 < num_stages) {
        load_stage(stage + 1, buf ^ 1);
        Ptq1CpWait<1>();
      } else {
        Ptq1CpWait<0>();
      }
      __syncthreads();
      for (int sb_local = warp; sb_local < kQ4StageBlocks; sb_local += KW) {
        const uint4 b_vec = load_act(stage * kQ4StageBlocks + sb_local);
        float w_lo[8];
        float w_hi[8];
        Q4_0DecodeSharedSubBlock8(&s_w[buf][g][sb_local * 18], t, w_lo);
        Q4_0DecodeSharedSubBlock8(&s_w[buf][g + 8][sb_local * 18], t, w_hi);
        Q4_0TcMma<CudaT>(acc, w_lo, w_hi, b_vec);
      }
      __syncthreads();
    }
  } else {
    for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
      const uint4 b_vec = load_act(sb32_idx);
      float w_lo[8] = {};
      float w_hi[8] = {};
      if (valid_lo) gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ4_0>(row_ptr_lo, sb32_idx, t, w_lo);
      if (valid_hi) gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ4_0>(row_ptr_hi, sb32_idx, t, w_hi);
      Q4_0TcMma<CudaT>(acc, w_lo, w_hi, b_vec);
    }
  }
  s_red[warp][g][2 * t + 0] = acc[0];
  s_red[warp][g][2 * t + 1] = acc[1];
  s_red[warp][g + 8][2 * t + 0] = acc[2];
  s_red[warp][g + 8][2 * t + 1] = acc[3];
  __syncthreads();

  for (int idx = tid; idx < 16 * 8; idx += kThreads) {
    const int row_m = idx >> 4;
    const int rl = idx & 15;
    const int col = n_out_base + rl;
    if (row_m < m_rt && col < p.n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < KW; ++w) {
        sum += s_red[w][rl][row_m];
      }
      y[static_cast<int64_t>(row_m) * p.n + col] =
          Ptq1FinalizeScalar<CudaT, OutT>(sum, p.global_scale, p.activation_type, p.softcap);
    }
  }
}

struct Ptq1MmqPlan {
  int bm{128};
  int m_pad{0};
  int m_tiles{0};
  int n_tiles{0};
  bool stream_k{false};
  int grid{0};  // stream-K CTAs
  size_t counters_offset{0};
  size_t partial_offset{0};
  size_t total_bytes{0};  // relative to the 256-byte aligned workspace base
};

inline size_t Ptq1AlignUp256(size_t v) { return (v + 255u) & ~size_t{255u}; }

// Concurrent MMQ CTAs on the current device (SMs x occupancy) and its SM count, or 0 to disable stream-K. Failures are
// cached as disabled so that workspace sizing and launch always agree on the plan.
int QueryPtq1MmqSlots(int bm, int& sm_count) {
  static std::array<std::atomic<int>, 64> cache64{};
  static std::array<std::atomic<int>, 64> cache128{};
  static std::array<std::atomic<int>, 64> sms_cache{};
  sm_count = 0;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    static_cast<void>(cudaGetLastError());
    return 0;
  }
  auto& slot = (bm == 64 ? cache64 : cache128)[static_cast<size_t>(dev)];
  int cached = slot.load(std::memory_order_relaxed);
  if (cached == 0) {
    int sms = 0;
    int per_sm = 0;
    cudaError_t err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (err == cudaSuccess) {
      err = (bm == 64)
                ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                      &per_sm, MatMulPackedPtq1MmqKernel<__half, __half, 64, true, true>, 256, 0)
                : cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                      &per_sm, MatMulPackedPtq1MmqKernel<__half, __half, 128, true, true>, 256, 0);
    }
    if (err != cudaSuccess || sms <= 0 || per_sm <= 0) {
      static_cast<void>(cudaGetLastError());
      cached = -1;
    } else {
      cached = sms * per_sm;
      sms_cache[static_cast<size_t>(dev)].store(sms, std::memory_order_relaxed);
    }
    slot.store(cached, std::memory_order_relaxed);
  }
  if (cached <= 0) return 0;
  sm_count = sms_cache[static_cast<size_t>(dev)].load(std::memory_order_relaxed);
  return sm_count > 0 ? cached : 0;
}

// Stream-K pays off only when pure tiling leaves its last wave mostly empty (< 60% slot efficiency) on a grid of at
// least one CTA per SM; a lone CTA per SM already runs much faster than one of two, so milder tails stay pure.
// ORT_MATMUL_PACKED_PTQ1_STREAMK: 0 = pure tiling only, unset/1 = automatic, 2 = stream-K whenever possible.
Ptq1MmqPlan MakePtq1MmqPlan(const MatMulPackedParams& params, int m) {
  static const int streamk_mode = []() {
    const char* v = std::getenv("ORT_MATMUL_PACKED_PTQ1_STREAMK");
    return v == nullptr ? 1 : std::max(0, std::atoi(v));
  }();
  Ptq1MmqPlan plan{};
  const int nblk = params.k >> 7;
  plan.bm = ChoosePtq1MmqTileM(m, params.n);
  plan.m_tiles = (m + plan.bm - 1) / plan.bm;
  plan.m_pad = plan.m_tiles * plan.bm;
  plan.n_tiles = (params.n + 63) / 64;

  int sm_count = 0;
  const int slots = streamk_mode != 0 ? QueryPtq1MmqSlots(plan.bm, sm_count) : 0;
  const int64_t tiles = static_cast<int64_t>(plan.m_tiles) * plan.n_tiles;
  if (slots > 0 && tiles * nblk >= slots) {
    const int64_t waves = (tiles + slots - 1) / slots;
    const bool sparse_tail = 100 * tiles < 60 * waves * slots && tiles >= sm_count;
    plan.stream_k = streamk_mode >= 2 || sparse_tail;
    plan.grid = slots;
  }

  const size_t y_bytes = static_cast<size_t>(nblk) * static_cast<size_t>(plan.m_pad) * 144u;
  if (plan.stream_k) {
    plan.counters_offset = Ptq1AlignUp256(y_bytes);
    plan.partial_offset = Ptq1AlignUp256(plan.counters_offset + static_cast<size_t>(tiles) * sizeof(unsigned int));
    plan.total_bytes = plan.partial_offset +
                       static_cast<size_t>(plan.grid) * 2u * static_cast<size_t>(plan.bm) * 64u * sizeof(float);
  } else {
    plan.total_bytes = y_bytes;
  }
  return plan;
}
template <typename CudaT, typename OutT>
Status LaunchMatMulPackedPtq1OrQ4Typed(
    cudaStream_t stream,
    const CudaT* a,
    const MatMulPackedParams& params,
    void* scratch_w,
    OutT* y,
    int m) {
  if (params.ggml_type == gguf_quant::kGgmlTypeQ4_0) {
    ORT_RETURN_IF_NOT(params.input_hadamard_block == 0, "MatMulPacked Q4_0 fast path does not fuse an input Hadamard");
    const dim3 grid(static_cast<unsigned int>((params.n + 15) / 16));
    static const bool staged_env = []() {
      const char* v = std::getenv("ORT_MATMUL_PACKED_Q4_STAGED");
      return v == nullptr || std::atoi(v) != 0;
    }();
    const bool staged = staged_env && (params.k % 1024) == 0 && (params.row_bytes % 16) == 0 &&
                        (reinterpret_cast<uintptr_t>(params.b_data) & 15u) == 0;
    const bool kw16 = params.n < 8192 && (params.k >> 5) >= 16;
    if (staged) {
      if (kw16) {
        MatMulPackedQ4_0TcWarpKSplitKernel<CudaT, OutT, 16, true><<<grid, 16 * 32, 0, stream>>>(a, params, y, m);
      } else {
        MatMulPackedQ4_0TcWarpKSplitKernel<CudaT, OutT, 8, true><<<grid, 8 * 32, 0, stream>>>(a, params, y, m);
      }
    } else if (kw16) {
      MatMulPackedQ4_0TcWarpKSplitKernel<CudaT, OutT, 16, false><<<grid, 16 * 32, 0, stream>>>(a, params, y, m);
    } else {
      MatMulPackedQ4_0TcWarpKSplitKernel<CudaT, OutT, 8, false><<<grid, 8 * 32, 0, stream>>>(a, params, y, m);
    }
    return CUDA_CALL(cudaGetLastError());
  }

  ORT_RETURN_IF_NOT(scratch_w != nullptr, "MatMulPacked PTQ1_0 fast path requires non-null workspace");
  const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(scratch_w);
  uint8_t* ws_aligned = reinterpret_cast<uint8_t*>((raw_addr + 255u) & ~uintptr_t{255u});
  const int nblk = params.k >> 7;

  static const bool pdl_env = []() {
    const char* v = std::getenv("ORT_MATMUL_PACKED_PTQ1_PDL");
    return v == nullptr || std::atoi(v) != 0;
  }();
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_pdl_flag;
  const bool use_pdl = pdl_env && sm90_pdl_flag.Get([](int dev) {
    return onnxruntime::cuda::DeviceRunsSm90Kernels(
        dev,
        QuantizePtq1PlanarKernel<__half, true>,
        MatMulPackedPtq1GemvKernel<__half, __half, 1, 4, true, true>,
        QuantizePtq1MmqKernel<__half, true>,
        MatMulPackedPtq1MmqKernel<__half, __half, 128, true, true>);
  });

  const bool fused_hadamard = params.input_hadamard_block == 1024;
  ORT_RETURN_IF_NOT(params.input_hadamard_block == 0 || (fused_hadamard && (params.k % 1024) == 0),
                    "MatMulPacked PTQ1_0 fast path fuses only a 1024-element input Hadamard dividing K");
  constexpr float kInvSqrt1024 = 0.03125f;

  if (m <= 8) {
    if (fused_hadamard) {
      const dim3 q_grid(static_cast<unsigned int>(params.k / 1024), static_cast<unsigned int>(m));
      ORT_PTQ1_LAUNCH_OPT_PDL(
          use_pdl, q_grid, dim3(128), 0, stream,
          (QuantizePtq1PlanarFwhtKernel<CudaT, true>),
          (QuantizePtq1PlanarFwhtKernel<CudaT, false>),
          a, params.input_hadamard_signs, kInvSqrt1024, ws_aligned, params.k, nblk);
    } else {
      const dim3 q_grid(static_cast<unsigned int>((params.k + 255) / 256), static_cast<unsigned int>(m));
      ORT_PTQ1_LAUNCH_OPT_PDL(
          use_pdl, q_grid, dim3(256), 0, stream,
          (QuantizePtq1PlanarKernel<CudaT, true>),
          (QuantizePtq1PlanarKernel<CudaT, false>),
          a, ws_aligned, params.k, nblk);
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    switch (m) {
      case 1:
        LaunchMatMulPackedPtq1GemvCols<CudaT, OutT, 1>(stream, use_pdl, ws_aligned, params, y);
        break;
      case 2:
        LaunchMatMulPackedPtq1GemvCols<CudaT, OutT, 2>(stream, use_pdl, ws_aligned, params, y);
        break;
      case 3:
        LaunchMatMulPackedPtq1GemvCols<CudaT, OutT, 3>(stream, use_pdl, ws_aligned, params, y);
        break;
      case 4:
        LaunchMatMulPackedPtq1GemvCols<CudaT, OutT, 4>(stream, use_pdl, ws_aligned, params, y);
        break;
      case 5:
        LaunchMatMulPackedPtq1GemvCols<CudaT, OutT, 5>(stream, use_pdl, ws_aligned, params, y);
        break;
      case 6:
        LaunchMatMulPackedPtq1GemvCols<CudaT, OutT, 6>(stream, use_pdl, ws_aligned, params, y);
        break;
      case 7:
        LaunchMatMulPackedPtq1GemvCols<CudaT, OutT, 7>(stream, use_pdl, ws_aligned, params, y);
        break;
      default:
        LaunchMatMulPackedPtq1GemvCols<CudaT, OutT, 8>(stream, use_pdl, ws_aligned, params, y);
        break;
    }
    return CUDA_CALL(cudaGetLastError());
  }

  const Ptq1MmqPlan plan = MakePtq1MmqPlan(params, m);
  const int bm = plan.bm;
  const int m_pad = plan.m_pad;
  int32_t* y_mmq = reinterpret_cast<int32_t*>(ws_aligned);
  Ptq1MmqStreamK split{};
  int num_counters = 0;
  if (plan.stream_k) {
    split.enabled = 1;
    split.m_tiles = plan.m_tiles;
    split.work = static_cast<int64_t>(plan.m_tiles) * plan.n_tiles * nblk;
    split.counters = reinterpret_cast<unsigned int*>(ws_aligned + plan.counters_offset);
    split.partial = reinterpret_cast<float*>(ws_aligned + plan.partial_offset);
    num_counters = plan.n_tiles * plan.m_tiles;
  }

  if (fused_hadamard) {
    const dim3 q_grid(static_cast<unsigned int>(params.k / 1024), static_cast<unsigned int>(m_pad));
    ORT_PTQ1_LAUNCH_OPT_PDL(
        use_pdl, q_grid, dim3(128), 0, stream,
        (QuantizePtq1MmqFwhtKernel<CudaT, true>),
        (QuantizePtq1MmqFwhtKernel<CudaT, false>),
        a, params.input_hadamard_signs, kInvSqrt1024, y_mmq, m, m_pad, params.k, split.counters, num_counters);
  } else {
    const dim3 q_grid(static_cast<unsigned int>(nblk), static_cast<unsigned int>((m_pad + 7) / 8));
    ORT_PTQ1_LAUNCH_OPT_PDL(
        use_pdl, q_grid, dim3(256), 0, stream,
        (QuantizePtq1MmqKernel<CudaT, true>),
        (QuantizePtq1MmqKernel<CudaT, false>),
        a, y_mmq, m, m_pad, params.k, split.counters, num_counters);
  }
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  static const bool log_dispatch = []() {
    const char* v = std::getenv("ORT_MATMUL_PACKED_PTQ1_STREAMK_LOG");
    return v != nullptr && std::atoi(v) != 0;
  }();
  if (log_dispatch) {
    std::fprintf(stderr, "PTQ1_MMQ_DISPATCH stream_k=%d m=%d n=%d k=%d\n",
                 plan.stream_k ? 1 : 0, m, static_cast<int>(params.n), static_cast<int>(params.k));
    std::fflush(stderr);
  }
  const dim3 mmq_grid = plan.stream_k ? dim3(static_cast<unsigned int>(plan.grid))
                                      : dim3(static_cast<unsigned int>(plan.n_tiles),
                                             static_cast<unsigned int>(plan.m_tiles));
  const dim3 mmq_block(32, 8);
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(params.b_data) & 3u) == 0u) &&
                        ((params.row_bytes & 3) == 0);
  const bool mmq_pdl = use_pdl && params.b_is_constant;
  if (bm == 64) {
    if (aligned4) {
      ORT_PTQ1_LAUNCH_OPT_PDL(
          mmq_pdl, mmq_grid, mmq_block, 0, stream,
          (MatMulPackedPtq1MmqKernel<CudaT, OutT, 64, true, true>),
          (MatMulPackedPtq1MmqKernel<CudaT, OutT, 64, true, false>),
          y_mmq, params, y, m, m_pad, split);
    } else {
      ORT_PTQ1_LAUNCH_OPT_PDL(
          mmq_pdl, mmq_grid, mmq_block, 0, stream,
          (MatMulPackedPtq1MmqKernel<CudaT, OutT, 64, false, true>),
          (MatMulPackedPtq1MmqKernel<CudaT, OutT, 64, false, false>),
          y_mmq, params, y, m, m_pad, split);
    }
  } else {
    if (aligned4) {
      ORT_PTQ1_LAUNCH_OPT_PDL(
          mmq_pdl, mmq_grid, mmq_block, 0, stream,
          (MatMulPackedPtq1MmqKernel<CudaT, OutT, 128, true, true>),
          (MatMulPackedPtq1MmqKernel<CudaT, OutT, 128, true, false>),
          y_mmq, params, y, m, m_pad, split);
    } else {
      ORT_PTQ1_LAUNCH_OPT_PDL(
          mmq_pdl, mmq_grid, mmq_block, 0, stream,
          (MatMulPackedPtq1MmqKernel<CudaT, OutT, 128, false, true>),
          (MatMulPackedPtq1MmqKernel<CudaT, OutT, 128, false, false>),
          y_mmq, params, y, m, m_pad, split);
    }
  }
  return CUDA_CALL(cudaGetLastError());
}

#undef ORT_PTQ1_LAUNCH_OPT_PDL
#undef ORT_PTQ1_SM80_ONLY

}  // namespace

bool GetPtq1FastWorkspaceBytes(const MatMulPackedParams& params, int64_t m, size_t& workspace_bytes) {
  if (!CanUseMatMulPackedPtq1Fast(params)) {
    return false;
  }
  if (m <= 0) {
    workspace_bytes = 0;
    return true;
  }
  const int nblk = params.k / 128;
  if (m <= 8) {
    const int m_int = static_cast<int>(m);
    if (Ptq1PlanarSmemBytes(nblk, m_int, params.n) > kPtq1MaxStaticSmemBytes) {
      return false;
    }
    workspace_bytes = static_cast<size_t>(m_int) * static_cast<size_t>(nblk) * 144u + 256u;
    return true;
  }
  if (m > std::numeric_limits<int>::max() - 128) {
    return false;
  }
  const Ptq1MmqPlan plan = MakePtq1MmqPlan(params, static_cast<int>(m));
  // Guard CUDA grid.y <= 65535 for QuantizePtq1MmqKernel ((m_pad + 7) / 8), QuantizePtq1MmqFwhtKernel (m_pad),
  // and non-stream-K MatMulPackedPtq1MmqKernel (m_tiles).
  const int q_grid_y = (params.input_hadamard_block == 1024) ? plan.m_pad : ((plan.m_pad + 7) / 8);
  if (q_grid_y <= 0 || q_grid_y > 65535 || (!plan.stream_k && plan.m_tiles > 65535)) {
    return false;
  }
  workspace_bytes = plan.total_bytes + 256u;
  return true;
}

bool CanFuseInputHadamard(const MatMulPackedParams& params, int64_t block_size, int64_t m) {
  size_t unused = 0;
  if (block_size != 1024 || (params.k % 1024) != 0 || m <= 0 || m > std::numeric_limits<int>::max() ||
      !GetPtq1FastWorkspaceBytes(params, m, unused)) {
    return false;
  }
  if (m <= 8) return true;
  const Ptq1MmqPlan plan = MakePtq1MmqPlan(params, static_cast<int>(m));
  return plan.m_pad <= 65535;
}

bool CanUseQ4_0TcGemv(const MatMulPackedParams& params, int64_t m) {
  static const bool enabled = []() {
    const char* v = std::getenv("ORT_MATMUL_PACKED_Q4_TC");
    return v == nullptr || std::atoi(v) != 0;
  }();
  return enabled &&
         params.ggml_type == gguf_quant::kGgmlTypeQ4_0 &&
         !params.allow_unrounded_gemv &&
         params.bf16_tc_supported &&
         params.global_scale == nullptr &&
         m >= 1 && m <= 8 &&
         params.n >= 256 &&
         (params.k % 32) == 0 &&
         (params.k >> 5) >= 8;
}

Status LaunchMatMulPackedPtq1OrQ4Fast(
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedParams& params,
    void* scratch_w,
    void* y,
    int m) {
  if (is_bf16) {
    if (params.output_float) {
      return LaunchMatMulPackedPtq1OrQ4Typed<__nv_bfloat16, float>(
          stream, static_cast<const __nv_bfloat16*>(a), params, scratch_w, static_cast<float*>(y), m);
    }
    return LaunchMatMulPackedPtq1OrQ4Typed<__nv_bfloat16, __nv_bfloat16>(
        stream, static_cast<const __nv_bfloat16*>(a), params, scratch_w, static_cast<__nv_bfloat16*>(y), m);
  }
  if (params.output_float) {
    return LaunchMatMulPackedPtq1OrQ4Typed<__half, float>(
        stream, static_cast<const __half*>(a), params, scratch_w, static_cast<float*>(y), m);
  }
  return LaunchMatMulPackedPtq1OrQ4Typed<__half, __half>(
      stream, static_cast<const __half*>(a), params, scratch_w, static_cast<__half*>(y), m);
}

}  // namespace matmul_packed_ptq1
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
