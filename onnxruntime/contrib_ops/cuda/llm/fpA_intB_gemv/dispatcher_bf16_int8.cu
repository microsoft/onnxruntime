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
#if USE_FPA_INTB_GEMM
#include "contrib_ops/cuda/llm/fpA_intB_gemv/dispatcher.h"

namespace onnxruntime::llm {
namespace kernels {
namespace fpA_intB_gemv {

namespace {

template <int KWarps, int GroupSize, int Depth, int RowTiles>
__global__ void __launch_bounds__(KWarps * 32)
    Bf16Int8ShortGemmKernel(const __nv_bfloat16* __restrict__ act, const uint8_t* __restrict__ weight,
                            const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out,
                            int m, int n, int k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static_assert(GroupSize == 32 || GroupSize == 64 || GroupSize == 128, "unsupported group size");
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col0 = blockIdx.x * dense_tc::kMmaColumns;
  const int num_tiles = k / dense_tc::kTileK;
  const int iters = (num_tiles - warp + KWarps - 1) / KWarps;

  const int64_t row_bytes = 2 * static_cast<int64_t>(k);
  const uint8_t* w_base =
      weight + ((col0 >> 1) + (g >> 1)) * row_bytes + (g & 1) * 64 + t * 16 + warp * 128;
  const __nv_bfloat16* s_base = scales + col0 + g;

  const __nv_bfloat16* ap[RowTiles];
  bool act_valid[RowTiles];
#pragma unroll
  for (int rt = 0; rt < RowTiles; ++rt) {
    const int row = rt * 8 + g;
    act_valid[rt] = row < m;
    ap[rt] = act + static_cast<int64_t>(act_valid[rt] ? row : 0) * k + warp * dense_tc::kTileK + t * 16;
  }

  struct WeightStage {
    uint4 w[2];
    uint32_t s[2];
  };
  WeightStage st[Depth];

  auto load_w = [&](WeightStage& s, int i) {
    const int tile = warp + i * KWarps;
    const uint8_t* w_tile = w_base + static_cast<int64_t>(i) * (KWarps * 128);
    s.w[0] = dense_tc::LoadWeights(w_tile);
    s.w[1] = dense_tc::LoadWeights(w_tile + 4 * row_bytes);
    const int64_t group_row = static_cast<int64_t>((tile * dense_tc::kTileK + t * 16) / GroupSize) * n;
    const __nv_bfloat16* s_row = s_base + group_row;
    s.s[0] = dense_tc::LoadScale(s_row);
    s.s[1] = dense_tc::LoadScale(s_row + 8);
  };

  float acc[RowTiles][4];
#pragma unroll
  for (int rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      acc[rt][c] = 0.f;
    }
  }

  auto consume = [&](const WeightStage& s, int i) {
    const auto sc0 = dense_tc::PrepareDequantScale(s.s[0]);
    const auto sc1 = dense_tc::PrepareDequantScale(s.s[1]);
    const uint32_t wl[4] = {s.w[0].x, s.w[0].y, s.w[0].z, s.w[0].w};
    const uint32_t wh[4] = {s.w[1].x, s.w[1].y, s.w[1].z, s.w[1].w};

    uint4 a_lo[RowTiles], a_hi[RowTiles];
    const int64_t a_off = static_cast<int64_t>(i) * (KWarps * dense_tc::kTileK);
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
      if (act_valid[rt]) {
        a_lo[rt] = dense_tc::LoadActivations(ap[rt] + a_off);
        a_hi[rt] = dense_tc::LoadActivations(ap[rt] + a_off + 8);
      } else {
        a_lo[rt] = make_uint4(0u, 0u, 0u, 0u);
        a_hi[rt] = make_uint4(0u, 0u, 0u, 0u);
      }
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t a0 = dense_tc::Dequant(__byte_perm(wl[w], 0u, 0x4240), sc0);
      const uint32_t a2 = dense_tc::Dequant(__byte_perm(wl[w], 0u, 0x4341), sc0);
      const uint32_t a1 = dense_tc::Dequant(__byte_perm(wh[w], 0u, 0x4240), sc1);
      const uint32_t a3 = dense_tc::Dequant(__byte_perm(wh[w], 0u, 0x4341), sc1);
#pragma unroll
      for (int rt = 0; rt < RowTiles; ++rt) {
        const uint32_t b0 = (w == 0) ? a_lo[rt].x : (w == 1) ? a_lo[rt].y
                                                : (w == 2)   ? a_lo[rt].z
                                                             : a_lo[rt].w;
        const uint32_t b1 = (w == 0) ? a_hi[rt].x : (w == 1) ? a_hi[rt].y
                                                : (w == 2)   ? a_hi[rt].z
                                                             : a_hi[rt].w;
        dense_tc::MmaBf16(acc[rt], a0, a1, a2, a3, b0, b1);
      }
    }
  };

#pragma unroll
  for (int s = 0; s < Depth; ++s) {
    if (s < iters) load_w(st[s], s);
  }
  for (int base = 0; base < iters; base += Depth) {
#pragma unroll
    for (int s = 0; s < Depth; ++s) {
      const int i = base + s;
      if (i < iters) {
        consume(st[s], i);
        if (i + Depth < iters) load_w(st[s], i + Depth);
      }
    }
  }

  __shared__ float4 reduce[KWarps * RowTiles * 32];
#pragma unroll
  for (int rt = 0; rt < RowTiles; ++rt) {
    reduce[(warp * RowTiles + rt) * 32 + lane] =
        make_float4(acc[rt][0], acc[rt][1], acc[rt][2], acc[rt][3]);
  }
  __syncthreads();
  for (int idx = static_cast<int>(threadIdx.x); idx < RowTiles * 32; idx += KWarps * 32) {
    const int rt = idx >> 5;
    const int ln = idx & 31;
    float4 sum = reduce[rt * 32 + ln];
#pragma unroll
    for (int w = 1; w < KWarps; ++w) {
      const float4 v = reduce[(w * RowTiles + rt) * 32 + ln];
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    const int col_lo = col0 + (ln >> 2);
    const int tok = rt * 8 + 2 * (ln & 3);
    if (tok < m) {
      out[static_cast<int64_t>(tok) * n + col_lo] = __float2bfloat16_rn(sum.x);
      out[static_cast<int64_t>(tok) * n + col_lo + 8] = __float2bfloat16_rn(sum.z);
    }
    if (tok + 1 < m) {
      out[static_cast<int64_t>(tok + 1) * n + col_lo] = __float2bfloat16_rn(sum.y);
      out[static_cast<int64_t>(tok + 1) * n + col_lo + 8] = __float2bfloat16_rn(sum.w);
    }
  }
#else
  (void)act;
  (void)weight;
  (void)scales;
  (void)out;
  (void)m;
  (void)n;
  (void)k;
#endif
}

template <int KWarps, int GroupSize, int RowTiles>
bool LaunchInt8ShortGemmTpl(const Params& p, cudaStream_t stream) {
  cudaFuncAttributes attributes{};
  if (cudaFuncGetAttributes(&attributes, Bf16Int8ShortGemmKernel<KWarps, GroupSize, 2, RowTiles>) != cudaSuccess ||
      attributes.ptxVersion < 80) {
    (void)cudaGetLastError();
    return false;
  }
  Bf16Int8ShortGemmKernel<KWarps, GroupSize, 2, RowTiles><<<p.n / dense_tc::kMmaColumns, KWarps * 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(p.act), static_cast<const uint8_t*>(p.weight),
      static_cast<const __nv_bfloat16*>(p.scales), static_cast<__nv_bfloat16*>(p.out), p.m, p.n, p.k);
  return true;
}

template <int GroupSize>
bool LaunchInt8ShortGemmGroup(const Params& p, cudaStream_t stream) {
  const int64_t blocks = p.n / dense_tc::kMmaColumns;
  const bool narrow = (p.device_sm_count > 0) && (blocks <= 4 * p.device_sm_count);
  if (p.m <= 16) {
    return narrow ? LaunchInt8ShortGemmTpl<8, GroupSize, 2>(p, stream)
                  : LaunchInt8ShortGemmTpl<4, GroupSize, 2>(p, stream);
  }
  return narrow ? LaunchInt8ShortGemmTpl<8, GroupSize, 4>(p, stream)
                : LaunchInt8ShortGemmTpl<4, GroupSize, 4>(p, stream);
}

}  // namespace

bool LaunchBf16Int8ShortGemm(const Params& p, cudaStream_t stream) {
  if (p.type != KernelType::BF16Int8Groupwise || p.device_sm < 89 || p.m <= dense_tc::kMaxRows || p.m > 32 ||
      p.n < dense_tc::kMmaColumns || (p.n % dense_tc::kMmaColumns) != 0 ||
      p.k < dense_tc::kTileK || (p.k % dense_tc::kTileK) != 0 ||
      (p.groupsize != 32 && p.groupsize != 64 && p.groupsize != 128) || (p.k % p.groupsize) != 0 ||
      p.zeros != nullptr || p.bias != nullptr || p.act_scale != nullptr ||
      p.apply_alpha_in_advance || p.alpha != 1.f ||
      (reinterpret_cast<uintptr_t>(p.act) | reinterpret_cast<uintptr_t>(p.weight)) % 16 != 0) {
    return false;
  }
  if (p.groupsize == 64) return LaunchInt8ShortGemmGroup<64>(p, stream);
  if (p.groupsize == 128) return LaunchInt8ShortGemmGroup<128>(p, stream);
  return LaunchInt8ShortGemmGroup<32>(p, stream);
}

bool LaunchBf16Int8TcGemvOverlapping(Params& p, cudaStream_t stream) {
  if (p.type != KernelType::BF16Int8Groupwise || p.zeros != nullptr || p.bias != nullptr || p.act_scale != nullptr ||
      p.apply_alpha_in_advance || p.swiglu || !p.CanLoadWeightsEarly() ||
      (p.groupsize != 32 && p.groupsize != 64 && p.groupsize != 128) || !CanUseInt8TensorCore(p, p.groupsize)) {
    return false;
  }
  if (p.groupsize == 32) return exec_kernel_tc<32>(p, stream, dense_tc::Overlap::kRequired);
#if !USE_COMPACT_FPA_INTB_GEMM
  if (p.groupsize == 64) return exec_kernel_tc<64>(p, stream, dense_tc::Overlap::kRequired);
  if (p.groupsize == 128) return exec_kernel_tc<128>(p, stream, dense_tc::Overlap::kRequired);
#endif
  return false;
}

INSTANTIATE_WEIGHT_ONLY_CUDA_DISPATCHERS(
    KernelType::BF16Int8Groupwise, BF16DetailsA, Int8DetailsW, ColumnMajorInterleaved, true, 64);

}  // namespace fpA_intB_gemv
}  // namespace kernels
}  // namespace onnxruntime::llm
#endif
