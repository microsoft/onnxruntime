// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/moe/qmoe_shared_expert.h"

#include <cuda_bf16.h>

#include "contrib_ops/cuda/llm/fpA_intB_gemv/dispatcher.h"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

namespace tc = onnxruntime::llm::kernels::fpA_intB_gemv::dense_tc;

constexpr int kMaxRows = 8;
constexpr int kMaxK = 8;
constexpr int kWarps = 4;
constexpr int kColTiles = 2;
constexpr int kColumns = kColTiles * tc::kMmaColumns;  // columns a block computes
constexpr int kMaxTiles = 8;                           // 64-wide K tiles of the shared product: inter <= 512
constexpr int kTilesPerWarp = kMaxTiles / kWarps;

__device__ __forceinline__ float RoundBf16(float value) { return __bfloat162float(__float2bfloat16_rn(value)); }

__device__ __forceinline__ float WarpSum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset);
  return value;
}

__global__ void __launch_bounds__(kWarps * 32) SharedExpertTailKernel(const SharedExpertTailParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  onnxruntime::cuda::GridLaunchDependents();
  __shared__ float s_gate[kMaxRows];
  __shared__ int s_row[kMaxRows][kMaxK];
  __shared__ float s_scale[kMaxRows][kMaxK];
  __shared__ float4 s_partial[kWarps][kColTiles][32];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int first_column = blockIdx.x * kColumns;

  // The shared product, with the arithmetic and the K partition of Int8TcGemvKernel.
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k = p.inter;
  const int tiles = k / tc::kTileK;
  const int64_t row_bytes = 2 * static_cast<int64_t>(k);
  const auto* scales = reinterpret_cast<const __nv_bfloat16*>(p.scales);
  const uint8_t* w_base = p.weight + ((first_column >> 1) + (g >> 1)) * row_bytes + (g & 1) * 64 + t * 16;
  const auto* a_base = reinterpret_cast<const __nv_bfloat16*>(p.activation) + static_cast<int64_t>(g) * k + t * 16;
  uint4 w[kTilesPerWarp][kColTiles][2], a[kTilesPerWarp][2];
  uint32_t scale[kTilesPerWarp][kColTiles][2];
#pragma unroll
  for (int i = 0; i < kTilesPerWarp; ++i) {
    const int tile = warp + i * kWarps;
    if (tile < tiles) {
#pragma unroll
      for (int ct = 0; ct < kColTiles; ++ct) {
        const uint8_t* w_tile = w_base + tile * 128 + static_cast<int64_t>(ct * 8) * row_bytes;
        w[i][ct][0] = tc::LoadWeights(w_tile);
        w[i][ct][1] = tc::LoadWeights(w_tile + 4 * row_bytes);
        const __nv_bfloat16* s = scales + static_cast<int64_t>((tile * tc::kTileK + t * 16) / 32) * p.hidden +
                                 first_column + ct * tc::kMmaColumns + g;
        scale[i][ct][0] = tc::LoadScale(s);
        scale[i][ct][1] = tc::LoadScale(s + 8);
      }
      if (g < p.rows) {
        a[i][0] = tc::LoadActivations(a_base + tile * tc::kTileK);
        a[i][1] = tc::LoadActivations(a_base + tile * tc::kTileK + 8);
      } else {
        a[i][0] = a[i][1] = make_uint4(0, 0, 0, 0);
      }
    }
  }

  // The gates: a warp projects two rows of the input.
  float dot[2] = {0.0f, 0.0f};
  {
    const auto* gate_weight = reinterpret_cast<const uint4*>(p.gate_weight);
    const auto* input = reinterpret_cast<const uint4*>(p.input);
    const int vectors = p.hidden / 8;
    for (int v = lane; v < vectors; v += 32) {
      const uint4 wv = gate_weight[v];
      const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = warp * 2 + r;
        if (row < p.rows) {
          const uint4 xv = input[static_cast<int64_t>(row) * vectors + v];
          const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
          for (int i = 0; i < 8; ++i) dot[r] = fmaf(__bfloat162float(xb[i]), __bfloat162float(wb[i]), dot[r]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float projected = RoundBf16(WarpSum(dot[r]));
    if (lane == 0) {
      const float e = expf(-fabsf(projected));
      s_gate[warp * 2 + r] = RoundBf16(projected >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e));
    }
  }

  // The routing: -1 marks a route that finalizeMoeRoutingKernel skips.
  if (tid < p.rows * p.k) {
    const int row = tid / p.k;
    const int i = tid - row * p.k;
    const int expert = p.expert_indices[tid];
    const float expert_scale = p.expert_scales[tid];
    s_scale[row][i] = expert_scale;
    s_row[row][i] = expert >= 0 && expert < p.num_experts && expert_scale != 0.0f
                        ? p.unpermuted_row_to_permuted_row[row + i * p.rows]
                        : -1;
  }

  float acc[2][kColTiles][4] = {};
#pragma unroll
  for (int i = 0; i < kTilesPerWarp; ++i) {
    if (warp + i * kWarps < tiles) {
      const uint32_t b0[4] = {a[i][0].x, a[i][0].y, a[i][0].z, a[i][0].w};
      const uint32_t b1[4] = {a[i][1].x, a[i][1].y, a[i][1].z, a[i][1].w};
#pragma unroll
      for (int ct = 0; ct < kColTiles; ++ct) {
        const tc::DequantScale sc[2] = {tc::PrepareDequantScale(scale[i][ct][0]),
                                        tc::PrepareDequantScale(scale[i][ct][1])};
        const uint32_t wl[4] = {w[i][ct][0].x, w[i][ct][0].y, w[i][ct][0].z, w[i][ct][0].w};
        const uint32_t wh[4] = {w[i][ct][1].x, w[i][ct][1].y, w[i][ct][1].z, w[i][ct][1].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          tc::MmaBf16(acc[j & 1][ct], tc::Dequant(__byte_perm(wl[j], 0u, 0x4240), sc[0]),
                      tc::Dequant(__byte_perm(wh[j], 0u, 0x4240), sc[1]),
                      tc::Dequant(__byte_perm(wl[j], 0u, 0x4341), sc[0]),
                      tc::Dequant(__byte_perm(wh[j], 0u, 0x4341), sc[1]), b0[j], b1[j]);
        }
      }
    }
  }
#pragma unroll
  for (int ct = 0; ct < kColTiles; ++ct) {
    s_partial[warp][ct][lane] = make_float4(acc[0][ct][0] + acc[1][ct][0], acc[0][ct][1] + acc[1][ct][1],
                                            acc[0][ct][2] + acc[1][ct][2], acc[0][ct][3] + acc[1][ct][3]);
  }
  __syncthreads();
  __shared__ float s_shared[kMaxRows][kColumns];
  if (tid < kColTiles * 32) {
    const int ct = tid >> 5;
    float4 sum = s_partial[0][ct][lane];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) {
      const float4 v = s_partial[i][ct][lane];
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    // D[column][row]: x, y are column g, rows 2t and 2t + 1; z, w are column g + 8.
    const int column = ct * tc::kMmaColumns + g;
    s_shared[2 * t][column] = RoundBf16(RoundBf16(sum.x) * s_gate[2 * t]);
    s_shared[2 * t + 1][column] = RoundBf16(RoundBf16(sum.y) * s_gate[2 * t + 1]);
    s_shared[2 * t][column + 8] = RoundBf16(RoundBf16(sum.z) * s_gate[2 * t]);
    s_shared[2 * t + 1][column + 8] = RoundBf16(RoundBf16(sum.w) * s_gate[2 * t + 1]);
  }
  __syncthreads();

  // Everything above is independent of the routed experts.
  onnxruntime::cuda::GridWait();
  constexpr int kVectors = kColumns / 8;
  if (tid < p.rows * kVectors) {
    const int row = tid / kVectors;
    const int v = tid - row * kVectors;
    const auto* experts = reinterpret_cast<const uint4*>(p.expert_output) + first_column / 8 + v;
    uint4 routed[kMaxK];
#pragma unroll
    for (int i = 0; i < kMaxK; ++i) {
      routed[i] = i < p.k && s_row[row][i] >= 0 ? experts[static_cast<int64_t>(s_row[row][i]) * (p.hidden / 8)]
                                                : make_uint4(0, 0, 0, 0);
    }
    uint4 result;
    auto* out = reinterpret_cast<__nv_bfloat16*>(&result);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < kMaxK; ++i) {
        if (i < p.k && s_row[row][i] >= 0) {
          sum = sum + s_scale[row][i] * __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&routed[i])[c]);
        }
      }
      out[c] = __float2bfloat16_rn(s_shared[row][v * 8 + c] + RoundBf16(sum));
    }
    reinterpret_cast<uint4*>(p.output)[static_cast<int64_t>(row) * (p.hidden / 8) + first_column / 8 + v] = result;
  }
#endif
}

}  // namespace

bool SupportsSharedExpertTail(int rows, int k, int hidden, int inter) {
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_image;
  return rows >= 1 && rows <= kMaxRows && k >= 1 && k <= kMaxK && hidden > 0 && hidden % kColumns == 0 && inter > 0 &&
         inter % tc::kTileK == 0 && inter <= kMaxTiles * tc::kTileK && sm90_image.Get([](int device) {
           return onnxruntime::cuda::DeviceRunsSm90Kernels(device, SharedExpertTailKernel);
         });
}

Status LaunchSharedExpertTail(const SharedExpertTailParams& params, cudaStream_t stream) {
  const uintptr_t addresses =
      reinterpret_cast<uintptr_t>(params.activation) | reinterpret_cast<uintptr_t>(params.weight) |
      reinterpret_cast<uintptr_t>(params.input) | reinterpret_cast<uintptr_t>(params.gate_weight) |
      reinterpret_cast<uintptr_t>(params.expert_output) | reinterpret_cast<uintptr_t>(params.output);
  ORT_RETURN_IF_NOT(addresses % 16 == 0, "The shared expert kernel needs 16-byte aligned tensors");
  CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernel(SharedExpertTailKernel, dim3(params.hidden / kColumns),
                                                       dim3(kWarps * 32), stream, true, params));
  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
