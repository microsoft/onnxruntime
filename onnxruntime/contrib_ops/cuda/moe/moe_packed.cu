// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/moe/moe_packed.h"
#if defined(COMPILE_HOPPER_TMA_GEMMS)
#include "contrib_ops/cuda/moe/moe_packed_sm90.h"
#endif
#include "contrib_ops/cuda/moe/moe_group_router_impl.h"

#include <gsl/util>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <type_traits>

#include "contrib_ops/cuda/moe/moe_packed_handoff.h"
#include "contrib_ops/cuda/moe/moe_packed_trellis.h"
#include "contrib_ops/cuda/moe/qmoe_fused_route.cuh"
#include "contrib_ops/cuda/moe/moe_packed_iq2.cuh"
#include "contrib_ops/cuda/moe/qmoe_kernels.h"
#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"
#include "core/common/safeint.h"
#include "core/framework/allocator.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"
// Include env_var_utils.h after cuda_common.h (see hyper_connection_low_rank_mix_impl.cu).
#include "core/platform/env_var_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

bool MoEPackedCptcPrefillPipeEnabled() {
  static const bool enabled = ParseEnvironmentVariableWithDefault<int>("ORT_MOE_CPTC_PREFILL_PIPE", 1) != 0;
  return enabled;
}

bool MoEPackedExl3PrefillPipeEnabled() {
  static const bool enabled = ParseEnvironmentVariableWithDefault<int>("ORT_MOE_EXL3_PREFILL_PIPE", 1) != 0;
  return enabled;
}

namespace {

__device__ __forceinline__ uint32_t FullScoreRank(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return 1u;
  if (magnitude == 0) return 0x80000000u;
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

template <typename T, int kWarpsPerBlock = 8>
__global__ __launch_bounds__(kWarpsPerBlock * 32) void FullScoreRoutingKernel(
    const T* selection_scores, const T* mixing, int* output_indices, float* output_weights,
    int rows, int experts, int k, bool normalize, float routed_scaling_factor, float routing_epsilon) {
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  uint32_t choices[16];
  for (int slot = 0; slot < 16; ++slot) {
    const int expert = lane + 32 * slot;
    choices[slot] = expert < experts
                        ? FullScoreRank(static_cast<float>(selection_scores[static_cast<int64_t>(row) * experts + expert]))
                        : 0u;
  }
  int selected = 0;
  float selected_weight = 0.0f;
  float sum = 0.0f;
  bool finite = true;
  for (int rank = 0; rank < k; ++rank) {
    uint32_t best = 0u;
    int expert = 512;
    for (int slot = 0; slot < 16; ++slot) {
      if (choices[slot] > best) {
        best = choices[slot];
        expert = lane + 32 * slot;
      }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xffffffffu, best, offset);
      const int other_expert = __shfl_xor_sync(0xffffffffu, expert, offset);
      if (other > best || (other == best && other_expert < expert)) {
        best = other;
        expert = other_expert;
      }
    }
    if ((expert & 31) == lane) choices[expert >> 5] = 0u;
    const float weight = static_cast<float>(mixing[static_cast<int64_t>(row) * experts + expert]);
    finite = finite && isfinite(weight);
    sum += weight;
    if (lane == rank) {
      selected = expert;
      selected_weight = weight;
    }
  }
  if (lane < k) {
    float weight;
    if (routing_epsilon > 0.0f) {
      const float denom = sum + routing_epsilon;
      const float normalized = denom == 0.0f ? 0.0f : selected_weight / denom;
      weight = (normalize ? normalized : selected_weight) * routed_scaling_factor;
    } else {
      const float inverse_sum = sum == 0.0f ? 0.0f : 1.0f / sum;
      weight = (normalize ? (selected_weight * inverse_sum) : selected_weight) * routed_scaling_factor;
    }
    output_indices[static_cast<int64_t>(row) * k + lane] = selected;
    output_weights[static_cast<int64_t>(row) * k + lane] =
        finite && isfinite(weight) ? weight : __int_as_float(0x7fffffff);
  }
}

// Fallback for expert counts or k beyond the warp-cached path's limits.
template <typename T>
__global__ void FullScoreRoutingGenericKernel(
    const T* scores, const T* mixing, int* indices, float* weights,
    int rows, int experts, int k, bool normalize, float routed_scaling_factor, float routing_epsilon) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  uint32_t previous = 0xffffffffu;
  int previous_expert = -1;
  float sum = 0.0f;
  bool finite = true;
  for (int rank = 0; rank < k; ++rank) {
    uint32_t best = 0u;
    int selected = experts;
    for (int expert = 0; expert < experts; ++expert) {
      const uint32_t value = FullScoreRank(static_cast<float>(scores[row * experts + expert]));
      if ((value < previous || (value == previous && expert > previous_expert)) &&
          (value > best || (value == best && expert < selected))) {
        best = value;
        selected = expert;
      }
    }
    previous = best;
    previous_expert = selected;
    const float weight = static_cast<float>(mixing[row * experts + selected]);
    indices[row * k + rank] = selected;
    weights[row * k + rank] = weight;
    finite = finite && isfinite(weight);
    sum += weight;
  }
  const float denom = sum + routing_epsilon;
  const float inverse = denom == 0.0f ? 0.0f : 1.0f / denom;
  for (int rank = 0; rank < k; ++rank) {
    float weight;
    if (routing_epsilon > 0.0f) {
      const float normalized = denom == 0.0f ? 0.0f : weights[row * k + rank] / denom;
      weight = (normalize ? normalized : weights[row * k + rank]) * routed_scaling_factor;
    } else {
      weight = (normalize ? (weights[row * k + rank] * inverse) : weights[row * k + rank]) * routed_scaling_factor;
    }
    weights[row * k + rank] = finite && isfinite(weight) ? weight : __int_as_float(0x7fffffff);
  }
}

template <typename T>
cudaError_t DispatchFullScoreRouting(const T* scores, const T* mixing, int* indices, float* weights,
                                     int rows, int experts, int k, bool normalize,
                                     float routed_scaling_factor, float routing_epsilon, cudaStream_t stream) {
  if (rows < 0 || k <= 0 || k > experts) return cudaErrorInvalidValue;
  if (rows == 0) return cudaSuccess;
  if (experts <= 512 && k <= 32) {
    if (rows <= 64) {
      FullScoreRoutingKernel<T, 1><<<rows, 32, 0, stream>>>(
          scores, mixing, indices, weights, rows, experts, k, normalize, routed_scaling_factor, routing_epsilon);
    } else {
      FullScoreRoutingKernel<T, 8><<<(rows - 1) / 8 + 1, 256, 0, stream>>>(
          scores, mixing, indices, weights, rows, experts, k, normalize, routed_scaling_factor, routing_epsilon);
    }
  } else {
    FullScoreRoutingGenericKernel<<<(rows - 1) / 128 + 1, 128, 0, stream>>>(
        scores, mixing, indices, weights, rows, experts, k, normalize, routed_scaling_factor, routing_epsilon);
  }
  return cudaGetLastError();
}

template <typename T, int kWarpsPerBlock = 8>
__global__ __launch_bounds__(kWarpsPerBlock * 32) void SigmoidBiasRoutingKernel(
    const T* logits, const float* bias, int* output_indices, float* output_weights,
    int rows, int experts, int k, bool normalize, float routed_scaling_factor, float routing_epsilon) {
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  uint32_t choices[16];
  float probs[16];
  // Issue every load before any math so that a lane's 32 global reads overlap instead of serializing.
  const T* row_logits = logits + static_cast<int64_t>(row) * experts;
  float x[16];
  float b[16];
#pragma unroll
  for (int slot = 0; slot < 16; ++slot) {
    const int expert = lane + 32 * slot;
    x[slot] = expert < experts ? gguf_cuda::CudaTypeToFloat<T>(__ldg(row_logits + expert)) : 0.0f;
  }
  if (bias != nullptr) {
#pragma unroll
    for (int slot = 0; slot < 16; ++slot) {
      const int expert = lane + 32 * slot;
      b[slot] = expert < experts ? __ldg(bias + expert) : 0.0f;
    }
  } else {
#pragma unroll
    for (int slot = 0; slot < 16; ++slot) b[slot] = 0.0f;
  }
#pragma unroll
  for (int slot = 0; slot < 16; ++slot) {
    const int expert = lane + 32 * slot;
    if (expert < experts) {
      const float p = 1.0f / (1.0f + expf(-x[slot]));
      probs[slot] = p;
      choices[slot] = FullScoreRank(p + b[slot]);
    } else {
      probs[slot] = 0.0f;
      choices[slot] = 0u;
    }
  }
  int selected = 0;
  float selected_weight = 0.0f;
  float sum = 0.0f;
  // Lane-local argmax as a pairwise tree over static slots (a dynamically indexed register array would live in local
  // memory); the right operand wins only on a strictly larger key, so ties keep the smaller expert.
  const auto lane_best = [&](uint32_t& best_key, int& best_slot) {
    uint32_t k_tree[16];
    int s_tree[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      k_tree[i] = choices[i];
      s_tree[i] = i;
    }
#pragma unroll
    for (int width = 1; width < 16; width <<= 1) {
#pragma unroll
      for (int i = 0; i + width < 16; i += 2 * width) {
        const bool right = k_tree[i + width] > k_tree[i];
        k_tree[i] = right ? k_tree[i + width] : k_tree[i];
        s_tree[i] = right ? s_tree[i + width] : s_tree[i];
      }
    }
    best_key = k_tree[0];
    best_slot = s_tree[0];
  };
  uint32_t lane_key;
  int lane_slot;
  lane_best(lane_key, lane_slot);
  for (int rank = 0; rank < k; ++rank) {
    // The largest key, then the smallest expert holding it (valid scores rank above the 0 of taken/absent slots).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t best = __reduce_max_sync(0xffffffffu, lane_key);
    const int expert = static_cast<int>(
        __reduce_min_sync(0xffffffffu, lane_key == best ? static_cast<uint32_t>(lane + 32 * lane_slot) : 0xffffffffu));
#else
    uint32_t best = lane_key;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, offset));
    uint32_t win = lane_key == best ? static_cast<uint32_t>(lane + 32 * lane_slot) : 0xffffffffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) win = min(win, __shfl_xor_sync(0xffffffffu, win, offset));
    const int expert = static_cast<int>(win);
#endif
    float weight = 0.0f;
    if ((expert & 31) == lane) {
      const int slot = expert >> 5;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (i == slot) {
          weight = probs[i];
          choices[i] = 0u;
        }
      }
      lane_best(lane_key, lane_slot);
    }
    weight = __shfl_sync(0xffffffffu, weight, expert & 31);
    sum += weight;
    if (lane == rank) {
      selected = expert;
      selected_weight = weight;
    }
  }
  if (lane < k) {
    float weight;
    if (routing_epsilon > 0.0f) {
      const float denom = sum + routing_epsilon;
      const float normalized = denom == 0.0f ? 0.0f : selected_weight / denom;
      weight = (normalize ? normalized : selected_weight) * routed_scaling_factor;
    } else {
      const float inverse_sum = sum == 0.0f ? 0.0f : 1.0f / sum;
      weight = (normalize ? (selected_weight * inverse_sum) : selected_weight) * routed_scaling_factor;
    }
    output_indices[static_cast<int64_t>(row) * k + lane] = selected;
    output_weights[static_cast<int64_t>(row) * k + lane] = weight;
  }
}

// Fused Sigmoid+Bias TopK (128 experts, rows <= 16, k <= 8) + BuildTiles<8> in a single CTA.
// Uses only 4 slots/lane (vs 16 in generic SigmoidBiasRoutingKernel) and skips SMEM scan entirely at rows == 1.
template <typename T>
__global__ __launch_bounds__(512) void MoEPackedSigmoidBias128AndBuildTiles8Kernel(
    const T* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ topk_scales,
    int* __restrict__ topk_indices,
    int num_rows,
    int k,
    bool normalize,
    float routed_scaling_factor,
    float routing_epsilon,
    int* __restrict__ sorted_routes,
    MoEPackedTile* __restrict__ tiles,
    int* __restrict__ d_num_tiles) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ int s_counts[128];
  __shared__ int s_cursor[128];
  __shared__ int s_warp_routes[4];
  __shared__ int s_warp_tiles[4];
  __shared__ int s_route_exp[128];

  if (num_rows > 1 && tid < 128) s_counts[tid] = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  if (num_rows > 1) __syncthreads();

  if (warp < num_rows) {
    const int row = warp;
    const T* row_logits = logits + static_cast<int64_t>(row) * 128;
    uint32_t choices[4];
    float probs[4];
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      const int expert = lane + 32 * slot;
      const float x = gguf_cuda::CudaTypeToFloat<T>(__ldg(row_logits + expert));
      const float p = 1.0f / (1.0f + expf(-x));
      const float sel = p + (bias ? __ldg(bias + expert) : 0.0f);
      probs[slot] = p;
      choices[slot] = FullScoreRank(sel);
    }
    int selected = 0;
    float selected_weight = 0.0f;
    float sum = 0.0f;
    for (int rank = 0; rank < k; ++rank) {
      uint32_t best = 0u;
      int expert = 128;
#pragma unroll
      for (int slot = 0; slot < 4; ++slot) {
        if (choices[slot] > best) {
          best = choices[slot];
          expert = lane + 32 * slot;
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, best, offset);
        const int other_expert = __shfl_xor_sync(0xffffffffu, expert, offset);
        if (other > best || (other == best && other_expert < expert)) {
          best = other;
          expert = other_expert;
        }
      }
      float weight = 0.0f;
      if ((expert & 31) == lane) {
        const int slot = expert >> 5;
        weight = probs[slot];
        choices[slot] = 0u;
      }
      weight = __shfl_sync(0xffffffffu, weight, expert & 31);
      sum += weight;
      if (lane == rank) {
        selected = expert;
        selected_weight = weight;
      }
    }
    if (lane < k) {
      float weight;
      if (routing_epsilon > 0.0f) {
        const float denom = sum + routing_epsilon;
        const float normalized = denom == 0.0f ? 0.0f : selected_weight / denom;
        weight = (normalize ? normalized : selected_weight) * routed_scaling_factor;
      } else {
        const float inverse_sum = sum == 0.0f ? 0.0f : 1.0f / sum;
        weight = (normalize ? (selected_weight * inverse_sum) : selected_weight) * routed_scaling_factor;
      }
      const int route = row * k + lane;
      topk_indices[route] = selected;
      topk_scales[route] = weight;
      if (num_rows == 1) {
        sorted_routes[lane] = lane;
        MoEPackedTile t_out;
        t_out.expert = selected;
        t_out.start_route = lane;
        t_out.count = 1;
        t_out.pad = 0;
        tiles[lane] = t_out;
        if (lane == 0) *d_num_tiles = k;
      } else {
        s_route_exp[route] = selected;
        atomicAdd(&s_counts[selected], 1);
      }
    }
  }
  if (num_rows == 1) return;
  __syncthreads();

  const int total_routes = num_rows * k;
  const int c = (tid < 128) ? s_counts[tid] : 0;
  const int n_tiles = (c + 7) >> 3;
  if (warp < 4) {
    int r_scan = c;
    int t_scan = n_tiles;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int r_up = __shfl_up_sync(0xffffffffu, r_scan, offset);
      const int t_up = __shfl_up_sync(0xffffffffu, t_scan, offset);
      if (lane >= offset) {
        r_scan += r_up;
        t_scan += t_up;
      }
    }
    if (lane == 31) {
      s_warp_routes[warp] = r_scan;
      s_warp_tiles[warp] = t_scan;
    }
  }
  __syncthreads();

  if (warp == 0 && lane < 4) {
    int wr = s_warp_routes[lane];
    int wt = s_warp_tiles[lane];
#pragma unroll
    for (int offset = 1; offset < 4; offset <<= 1) {
      const int wr_up = __shfl_up_sync(0xFu, wr, offset);
      const int wt_up = __shfl_up_sync(0xFu, wt, offset);
      if (lane >= offset) {
        wr += wr_up;
        wt += wt_up;
      }
    }
    s_warp_routes[lane] = wr;
    s_warp_tiles[lane] = wt;
    if (lane == 3) *d_num_tiles = wt;
  }
  __syncthreads();

  if (warp < 4) {
    int r_scan = c;
    int t_scan = n_tiles;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int r_up = __shfl_up_sync(0xffffffffu, r_scan, offset);
      const int t_up = __shfl_up_sync(0xffffffffu, t_scan, offset);
      if (lane >= offset) {
        r_scan += r_up;
        t_scan += t_up;
      }
    }
    const int r_base = ((warp > 0) ? s_warp_routes[warp - 1] : 0) + r_scan - c;
    const int t_base = ((warp > 0) ? s_warp_tiles[warp - 1] : 0) + t_scan - n_tiles;
    s_cursor[tid] = r_base;
    for (int ti = 0; ti < n_tiles; ++ti) {
      MoEPackedTile t_out;
      t_out.expert = tid;
      t_out.start_route = r_base + ti * 8;
      t_out.count = min(8, c - ti * 8);
      t_out.pad = 0;
      tiles[t_base + ti] = t_out;
    }
  }
  __syncthreads();

  if (tid < total_routes) {
    const int e = s_route_exp[tid];
    const int dst = atomicAdd(&s_cursor[e], 1);
    sorted_routes[dst] = tid;
  }
}

template <typename T>
cudaError_t DispatchSigmoidBiasRouting(const T* logits, const float* bias, int* indices, float* weights,
                                       int rows, int experts, int k, bool normalize,
                                       float routed_scaling_factor, float routing_epsilon, cudaStream_t stream) {
  if (rows < 0 || k <= 0 || k > experts || experts > 512 || k > 32) return cudaErrorInvalidValue;
  if (rows == 0) return cudaSuccess;
  if (rows <= 64) {
    SigmoidBiasRoutingKernel<T, 1><<<rows, 32, 0, stream>>>(
        logits, bias, indices, weights, rows, experts, k, normalize, routed_scaling_factor, routing_epsilon);
  } else {
    SigmoidBiasRoutingKernel<T, 8><<<(rows - 1) / 8 + 1, 256, 0, stream>>>(
        logits, bias, indices, weights, rows, experts, k, normalize, routed_scaling_factor, routing_epsilon);
  }
  return cudaGetLastError();
}

__device__ __forceinline__ int64_t GateExpStrideBytes(const MoEPackedParams& p) {
  return p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes
                                     : static_cast<int64_t>(p.inter_size) * p.gate_row_bytes;
}

__device__ __forceinline__ int64_t UpExpStrideBytes(const MoEPackedParams& p) {
  return p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes
                                   : static_cast<int64_t>(p.inter_size) * p.up_row_bytes;
}

template <typename CudaT>
__device__ __forceinline__ CudaT EvalMoEPackedFc1Activation(
    float g_raw, float u_raw, int expert, const MoEPackedParams& p) {
  if (p.gate_up_scales != nullptr) {
    const float sc = __ldg(p.gate_up_scales + expert);
    g_raw *= sc;
    u_raw *= sc;
  }
  const float g_val = gguf_cuda::CudaTypeToFloat<CudaT>(gguf_cuda::FloatToCudaType<CudaT>(g_raw));
  const float u_val = gguf_cuda::CudaTypeToFloat<CudaT>(gguf_cuda::FloatToCudaType<CudaT>(u_raw));
  if (p.relu_squared) {
    const float clamped = p.relu2_softcap > 0.0f ? p.relu2_softcap * tanhf(g_val / p.relu2_softcap) : g_val;
    const float pos = clamped < 0.0f ? 0.0f : clamped;
    return gguf_cuda::FloatToCudaType<CudaT>(pos * pos);
  }
  if (p.situ_activation) {
    const float sig = 1.0f / (1.0f + expf(-g_val));
    const float g_act = (p.situ_beta * tanhf(g_val / p.situ_beta)) * sig;
    const float u_act = (p.situ_linear_beta > 0.0f)
                            ? (p.situ_linear_beta * tanhf(u_val / p.situ_linear_beta))
                            : u_val;
    return gguf_cuda::FloatToCudaType<CudaT>(g_act * u_act);
  }
  return gguf_cuda::FloatToCudaType<CudaT>(u_val * (g_val / (1.0f + expf(-g_val))));
}

constexpr int kMoEPackedMaxExperts = 512;
constexpr int kMoEPackedMaxK = 16;

template <const uint8_t* MoEPackedSlotWeights::* Weight>
__device__ __forceinline__ const uint8_t* ResidentWeight(
    const MoEPackedParams& p, const uint8_t* bank, int slot, int64_t expert_bytes) {
  if (p.borrowed_weights != nullptr && slot >= p.native_slots) {
    return p.borrowed_weights[slot - p.native_slots].*Weight;
  }
  return bank + static_cast<int64_t>(slot) * expert_bytes;
}

// Softmax + top-k over 512 experts for one row, computed by one warp (lane = threadIdx.x & 31). Uses the exact same
// warp reduction and tie-breaking key as FusedSoftmaxTopKMapsKernel. With `s_scales`/`s_indices`, routes below
// kMoEPackedMaxDecodeRoutes are also written to those shared-memory copies.
template <typename CudaT>
__device__ __forceinline__ void MoEPackedSoftmaxTopK512Warp(
    const CudaT* __restrict__ logits,
    float* __restrict__ topk_scales,
    int* __restrict__ topk_indices,
    int row,
    int lane,
    int k,
    bool normalize_scales,
    float* s_scales = nullptr,
    int* s_indices = nullptr,
    int max_s_routes = kMoEPackedMaxDecodeRoutes) {
  constexpr int num_experts = 512;
  const CudaT* row_logits = logits + static_cast<size_t>(row) * num_experts;
  float scores[16];
  uint32_t keys[16];
  float local_max = onnxruntime::cuda::topk::kNegativeInfinity;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int base = (lane + 32 * w) * 4;
    float v[4];
    if ((reinterpret_cast<uintptr_t>(row_logits + base) & 7u) == 0) {
      FusedRouteLoad4(row_logits + base, v);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] = gguf_cuda::CudaTypeToFloat<CudaT>(row_logits[base + j]);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      scores[w * 4 + j] = v[j] == 0.0f ? 0.0f : v[j];
      keys[w * 4 + j] = FusedRouteKey(v[j], base + j, true);
      local_max = fmaxf(local_max, v[j]);
    }
  }

#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFu, local_max, offset);
    local_max = (local_max < other) ? other : local_max;
  }
  const float max_val = local_max;

  // Each lane sorts its 16 keys (descending, bitonic network), so every round only takes the warp max of the lanes'
  // first keys and the winning lane drops its first key. Keys are unique, so the winners are those of a full scan per
  // round (as before), at about 0.4 us less per call.
#pragma unroll
  for (int kk = 2; kk <= 16; kk <<= 1) {
#pragma unroll
    for (int jj = kk >> 1; jj > 0; jj >>= 1) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int l = i ^ jj;
        if (l > i) {
          const uint32_t a = keys[i];
          const uint32_t b = keys[l];
          const bool desc = (i & kk) == 0;
          keys[i] = desc ? max(a, b) : min(a, b);
          keys[l] = desc ? min(a, b) : max(a, b);
        }
      }
    }
  }
  uint32_t winners[kMoEPackedMaxK];
#pragma unroll
  for (int r = 0; r < kMoEPackedMaxK; ++r) {
    if (r < k) {
      const uint32_t head = keys[0];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      winners[r] = __reduce_max_sync(0xFFFFFFFFu, head);
#else
      uint32_t best = head;
#pragma unroll
      for (int offset = 16; offset >= 1; offset >>= 1) {
        best = max(best, __shfl_xor_sync(0xFFFFFFFFu, best, offset));
      }
      winners[r] = best;
#endif
      const bool take = head == winners[r];
#pragma unroll
      for (int j = 0; j < 15; ++j) {
        keys[j] = take ? keys[j + 1] : keys[j];
      }
      keys[15] = take ? 0u : keys[15];
    } else {
      winners[r] = 0u;
    }
  }

  float part[4];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sum += expf(scores[w * 4 + j] - max_val);
    }
    part[w] = sum;
  }
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      part[w] += __shfl_xor_sync(0xFFFFFFFFu, part[w], offset);
    }
  }
  const float block_sum = ((__shfl_sync(0xFFFFFFFFu, part[0], 0) + __shfl_sync(0xFFFFFFFFu, part[1], 0)) +
                           __shfl_sync(0xFFFFFFFFu, part[2], 0)) +
                          __shfl_sync(0xFFFFFFFFu, part[3], 0);
  const float inv_sum = onnxruntime::cuda::topk::SafeInvSum(block_sum);

  uint32_t selected = 0;
  float prob = 0.0f;
  float scale_sum = 0.0f;
#pragma unroll
  for (int r = 0; r < kMoEPackedMaxK; ++r) {
    if (r < k) {
      const float p = onnxruntime::cuda::topk::SoftmaxScale(FusedRouteScore(winners[r]), max_val, inv_sum);
      scale_sum += p;
      if (lane == r) {
        selected = winners[r];
        prob = p;
      }
    }
  }
  const float denom = onnxruntime::cuda::topk::TopKNormalizeDenom(normalize_scales, scale_sum);
  if (lane < k) {
    const int expert = 0x1FFF - static_cast<int>(selected & 0x1FFFu);
    const float scale = normalize_scales ? (prob / denom) : prob;
    topk_scales[static_cast<size_t>(row) * k + lane] = scale;
    topk_indices[static_cast<size_t>(row) * k + lane] = expert;
    const int route = row * k + lane;
    if (s_scales != nullptr && route < max_s_routes) {
      s_scales[route] = scale;
      s_indices[route] = expert;
    }
  }
}

template <typename CudaT>
__device__ __forceinline__ void MoEPackedSoftmaxTopK256Warp(
    const CudaT* __restrict__ logits,
    float* __restrict__ topk_scales,
    int* __restrict__ topk_indices,
    int row,
    int lane,
    int k,
    bool normalize_scales,
    float* s_scales = nullptr,
    int* s_indices = nullptr,
    int max_s_routes = kMoEPackedMaxDecodeRoutes) {
  constexpr int num_experts = 256;
  const CudaT* row_logits = logits + static_cast<size_t>(row) * num_experts;
  float scores[8];
  uint32_t keys[8];
  float local_max = onnxruntime::cuda::topk::kNegativeInfinity;
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const int base = (lane + 32 * w) * 4;
    float v[4];
    if ((reinterpret_cast<uintptr_t>(row_logits + base) & 7u) == 0) {
      FusedRouteLoad4(row_logits + base, v);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] = gguf_cuda::CudaTypeToFloat<CudaT>(row_logits[base + j]);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      scores[w * 4 + j] = v[j] == 0.0f ? 0.0f : v[j];
      keys[w * 4 + j] = FusedRouteKey(v[j], base + j, true);
      local_max = fmaxf(local_max, v[j]);
    }
  }

#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFu, local_max, offset);
    local_max = (local_max < other) ? other : local_max;
  }
  const float max_val = local_max;

#pragma unroll
  for (int kk = 2; kk <= 8; kk <<= 1) {
#pragma unroll
    for (int jj = kk >> 1; jj > 0; jj >>= 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int l = i ^ jj;
        if (l > i) {
          const uint32_t a = keys[i];
          const uint32_t b = keys[l];
          const bool desc = (i & kk) == 0;
          keys[i] = desc ? max(a, b) : min(a, b);
          keys[l] = desc ? min(a, b) : max(a, b);
        }
      }
    }
  }
  uint32_t winners[kMoEPackedMaxK];
#pragma unroll
  for (int r = 0; r < kMoEPackedMaxK; ++r) {
    if (r < k) {
      const uint32_t head = keys[0];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      winners[r] = __reduce_max_sync(0xFFFFFFFFu, head);
#else
      uint32_t best = head;
#pragma unroll
      for (int offset = 16; offset >= 1; offset >>= 1) {
        best = max(best, __shfl_xor_sync(0xFFFFFFFFu, best, offset));
      }
      winners[r] = best;
#endif
      const bool take = head == winners[r];
#pragma unroll
      for (int j = 0; j < 7; ++j) {
        keys[j] = take ? keys[j + 1] : keys[j];
      }
      keys[7] = take ? 0u : keys[7];
    } else {
      winners[r] = 0u;
    }
  }

  float part[2];
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sum += expf(scores[w * 4 + j] - max_val);
    }
    part[w] = sum;
  }
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      part[w] += __shfl_xor_sync(0xFFFFFFFFu, part[w], offset);
    }
  }
  const float block_sum = __shfl_sync(0xFFFFFFFFu, part[0], 0) + __shfl_sync(0xFFFFFFFFu, part[1], 0);
  const float inv_sum = onnxruntime::cuda::topk::SafeInvSum(block_sum);

  uint32_t selected = 0;
  float prob = 0.0f;
  float scale_sum = 0.0f;
#pragma unroll
  for (int r = 0; r < kMoEPackedMaxK; ++r) {
    if (r < k) {
      const float p = onnxruntime::cuda::topk::SoftmaxScale(FusedRouteScore(winners[r]), max_val, inv_sum);
      scale_sum += p;
      if (lane == r) {
        selected = winners[r];
        prob = p;
      }
    }
  }
  const float denom = onnxruntime::cuda::topk::TopKNormalizeDenom(normalize_scales, scale_sum);
  if (lane < k) {
    const int expert = 0x1FFF - static_cast<int>(selected & 0x1FFFu);
    const float scale = normalize_scales ? (prob / denom) : prob;
    topk_scales[static_cast<size_t>(row) * k + lane] = scale;
    topk_indices[static_cast<size_t>(row) * k + lane] = expert;
    const int route = row * k + lane;
    if (s_scales != nullptr && route < max_s_routes) {
      s_scales[route] = scale;
      s_indices[route] = expert;
    }
  }
}

// Softmax + top-k over 512 experts for arbitrary num_rows (8 warps per CTA, 1 warp per row).
template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedSoftmaxTopK512Kernel(
    const CudaT* __restrict__ logits,
    float* __restrict__ topk_scales,
    int* __restrict__ topk_indices,
    int num_rows,
    int k,
    bool normalize_scales) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= num_rows) return;
  MoEPackedSoftmaxTopK512Warp(logits, topk_scales, topk_indices, row, lane, k, normalize_scales);
}

// Generic Softmax + TopK for num_experts != 512, including independent FP32 logits.
template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedSoftmaxTopKGenericKernel(
    const CudaT* __restrict__ logits,
    float* __restrict__ topk_scales,
    int* __restrict__ topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= num_rows) return;

  const CudaT* row_logits = logits + static_cast<size_t>(row) * num_experts;
  float local_max = onnxruntime::cuda::topk::kNegativeInfinity;
  for (int e = lane; e < num_experts; e += 32) {
    const float v = gguf_cuda::CudaTypeToFloat<CudaT>(row_logits[e]);
    local_max = fmaxf(local_max, v);
  }
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
  }
  const float max_val = local_max;

  float local_sum = 0.0f;
  for (int e = lane; e < num_experts; e += 32) {
    const float v = gguf_cuda::CudaTypeToFloat<CudaT>(row_logits[e]);
    local_sum += expf(v - max_val);
  }
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, offset);
  }
  const float inv_sum = onnxruntime::cuda::topk::SafeInvSum(local_sum);

  using Key = std::conditional_t<std::is_same_v<CudaT, float>, uint64_t, uint32_t>;
  Key winners[kMoEPackedMaxK];
  for (int r = 0; r < k; ++r) {
    Key best = 0u;
    for (int e = lane; e < num_experts; e += 32) {
      const float v = gguf_cuda::CudaTypeToFloat<CudaT>(row_logits[e]);
      Key key;
      if constexpr (std::is_same_v<CudaT, float>) {
        const uint32_t bits = v == 0.0f ? 0u : __float_as_uint(v);
        const uint32_t sortable = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        // The narrow-score key discards low FP32 mantissa bits.
        key = (static_cast<uint64_t>(sortable) << 32) | (0xffffffffu - static_cast<uint32_t>(e));
      } else {
        key = FusedRouteKey(v, e, true);
      }
      for (int prev = 0; prev < r; ++prev) {
        if (key == winners[prev]) key = 0u;
      }
      best = best > key ? best : key;
    }
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      const Key other = __shfl_xor_sync(0xFFFFFFFFu, best, offset);
      best = best > other ? best : other;
    }
    winners[r] = best;
  }

  float scale_sum = 0.0f;
  Key selected = 0u;
  float prob = 0.0f;
  for (int r = 0; r < k; ++r) {
    float score;
    if constexpr (std::is_same_v<CudaT, float>) {
      const int expert = static_cast<int>(0xffffffffu - static_cast<uint32_t>(winners[r]));
      score = row_logits[expert];
    } else {
      score = FusedRouteScore(winners[r]);
    }
    const float p = onnxruntime::cuda::topk::SoftmaxScale(score, max_val, inv_sum);
    scale_sum += p;
    if (lane == r) {
      selected = winners[r];
      prob = p;
    }
  }
  const float denom = onnxruntime::cuda::topk::TopKNormalizeDenom(normalize_scales, scale_sum);
  if (lane < k) {
    const int expert = std::is_same_v<CudaT, float>
                           ? static_cast<int>(0xffffffffu - static_cast<uint32_t>(selected))
                           : 0x1FFF - static_cast<int>(selected & 0x1FFFu);
    topk_scales[static_cast<size_t>(row) * k + lane] = normalize_scales ? (prob / denom) : prob;
    topk_indices[static_cast<size_t>(row) * k + lane] = expert;
  }
}

// Parallel single-CTA bucket & tile builder: groups total_routes (route_id = 0..total_routes-1)
// by expert (0..num_experts-1) into tiles of up to kTileRoutes routes sharing the same expert.
template <int kTileRoutes>
__global__ __launch_bounds__(512) void BuildMoEPackedTilesKernel(
    const int* __restrict__ topk_indices,
    int total_routes,
    int num_experts,
    int* __restrict__ sorted_routes,
    MoEPackedTile* __restrict__ tiles,
    int* __restrict__ d_num_tiles) {
  __shared__ int s_counts[kMoEPackedMaxExperts];
  __shared__ int s_cursor[kMoEPackedMaxExperts];
  __shared__ int s_warp_routes[16];
  __shared__ int s_warp_tiles[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  s_counts[tid] = 0;
  __syncthreads();

  for (int r = tid; r < total_routes; r += 512) {
    const int e = topk_indices[r];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts)) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  const int c = (tid < num_experts) ? s_counts[tid] : 0;
  const int n_tiles = (c + kTileRoutes - 1) / kTileRoutes;

  int r_scan = c;
  int t_scan = n_tiles;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int r_up = __shfl_up_sync(0xFFFFFFFFu, r_scan, offset);
    const int t_up = __shfl_up_sync(0xFFFFFFFFu, t_scan, offset);
    if (lane >= offset) {
      r_scan += r_up;
      t_scan += t_up;
    }
  }
  if (lane == 31) {
    s_warp_routes[warp] = r_scan;
    s_warp_tiles[warp] = t_scan;
  }
  __syncthreads();

  if (warp == 0) {
    int wr = (lane < 16) ? s_warp_routes[lane] : 0;
    int wt = (lane < 16) ? s_warp_tiles[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1) {
      const int wr_up = __shfl_up_sync(0xFFFFFFFFu, wr, offset);
      const int wt_up = __shfl_up_sync(0xFFFFFFFFu, wt, offset);
      if (lane >= offset) {
        wr += wr_up;
        wt += wt_up;
      }
    }
    if (lane < 16) {
      s_warp_routes[lane] = wr;
      s_warp_tiles[lane] = wt;
    }
    if (lane == 15) {
      *d_num_tiles = wt;
    }
  }
  __syncthreads();

  const int warp_r_base = (warp > 0) ? s_warp_routes[warp - 1] : 0;
  const int warp_t_base = (warp > 0) ? s_warp_tiles[warp - 1] : 0;
  const int exc_r = warp_r_base + r_scan - c;
  const int exc_t = warp_t_base + t_scan - n_tiles;
  if (tid < num_experts) {
    s_cursor[tid] = exc_r;
  }
  __syncthreads();

  for (int r = tid; r < total_routes; r += 512) {
    const int e = topk_indices[r];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts)) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      sorted_routes[pos] = r;
    }
  }

  if (tid < num_experts && n_tiles > 0) {
    for (int t = 0; t < n_tiles; ++t) {
      MoEPackedTile tile{};
      tile.expert = tid;
      tile.start_route = exc_r + t * kTileRoutes;
      const int rem = c - t * kTileRoutes;
      tile.count = rem < kTileRoutes ? rem : kTileRoutes;
      tile.pad = 0;
      tiles[exc_t + t] = tile;
    }
  }
}

// Fused single-CTA Softmax+TopK (256 or 512 experts, up to 32 rows) + 8-route tile builder for all-GPU decode.
// Launched with programmatic dependent launch behind RouterGateUpProjKernel so histogram initialization overlaps
// the router tail and topk_indices stays in shared memory instead of round-tripping through global memory.
template <typename CudaT, int kExperts = 512>
__global__ __launch_bounds__(kExperts) void MoEPackedSoftmaxTopKAndBuildTiles8Kernel(
    const CudaT* __restrict__ logits,
    float* __restrict__ topk_scales,
    int* __restrict__ topk_indices,
    int num_rows,
    int k,
    bool normalize_scales,
    int* __restrict__ sorted_routes,
    MoEPackedTile* __restrict__ tiles,
    int* __restrict__ d_num_tiles,
    const int64_t* __restrict__ d_active_rows) {
  constexpr int kTileRoutes = 8;
  constexpr int kFusedMaxRoutes = 512;
  constexpr int kWarps = kExperts >> 5;
  __shared__ int s_counts[kExperts];
  __shared__ int s_cursor[kExperts];
  __shared__ int s_route_e[kFusedMaxRoutes];
  __shared__ float s_route_sc[kFusedMaxRoutes];
  __shared__ int s_warp_routes[kWarps];
  __shared__ int s_warp_tiles[kWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  s_counts[tid] = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  int eff_rows = num_rows;
  if (d_active_rows != nullptr) {
    const int64_t ar = *d_active_rows;
    if (ar > 0 && ar < static_cast<int64_t>(num_rows)) {
      eff_rows = static_cast<int>(ar);
    }
  }

  for (int row = warp; row < eff_rows; row += kWarps) {
    if constexpr (kExperts == 512) {
      MoEPackedSoftmaxTopK512Warp(logits, topk_scales, topk_indices, row, lane, k, normalize_scales,
                                  s_route_sc, s_route_e, kFusedMaxRoutes);
    } else {
      MoEPackedSoftmaxTopK256Warp(logits, topk_scales, topk_indices, row, lane, k, normalize_scales,
                                  s_route_sc, s_route_e, kFusedMaxRoutes);
    }
  }
  __syncthreads();

  const int total_routes = eff_rows * k;
  for (int r = tid; r < total_routes; r += kExperts) {
    const int e = s_route_e[r];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(kExperts)) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  const int c = s_counts[tid];
  const int n_tiles = (c + kTileRoutes - 1) / kTileRoutes;

  int r_scan = c;
  int t_scan = n_tiles;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int r_up = __shfl_up_sync(0xFFFFFFFFu, r_scan, offset);
    const int t_up = __shfl_up_sync(0xFFFFFFFFu, t_scan, offset);
    if (lane >= offset) {
      r_scan += r_up;
      t_scan += t_up;
    }
  }
  if (lane == 31) {
    s_warp_routes[warp] = r_scan;
    s_warp_tiles[warp] = t_scan;
  }
  __syncthreads();

  if (warp == 0) {
    int wr = (lane < kWarps) ? s_warp_routes[lane] : 0;
    int wt = (lane < kWarps) ? s_warp_tiles[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < kWarps; offset <<= 1) {
      const int wr_up = __shfl_up_sync(0xFFFFFFFFu, wr, offset);
      const int wt_up = __shfl_up_sync(0xFFFFFFFFu, wt, offset);
      if (lane >= offset) {
        wr += wr_up;
        wt += wt_up;
      }
    }
    if (lane < kWarps) {
      s_warp_routes[lane] = wr;
      s_warp_tiles[lane] = wt;
    }
    if (lane == kWarps - 1) {
      *d_num_tiles = wt;
    }
  }
  __syncthreads();

  const int warp_r_base = (warp > 0) ? s_warp_routes[warp - 1] : 0;
  const int warp_t_base = (warp > 0) ? s_warp_tiles[warp - 1] : 0;
  const int exc_r = warp_r_base + r_scan - c;
  const int exc_t = warp_t_base + t_scan - n_tiles;
  s_cursor[tid] = exc_r;
  __syncthreads();

  for (int r = tid; r < total_routes; r += kExperts) {
    const int e = s_route_e[r];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(kExperts)) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      sorted_routes[pos] = r;
    }
  }

  if (n_tiles > 0) {
    for (int t = 0; t < n_tiles; ++t) {
      MoEPackedTile tile{};
      tile.expert = tid;
      tile.start_route = exc_r + t * kTileRoutes;
      const int rem = c - t * kTileRoutes;
      tile.count = rem < kTileRoutes ? rem : kTileRoutes;
      tile.pad = 0;
      tiles[exc_t + t] = tile;
    }
  }
}

template <int kTileRoutes>
__global__ __launch_bounds__(512) void BuildMoEPackedResidentTilesKernel(
    const int* __restrict__ topk_indices,
    const int* __restrict__ expert_to_slot,
    int active_slots,
    int total_routes,
    int num_experts,
    int* __restrict__ sorted_routes,
    MoEPackedTile* __restrict__ tiles,
    int* __restrict__ d_num_tiles,
    int* __restrict__ d_exp_counts) {
  __shared__ int s_counts[kMoEPackedMaxExperts];
  __shared__ int s_exp_counts[kMoEPackedMaxExperts];
  __shared__ int s_cursor[kMoEPackedMaxExperts];
  __shared__ int s_warp_routes[16];
  __shared__ int s_warp_tiles[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  s_counts[tid] = 0;
  if (d_exp_counts != nullptr) {
    s_exp_counts[tid] = 0;
  }
  __syncthreads();

  for (int r = tid; r < total_routes; r += 512) {
    const int e = topk_indices[r];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts)) {
      if (d_exp_counts != nullptr) {
        atomicAdd(&s_exp_counts[e], 1);
      }
      if (active_slots > 0 && expert_to_slot != nullptr) {
        const int slot = expert_to_slot[e];
        if (static_cast<unsigned int>(slot) < static_cast<unsigned int>(active_slots)) {
          atomicAdd(&s_counts[slot], 1);
        }
      }
    }
  }
  __syncthreads();

  if (d_exp_counts != nullptr && tid < num_experts) {
    d_exp_counts[tid] = s_exp_counts[tid];
  }
  if (active_slots <= 0 || expert_to_slot == nullptr) {
    if (tid == 0) {
      *d_num_tiles = 0;
    }
    return;
  }

  const int c = (tid < active_slots) ? s_counts[tid] : 0;
  const int n_tiles = (c + kTileRoutes - 1) / kTileRoutes;

  int r_scan = c;
  int t_scan = n_tiles;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int r_up = __shfl_up_sync(0xFFFFFFFFu, r_scan, offset);
    const int t_up = __shfl_up_sync(0xFFFFFFFFu, t_scan, offset);
    if (lane >= offset) {
      r_scan += r_up;
      t_scan += t_up;
    }
  }
  if (lane == 31) {
    s_warp_routes[warp] = r_scan;
    s_warp_tiles[warp] = t_scan;
  }
  __syncthreads();

  if (warp == 0) {
    int wr = (lane < 16) ? s_warp_routes[lane] : 0;
    int wt = (lane < 16) ? s_warp_tiles[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1) {
      const int wr_up = __shfl_up_sync(0xFFFFFFFFu, wr, offset);
      const int wt_up = __shfl_up_sync(0xFFFFFFFFu, wt, offset);
      if (lane >= offset) {
        wr += wr_up;
        wt += wt_up;
      }
    }
    if (lane < 16) {
      s_warp_routes[lane] = wr;
      s_warp_tiles[lane] = wt;
    }
    if (lane == 15) {
      *d_num_tiles = wt;
    }
  }
  __syncthreads();

  const int warp_r_base = (warp > 0) ? s_warp_routes[warp - 1] : 0;
  const int warp_t_base = (warp > 0) ? s_warp_tiles[warp - 1] : 0;
  const int exc_r = warp_r_base + r_scan - c;
  const int exc_t = warp_t_base + t_scan - n_tiles;
  if (tid < active_slots) {
    s_cursor[tid] = exc_r;
  }
  __syncthreads();

  for (int r = tid; r < total_routes; r += 512) {
    const int e = topk_indices[r];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts)) {
      const int slot = expert_to_slot[e];
      if (static_cast<unsigned int>(slot) < static_cast<unsigned int>(active_slots)) {
        const int pos = atomicAdd(&s_cursor[slot], 1);
        sorted_routes[pos] = r;
      }
    }
  }

  if (tid < active_slots && n_tiles > 0) {
    for (int t = 0; t < n_tiles; ++t) {
      MoEPackedTile tile{};
      tile.expert = tid;
      tile.start_route = exc_r + t * kTileRoutes;
      const int rem = c - t * kTileRoutes;
      tile.count = rem < kTileRoutes ? rem : kTileRoutes;
      tile.pad = 0;
      tiles[exc_t + t] = tile;
    }
  }
}

template <int kTileRoutes>
__global__ __launch_bounds__(512) void BuildMoEPackedWaveTilesKernel(
    const int* __restrict__ topk_indices,
    MoEPackedWaveExperts wave_experts,
    int w_cnt,
    int total_routes,
    int num_experts,
    int* __restrict__ sorted_routes,
    MoEPackedTile* __restrict__ tiles,
    int* __restrict__ d_num_tiles) {
  __shared__ int s_wave_slot[kMoEPackedMaxExperts];
  __shared__ int s_counts[32];
  __shared__ int s_cursor[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;

  s_wave_slot[tid] = -1;
  if (tid < 32) {
    s_counts[tid] = 0;
  }
  __syncthreads();

  if (tid < w_cnt) {
    const int e = wave_experts.ids[tid];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts)) {
      s_wave_slot[e] = tid;
    }
  }
  __syncthreads();

  for (int r = tid; r < total_routes; r += 512) {
    const int e = topk_indices[r];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts)) {
      const int w_slot = s_wave_slot[e];
      if (w_slot >= 0) {
        atomicAdd(&s_counts[w_slot], 1);
      }
    }
  }
  __syncthreads();

  if (tid < 32) {
    const int c = (lane < w_cnt) ? s_counts[lane] : 0;
    const int n_tiles = (c + kTileRoutes - 1) / kTileRoutes;
    int r_scan = c;
    int t_scan = n_tiles;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int r_up = __shfl_up_sync(0xFFFFFFFFu, r_scan, offset);
      const int t_up = __shfl_up_sync(0xFFFFFFFFu, t_scan, offset);
      if (lane >= offset) {
        r_scan += r_up;
        t_scan += t_up;
      }
    }
    if (lane == 31) {
      *d_num_tiles = t_scan;
    }
    const int exc_r = r_scan - c;
    const int exc_t = t_scan - n_tiles;
    s_cursor[lane] = exc_r;
    if (lane < w_cnt && n_tiles > 0) {
      for (int t = 0; t < n_tiles; ++t) {
        MoEPackedTile tile{};
        tile.expert = lane;
        tile.start_route = exc_r + t * kTileRoutes;
        const int rem = c - t * kTileRoutes;
        tile.count = rem < kTileRoutes ? rem : kTileRoutes;
        tile.pad = 0;
        tiles[exc_t + t] = tile;
      }
    }
  }
  __syncthreads();

  for (int r = tid; r < total_routes; r += 512) {
    const int e = topk_indices[r];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts)) {
      const int w_slot = s_wave_slot[e];
      if (w_slot >= 0) {
        const int pos = atomicAdd(&s_cursor[w_slot], 1);
        sorted_routes[pos] = r;
      }
    }
  }
}

// Decode Warp-K-Split Tensor-Core BF16 FC1 + SwiGLU kernel (inspired by bolt_ops.cu MmaGemvKernel):
// KW=4 warps (128 threads) per CTA split K across the 4 warps (only 20 iterations/warp for K=2560,
// zero __syncthreads() in the K-loop) while computing MT*8 = 16 inter_size channels (32 gate+up rows).
template <int KW, int MT, int kGateUpType>
__global__ __launch_bounds__(KW * 32) void MoEPackedFc1DecodeWarpKSplitKernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ gate_weights,
    const uint8_t* __restrict__ up_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc1_out,
    const uint8_t* const* __restrict__ uva_gate_ptrs = nullptr,
    const uint8_t* const* __restrict__ uva_up_ptrs = nullptr) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= __ldg(d_num_tiles)) return;

  constexpr int kThreads = KW * 32;
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int kLutU64Count = (kGateUpType == kGgmlTypeIQ2_S || kGateUpType == kGgmlTypeIQ1_S)
                                   ? 1024
                                   : ((kGateUpType == kGgmlTypeIQ2_XS || kGateUpType == kGgmlTypeIQ3_XXS)
                                          ? 512
                                          : ((kGateUpType == kGgmlTypeIQ2_XXS || kGateUpType == kGgmlTypeIQ3_S)
                                                 ? 256
                                                 : 1));

  __shared__ uint64_t s_lut[kLutU64Count];
  __shared__ float s_red[KW][MT * 16][9];
  __shared__ int s_routes[8];
  __shared__ int s_token_rows[8];

  const MoEPackedTile tile = tiles[tile_idx];
  const int count = tile.count;
  const int expert = tile.expert;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 8) {
    const int r = (tid < count) ? __ldg(&sorted_routes[tile.start_route + tid]) : 0;
    s_routes[tid] = r;
    s_token_rows[tid] = r / p.k;
  }
  if constexpr (kGateUpType == kGgmlTypeIQ2_XXS) {
    for (int i = tid; i < 256; i += kThreads) s_lut[i] = __ldg(iq2xxs_grid + i);
  } else if constexpr (kGateUpType == kGgmlTypeIQ2_XS) {
    for (int i = tid; i < 512; i += kThreads) s_lut[i] = __ldg(iq2xs_grid + i);
  } else if constexpr (kGateUpType == kGgmlTypeIQ2_S) {
    for (int i = tid; i < 1024; i += kThreads) s_lut[i] = __ldg(iq2s_grid + i);
  } else if constexpr (kGateUpType == kGgmlTypeIQ1_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 2048; i += kThreads) s_lut32[i] = __ldg(gguf_cuda::iq1s_grid_gpu + i);
  } else if constexpr (kGateUpType == kGgmlTypeIQ3_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 512; i += kThreads) s_lut32[i] = __ldg(iq3s_grid + i);
  } else if constexpr (kGateUpType == kGgmlTypeIQ3_XXS) {
    // Replicate 256-entry uint32 LUT 4x across banks [entry * 4 + bank] to avoid 4-lane bank conflicts.
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 256; i += kThreads) {
      const uint32_t v = __ldg(iq3xxs_grid + i);
      s_lut32[i * 4 + 0] = v;
      s_lut32[i * 4 + 1] = v;
      s_lut32[i * 4 + 2] = v;
      s_lut32[i * 4 + 3] = v;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int cta_ch_base = static_cast<int>(blockIdx.x) * (MT * 8);

  const uint8_t* exp_gate_base = (uva_gate_ptrs != nullptr)
                                     ? uva_gate_ptrs[expert]
                                     : ResidentWeight<&MoEPackedSlotWeights::gate>(
                                           p, gate_weights, expert, GateExpStrideBytes(p));
  const uint8_t* exp_up_base = (uva_up_ptrs != nullptr)
                                   ? uva_up_ptrs[expert]
                                   : ResidentWeight<&MoEPackedSlotWeights::up>(
                                         p, up_weights, expert, UpExpStrideBytes(p));
  const uint8_t* gate_ptrs[MT];
  const uint8_t* up_ptrs[MT];
  bool valid_rows[MT];
  float acc[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int j_out = cta_ch_base + m * 8 + g;
    valid_rows[m] = (j_out < p.inter_size);
    const int64_t row_off = static_cast<int64_t>(valid_rows[m] ? j_out : 0);
    gate_ptrs[m] = exp_gate_base + row_off * p.gate_row_bytes;
    up_ptrs[m] = exp_up_base + row_off * p.up_row_bytes;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[m][i] = 0.0f;
    }
  }

  const bool x_valid = (g < count);
  const __nv_bfloat16* x_row =
      input + static_cast<int64_t>(x_valid ? s_token_rows[g] : 0) * p.hidden_size;
  const bool x_aligned = ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0) && ((p.hidden_size & 7) == 0);

  if constexpr (kGateUpType == kGgmlTypeNVFP4 || kGateUpType == kGgmlTypeQ8_0) {
    constexpr int kPairBytes = (kGateUpType == kGgmlTypeNVFP4) ? 36 : 68;
    if ((p.hidden_size & 63) == 0 &&
        (reinterpret_cast<uintptr_t>(gate_weights) & 3u) == 0 &&
        (reinterpret_cast<uintptr_t>(up_weights) & 3u) == 0 &&
        (p.gate_row_bytes & 3) == 0 && (p.up_row_bytes & 3) == 0) {
      const int num_pairs = p.hidden_size >> 6;
      for (int pair_idx = warp; pair_idx < num_pairs; pair_idx += KW) {
        const __nv_bfloat16* x_ptr0 = x_row + pair_idx * 64 + t * 8;
        const __nv_bfloat16* x_ptr1 = x_ptr0 + 32;
        const uint4 b_vec0 = x_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(x_ptr0))
                                                  : gguf_cuda::LoadU4Dev(x_ptr0))
                                     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b_vec1 = x_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(x_ptr1))
                                                  : gguf_cuda::LoadU4Dev(x_ptr1))
                                     : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (valid_rows[m]) {
            uint4 e0, e1, o0, o1;
            if constexpr (kGateUpType == kGgmlTypeNVFP4) {
              gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(gate_ptrs[m] + pair_idx * kPairBytes, t, e0, e1);
              gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(up_ptrs[m] + pair_idx * kPairBytes, t, o0, o1);
            } else {
              gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(gate_ptrs[m] + pair_idx * kPairBytes, t, e0, e1);
              gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(up_ptrs[m] + pair_idx * kPairBytes, t, o0, o1);
            }
            gguf_cuda::MmaBf16(acc[m], e0.x, o0.x, e0.y, o0.y, b_vec0.x, b_vec0.y);
            gguf_cuda::MmaBf16(acc[m], e0.z, o0.z, e0.w, o0.w, b_vec0.z, b_vec0.w);
            gguf_cuda::MmaBf16(acc[m], e1.x, o1.x, e1.y, o1.y, b_vec1.x, b_vec1.y);
            gguf_cuda::MmaBf16(acc[m], e1.z, o1.z, e1.w, o1.w, b_vec1.z, b_vec1.w);
          }
        }
      }
    } else {
      const int num_sb32 = p.hidden_size >> 5;
      for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
        const uint4 b_vec = x_valid ? gguf_cuda::LoadU4Dev(x_row + sb32_idx * 32 + t * 8) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (valid_rows[m]) {
            float g_vals[8], u_vals[8];
            gguf_cuda::DecodeGgufSubBlock8Tpl<kGateUpType>(gate_ptrs[m], p.gate_type, sb32_idx, t, g_vals);
            gguf_cuda::DecodeGgufSubBlock8Tpl<kGateUpType>(up_ptrs[m], p.up_type, sb32_idx, t, u_vals);
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
            gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
            gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
          }
        }
      }
    }
  } else if constexpr ((kGateUpType == kGgmlTypeIQ3_XXS || kGateUpType == kGgmlTypeIQ2_S ||
                        kGateUpType == kGgmlTypeIQ4_XS || kGateUpType == kGgmlTypeQ4_K ||
                        kGateUpType == kGgmlTypeQ5_K)) {
    if ((p.hidden_size & 127) == 0 &&
        (reinterpret_cast<uintptr_t>(exp_gate_base) & 1u) == 0 &&
        (reinterpret_cast<uintptr_t>(exp_up_base) & 1u) == 0 &&
        (p.gate_row_bytes & 1) == 0 && (p.up_row_bytes & 1) == 0) {
      const int num_halves = p.hidden_size >> 7;
      const int full_halves = (num_halves / KW) * KW;
      for (int half_idx = warp; half_idx < full_halves; half_idx += KW) {
        const int sb256 = half_idx >> 1;
        const int ip = half_idx & 1;
        uint4 b_vecs[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const __nv_bfloat16* x_ptr = x_row + half_idx * 128 + q * 32 + t * 8;
          b_vecs[q] = x_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(x_ptr))
                                           : gguf_cuda::LoadU4Dev(x_ptr))
                              : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (valid_rows[m]) {
            if constexpr (kGateUpType == kGgmlTypeIQ3_XXS) {
              const uint32_t* s_lut32 = reinterpret_cast<const uint32_t*>(s_lut);
              const uint8_t* g_blk = gate_ptrs[m] + static_cast<int64_t>(sb256) * 98;
              const uint8_t* u_blk = up_ptrs[m] + static_cast<int64_t>(sb256) * 98;
              const float dg = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk))) * 0.5f;
              const float du = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk))) * 0.5f;
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int ib = ip * 4 + q;
                const auto* ag16 = reinterpret_cast<const uint16_t*>(g_blk + 66 + 4 * ib);
                const auto* au16 = reinterpret_cast<const uint16_t*>(u_blk + 66 + 4 * ib);
                const uint32_t aux_g = static_cast<uint32_t>(__ldg(ag16)) | (static_cast<uint32_t>(__ldg(ag16 + 1)) << 16);
                const uint32_t aux_u = static_cast<uint32_t>(__ldg(au16)) | (static_cast<uint32_t>(__ldg(au16 + 1)) << 16);
                const float dbg = dg * (0.5f + gguf_cuda::SmallUIntToFloatDev(aux_g >> 28));
                const float dbu = du * (0.5f + gguf_cuda::SmallUIntToFloatDev(aux_u >> 28));
                const uint8_t sg = gguf_cuda::Iq2xsSignsDev(aux_g >> (7 * t));
                const uint8_t su = gguf_cuda::Iq2xsSignsDev(aux_u >> (7 * t));
                const uint16_t q2_g = __ldg(reinterpret_cast<const uint16_t*>(g_blk + 2 + 8 * ib + 2 * t));
                const uint16_t q2_u = __ldg(reinterpret_cast<const uint16_t*>(u_blk + 2 + 8 * ib + 2 * t));
                const uint32_t g1 = s_lut32[(q2_g & 0xFFu) * 4 + t];
                const uint32_t g2 = s_lut32[(q2_g >> 8) * 4 + t];
                const uint32_t u1 = s_lut32[(q2_u & 0xFFu) * 4 + t];
                const uint32_t u2 = s_lut32[(q2_u >> 8) * 4 + t];
                float g_vals[8], u_vals[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  g_vals[j] = ((sg & (1u << j)) ? -dbg : dbg) * gguf_cuda::U8ByteToFloatDev(g1, j);
                  g_vals[j + 4] = ((sg & (1u << (j + 4))) ? -dbg : dbg) * gguf_cuda::U8ByteToFloatDev(g2, j);
                  u_vals[j] = ((su & (1u << j)) ? -dbu : dbu) * gguf_cuda::U8ByteToFloatDev(u1, j);
                  u_vals[j + 4] = ((su & (1u << (j + 4))) ? -dbu : dbu) * gguf_cuda::U8ByteToFloatDev(u2, j);
                }
                const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
                const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
                gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[q].x, b_vecs[q].y);
                gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[q].z, b_vecs[q].w);
              }
            } else if constexpr (kGateUpType == kGgmlTypeIQ4_XS) {
              const uint8_t* g_blk = gate_ptrs[m] + static_cast<int64_t>(sb256) * 136;
              const uint8_t* u_blk = up_ptrs[m] + static_cast<int64_t>(sb256) * 136;
              const float dg = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk)));
              const float du = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk)));
              const uint16_t g_sh = __ldg(reinterpret_cast<const uint16_t*>(g_blk + 2));
              const uint16_t u_sh = __ldg(reinterpret_cast<const uint16_t*>(u_blk + 2));
              const uint16_t g_sl2 = __ldg(reinterpret_cast<const uint16_t*>(g_blk + 4 + 2 * ip));
              const uint16_t u_sl2 = __ldg(reinterpret_cast<const uint16_t*>(u_blk + 4 + 2 * ip));
              const int shift = (t >> 1) * 4;
              const int off = (t & 1) * 8;
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int ib = ip * 4 + q;
                const int g_ls = static_cast<int>(((g_sl2 >> (4 * q)) & 0xFu) | (((g_sh >> (2 * ib)) & 3u) << 4)) - 32;
                const int u_ls = static_cast<int>(((u_sl2 >> (4 * q)) & 0xFu) | (((u_sh >> (2 * ib)) & 3u) << 4)) - 32;
                const uint32_t gq0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 8 + ib * 16 + off);
                const uint32_t gq1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 12 + ib * 16 + off);
                const uint32_t uq0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 8 + ib * 16 + off);
                const uint32_t uq1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 12 + ib * 16 + off);
                const uint4 e_vec = gguf_cuda::PackIq4NlWordsToBf16x2(gq0, gq1, shift, dg * static_cast<float>(g_ls));
                const uint4 o_vec = gguf_cuda::PackIq4NlWordsToBf16x2(uq0, uq1, shift, du * static_cast<float>(u_ls));
                gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[q].x, b_vecs[q].y);
                gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[q].z, b_vecs[q].w);
              }
            } else if constexpr (kGateUpType == kGgmlTypeQ4_K) {
              const uint8_t* g_blk = gate_ptrs[m] + static_cast<int64_t>(sb256) * 144;
              const uint8_t* u_blk = up_ptrs[m] + static_cast<int64_t>(sb256) * 144;
              const float dg_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk)));
              const float dg_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk + 2)));
              const float du_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk)));
              const float du_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk + 2)));
              const int off = t * 8;
#pragma unroll
              for (int qp = 0; qp < 2; ++qp) {
                const int ib0 = ip * 4 + qp * 2;
                const uint32_t gq0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 16 + (ib0 >> 1) * 32 + off);
                const uint32_t gq1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 20 + (ib0 >> 1) * 32 + off);
                const uint32_t uq0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 16 + (ib0 >> 1) * 32 + off);
                const uint32_t uq1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 20 + (ib0 >> 1) * 32 + off);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                  uint8_t g_sc, g_mn, u_sc, u_mn;
                  gguf_cuda::GetScaleMinK4Dev(ib0 + s, g_blk + 4, g_sc, g_mn);
                  gguf_cuda::GetScaleMinK4Dev(ib0 + s, u_blk + 4, u_sc, u_mn);
                  const float gd = dg_all * static_cast<float>(g_sc);
                  const float gm = dg_min * static_cast<float>(g_mn);
                  const float ud = du_all * static_cast<float>(u_sc);
                  const float um = du_min * static_cast<float>(u_mn);
                  const int shift = s * 4;
                  float g_vals[8], u_vals[8];
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    g_vals[j] = gd * static_cast<float>((gq0 >> (8 * j + shift)) & 0xFu) - gm;
                    g_vals[j + 4] = gd * static_cast<float>((gq1 >> (8 * j + shift)) & 0xFu) - gm;
                    u_vals[j] = ud * static_cast<float>((uq0 >> (8 * j + shift)) & 0xFu) - um;
                    u_vals[j + 4] = ud * static_cast<float>((uq1 >> (8 * j + shift)) & 0xFu) - um;
                  }
                  const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
                  const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
                  gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y,
                                     b_vecs[qp * 2 + s].x, b_vecs[qp * 2 + s].y);
                  gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w,
                                     b_vecs[qp * 2 + s].z, b_vecs[qp * 2 + s].w);
                }
              }
            } else if constexpr (kGateUpType == kGgmlTypeQ5_K) {
              const uint8_t* g_blk = gate_ptrs[m] + static_cast<int64_t>(sb256) * 176;
              const uint8_t* u_blk = up_ptrs[m] + static_cast<int64_t>(sb256) * 176;
              const float dg_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk)));
              const float dg_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk + 2)));
              const float du_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk)));
              const float du_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk + 2)));
              const int off = t * 8;
              const uint32_t gqh0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 16 + off);
              const uint32_t gqh1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 20 + off);
              const uint32_t uqh0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 16 + off);
              const uint32_t uqh1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 20 + off);
#pragma unroll
              for (int qp = 0; qp < 2; ++qp) {
                const int ib0 = ip * 4 + qp * 2;
                const uint32_t gql0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 48 + (ib0 >> 1) * 32 + off);
                const uint32_t gql1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 52 + (ib0 >> 1) * 32 + off);
                const uint32_t uql0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 48 + (ib0 >> 1) * 32 + off);
                const uint32_t uql1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 52 + (ib0 >> 1) * 32 + off);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                  const int ib = ib0 + s;
                  uint8_t g_sc, g_mn, u_sc, u_mn;
                  gguf_cuda::GetScaleMinK4Dev(ib, g_blk + 4, g_sc, g_mn);
                  gguf_cuda::GetScaleMinK4Dev(ib, u_blk + 4, u_sc, u_mn);
                  const float gd = dg_all * static_cast<float>(g_sc);
                  const float gm = dg_min * static_cast<float>(g_mn);
                  const float ud = du_all * static_cast<float>(u_sc);
                  const float um = du_min * static_cast<float>(u_mn);
                  const int shift = s * 4;
                  float g_vals[8], u_vals[8];
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    const uint32_t gq0 = ((gql0 >> (8 * j + shift)) & 0xFu) | (((gqh0 >> (8 * j + ib)) & 1u) << 4);
                    const uint32_t gq1 = ((gql1 >> (8 * j + shift)) & 0xFu) | (((gqh1 >> (8 * j + ib)) & 1u) << 4);
                    const uint32_t uq0 = ((uql0 >> (8 * j + shift)) & 0xFu) | (((uqh0 >> (8 * j + ib)) & 1u) << 4);
                    const uint32_t uq1 = ((uql1 >> (8 * j + shift)) & 0xFu) | (((uqh1 >> (8 * j + ib)) & 1u) << 4);
                    g_vals[j] = gd * static_cast<float>(gq0) - gm;
                    g_vals[j + 4] = gd * static_cast<float>(gq1) - gm;
                    u_vals[j] = ud * static_cast<float>(uq0) - um;
                    u_vals[j + 4] = ud * static_cast<float>(uq1) - um;
                  }
                  const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
                  const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
                  gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y,
                                     b_vecs[qp * 2 + s].x, b_vecs[qp * 2 + s].y);
                  gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w,
                                     b_vecs[qp * 2 + s].z, b_vecs[qp * 2 + s].w);
                }
              }
            } else {
              const uint8_t* g_blk = gate_ptrs[m] + static_cast<int64_t>(sb256) * 82;
              const uint8_t* u_blk = up_ptrs[m] + static_cast<int64_t>(sb256) * 82;
              const float dg = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk))) * 0.25f;
              const float du = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk))) * 0.25f;
              const auto* g_sc16 = reinterpret_cast<const uint16_t*>(g_blk + 74 + 4 * ip);
              const auto* u_sc16 = reinterpret_cast<const uint16_t*>(u_blk + 74 + 4 * ip);
              const auto* g_qh16 = reinterpret_cast<const uint16_t*>(g_blk + 66 + 4 * ip);
              const auto* u_qh16 = reinterpret_cast<const uint16_t*>(u_blk + 66 + 4 * ip);
              const uint32_t g_sc4 = static_cast<uint32_t>(__ldg(g_sc16)) | (static_cast<uint32_t>(__ldg(g_sc16 + 1)) << 16);
              const uint32_t u_sc4 = static_cast<uint32_t>(__ldg(u_sc16)) | (static_cast<uint32_t>(__ldg(u_sc16 + 1)) << 16);
              const uint32_t g_qh4 = static_cast<uint32_t>(__ldg(g_qh16)) | (static_cast<uint32_t>(__ldg(g_qh16 + 1)) << 16);
              const uint32_t u_qh4 = static_cast<uint32_t>(__ldg(u_qh16)) | (static_cast<uint32_t>(__ldg(u_qh16 + 1)) << 16);
              const int sc_nibble_shift = 4 * (t >> 1);
              const int qh_shift_l = 8 - 2 * t;
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int ib = ip * 4 + q;
                const uint8_t g_sc = static_cast<uint8_t>((g_sc4 >> (8 * q)) & 0xFFu);
                const uint8_t u_sc = static_cast<uint8_t>((u_sc4 >> (8 * q)) & 0xFFu);
                const uint8_t g_qh = static_cast<uint8_t>((g_qh4 >> (8 * q)) & 0xFFu);
                const uint8_t u_qh = static_cast<uint8_t>((u_qh4 >> (8 * q)) & 0xFFu);
                const float dbg = dg * (0.5f + gguf_cuda::SmallUIntToFloatDev((g_sc >> sc_nibble_shift) & 0xFu));
                const float dbu = du * (0.5f + gguf_cuda::SmallUIntToFloatDev((u_sc >> sc_nibble_shift) & 0xFu));
                const int g_idx = static_cast<int>(__ldg(g_blk + 2 + 4 * ib + t)) | ((static_cast<int>(g_qh) << qh_shift_l) & 0x300);
                const int u_idx = static_cast<int>(__ldg(u_blk + 2 + 4 * ib + t)) | ((static_cast<int>(u_qh) << qh_shift_l) & 0x300);
                const uint64_t gg64 = s_lut[g_idx];
                const uint64_t ug64 = s_lut[u_idx];
                const uint8_t sg = __ldg(g_blk + 34 + 4 * ib + t);
                const uint8_t su = __ldg(u_blk + 34 + 4 * ib + t);
                float g_vals[8], u_vals[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  g_vals[j] = ((sg & (1u << j)) ? -dbg : dbg) *
                              gguf_cuda::U8ByteToFloatDev(static_cast<uint32_t>(gg64 >> (32 * (j >> 2))), j & 3);
                  u_vals[j] = ((su & (1u << j)) ? -dbu : dbu) *
                              gguf_cuda::U8ByteToFloatDev(static_cast<uint32_t>(ug64 >> (32 * (j >> 2))), j & 3);
                }
                const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
                const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
                gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[q].x, b_vecs[q].y);
                gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[q].z, b_vecs[q].w);
              }
            }
          }
        }
      }
      for (int sb32_idx = (full_halves << 2) + warp; sb32_idx < (p.hidden_size >> 5); sb32_idx += KW) {
        const uint4 b_vec = x_valid
                                ? gguf_cuda::LoadU4Dev(x_row + sb32_idx * 32 + t * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (valid_rows[m]) {
            float g_vals[8];
            float u_vals[8];
            gguf_cuda::DecodeGgufSubBlock8Tpl<kGateUpType>(gate_ptrs[m], p.gate_type, sb32_idx, t, g_vals);
            gguf_cuda::DecodeGgufSubBlock8Tpl<kGateUpType>(up_ptrs[m], p.up_type, sb32_idx, t, u_vals);
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
            gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
            gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
          }
        }
      }
    } else {
      const int num_sb32 = p.hidden_size >> 5;
      for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
        const uint4 b_vec = x_valid
                                ? gguf_cuda::LoadU4Dev(x_row + sb32_idx * 32 + t * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (valid_rows[m]) {
            float g_vals[8];
            float u_vals[8];
            gguf_cuda::DecodeGgufSubBlock8Tpl<kGateUpType>(gate_ptrs[m], p.gate_type, sb32_idx, t, g_vals);
            gguf_cuda::DecodeGgufSubBlock8Tpl<kGateUpType>(up_ptrs[m], p.up_type, sb32_idx, t, u_vals);
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
            gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
            gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
          }
        }
      }
    }
  } else {
    const int num_sb32 = p.hidden_size >> 5;
    for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
      const uint4 b_vec = x_valid
                              ? gguf_cuda::LoadU4Dev(x_row + sb32_idx * 32 + t * 8)
                              : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (valid_rows[m]) {
          float g_vals[8];
          float u_vals[8];
          gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kGateUpType>(
              gate_ptrs[m], p.gate_type, sb32_idx, t, s_lut, g_vals);
          gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kGateUpType>(
              up_ptrs[m], p.up_type, sb32_idx, t, s_lut, u_vals);
          const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
          const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
          gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
          gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MT; ++m) {
    s_red[warp][m * 16 + g][2 * t + 0] = acc[m][0];
    s_red[warp][m * 16 + g][2 * t + 1] = acc[m][1];
    s_red[warp][m * 16 + g + 8][2 * t + 0] = acc[m][2];
    s_red[warp][m * 16 + g + 8][2 * t + 1] = acc[m][3];
  }
  __syncthreads();

  for (int idx = tid; idx < MT * 8 * 8; idx += kThreads) {
    const int col = idx / (MT * 8);
    const int ch = idx - col * (MT * 8);
    const int j_out = cta_ch_base + ch;
    if (col < count && j_out < p.inter_size) {
      const int m = ch >> 3;
      const int g_ch = ch & 7;
      float g_raw = 0.0f;
      float u_raw = 0.0f;
#pragma unroll
      for (int w = 0; w < KW; ++w) {
        g_raw += s_red[w][m * 16 + g_ch][col];
        u_raw += s_red[w][m * 16 + g_ch + 8][col];
      }
      fc1_out[static_cast<int64_t>(s_routes[col]) * p.inter_size + j_out] =
          EvalMoEPackedFc1Activation<__nv_bfloat16>(g_raw, u_raw, expert, p);
    }
  }
}

__device__ __forceinline__ uint32_t PipePackBf16x2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Applies sign bits 2j and 2j+1 of s to the BF16 pair w (values 2j, 2j+1). The product moves bit 2j to bit 15 and bit
// 2j+1 to bit 31 without carries into them (s < 256). Round-to-nearest is sign-symmetric, so this equals rounding the
// signed products, as the WarpKSplit decode does.
template <int j>
__device__ __forceinline__ uint32_t PipeSignPairBf16(uint32_t w, uint32_t s) {
  constexpr uint32_t kMul = (1u << (15 - 2 * j)) + (1u << (30 - 2 * j));
  return w ^ ((s * kMul) & 0x80008000u);
}

__device__ __forceinline__ uint32_t PipePrmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

// 0.5f + SmallUIntToFloatDev(n) for n < 16: 2^23 + n - (2^23 - 0.5) is n + 0.5 exactly.
__device__ __forceinline__ float PipeHalfPlusNibble(uint32_t n) {
  return __uint_as_float(0x4B000000u | n) - 8388607.5f;
}

// Signed BF16 values RN(d * b) of the 8 grid bytes b of (g1, g2). For finite d, fma(d, 2^23 + b, -d * 2^23) has an
// exact product and an exact addend (d * 2^23 only scales d), so its single rounding gives RN(d * b). Non-finite d
// falls back to direct multiplication so +/-inf scales produce signed infinities rather than inf - inf = NaN.
__device__ __forceinline__ uint4 PipeIq3GridBf16(uint32_t g1, uint32_t g2, float d, uint32_t s) {
  float v[8];
  if (isfinite(d)) {
    const float neg_d_2p23 = d * -8388608.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = fmaf(d, __uint_as_float(__byte_perm(g1, 0x4B000000u, 0x7540u | j)), neg_d_2p23);
      v[j + 4] = fmaf(d, __uint_as_float(__byte_perm(g2, 0x4B000000u, 0x7540u | j)), neg_d_2p23);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = d * gguf_cuda::U8ByteToFloatDev(g1, j);
      v[j + 4] = d * gguf_cuda::U8ByteToFloatDev(g2, j);
    }
  }
  uint4 r;
  r.x = PipeSignPairBf16<0>(PipePackBf16x2(v[0], v[1]), s);
  r.y = PipeSignPairBf16<1>(PipePackBf16x2(v[2], v[3]), s);
  r.z = PipeSignPairBf16<2>(PipePackBf16x2(v[4], v[5]), s);
  r.w = PipeSignPairBf16<3>(PipePackBf16x2(v[6], v[7]), s);
  return r;
}

// IQ2_S grid bytes are 8, 25 or 43. Entry e holds, for value pair j of grid entry e, the prmt selector (bits 16j..16j+15)
// that picks the BF16 halves of {d*8, d*25 | d*43, d*43} for the pair's two grid bytes.
__device__ __forceinline__ uint64_t PipeIq2sSelectors(uint64_t grid) {
  uint64_t sel = 0;
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const uint32_t b = static_cast<uint32_t>(grid >> (8 * v)) & 0xFFu;
    const uint32_t c = b == 8u ? 0u : (b == 25u ? 1u : 2u);
    sel |= static_cast<uint64_t>((2u * c) | ((2u * c + 1u) << 4)) << (8 * v);
  }
  return sel;
}

__device__ __forceinline__ uint4 PipeIq2sGridBf16(uint64_t sel, float d, uint32_t s) {
  const uint32_t a = PipePackBf16x2(d * 8.0f, d * 25.0f);
  const float p43 = d * 43.0f;
  const uint32_t b = PipePackBf16x2(p43, p43);
  const uint32_t lo = static_cast<uint32_t>(sel);
  const uint32_t hi = static_cast<uint32_t>(sel >> 32);
  uint4 r;
  r.x = PipeSignPairBf16<0>(PipePrmt(a, b, lo), s);
  r.y = PipeSignPairBf16<1>(PipePrmt(a, b, lo >> 16), s);
  r.z = PipeSignPairBf16<2>(PipePrmt(a, b, hi), s);
  r.w = PipeSignPairBf16<3>(PipePrmt(a, b, hi >> 16), s);
  return r;
}

__device__ __forceinline__ uint4 PipeIq4NlWordsBf16(uint32_t q0, uint32_t q1, int shift, float d, const float* s_kv) {
  float out[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[j] = d * s_kv[(q0 >> (8 * j + shift)) & 0xFu];
    out[j + 4] = d * s_kv[(q1 >> (8 * j + shift)) & 0xFu];
  }
  return gguf_cuda::PackFloat8ToBf16x2(out);
}

__device__ __forceinline__ void LdgIq4NlPair(const uint8_t* pair_ptr, int t, const float* s_kv, uint4& out0,
                                             uint4& out1) {
  const auto* p32 = reinterpret_cast<const uint32_t*>(pair_ptr);
  const int shift = (t >> 1) * 4;
  const int off = (t & 1) * 2;
  const uint32_t w0 = __ldg(p32);
  const float d0 = gguf_cuda::Fp16ToFloatDev(static_cast<uint16_t>(w0 & 0xFFFFu));
  const uint32_t a0 = (off == 0) ? w0 : __ldg(p32 + 2);
  const uint32_t b0 = __ldg(p32 + off + 1);
  const uint32_t c0 = __ldg(p32 + off + 2);
  out0 = PipeIq4NlWordsBf16(__funnelshift_r(a0, b0, 16), __funnelshift_r(b0, c0, 16), shift, d0, s_kv);
  const float d1 = gguf_cuda::Fp16ToFloatDev(static_cast<uint16_t>(__ldg(p32 + 4) >> 16));
  out1 = PipeIq4NlWordsBf16(__ldg(p32 + 5 + off), __ldg(p32 + 6 + off), shift, d1, s_kv);
}

// Tensor-Core BF16 FC1 + SwiGLU kernel (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32).
// Each warp (32 threads) computes 8 inter_size channels (8 gate rows + 8 up rows = 16 weight rows)
// across up to kMaxSubTiles * 8 routes (8 routes in decode, 32 routes in prefill).
// 8 warps per CTA = 64 inter_size channels per CTA.
template <int kMaxSubTiles, int kGateUpType>
__global__ __launch_bounds__((kMaxSubTiles == 1) ? 128 : 256) void MoEPackedFc1SwiGLUBf16TcKernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ gate_weights,
    const uint8_t* __restrict__ up_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc1_out,
    bool fast_prefill = true) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  (void)input;
  (void)gate_weights;
  (void)up_weights;
  (void)sorted_routes;
  (void)tiles;
  (void)d_num_tiles;
  (void)p;
  (void)fc1_out;
  (void)fast_prefill;
#else
  int ch_blk = static_cast<int>(blockIdx.x);
  int tile_idx = static_cast<int>(blockIdx.y);
  if constexpr (kMaxSubTiles > 1) {
    if ((gridDim.y & 3u) == 0u && gridDim.y >= 16u) {
      const uint32_t cta_lin = blockIdx.y * gridDim.x + blockIdx.x;
      const uint32_t span = gridDim.x * 4u;
      const uint32_t tgrp = cta_lin / span;
      const uint32_t rem = cta_lin - tgrp * span;
      ch_blk = static_cast<int>(rem >> 2);
      tile_idx = static_cast<int>((tgrp << 2) + (rem & 3u));
    }
  }
  if (tile_idx >= __ldg(d_num_tiles)) return;

  constexpr int kWarps = (kMaxSubTiles == 1) ? 4 : 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunkK = (kMaxSubTiles > 4) ? 256 : 512;
  constexpr int kChunkU4 = kChunkK / 8;         // 32 or 64
  constexpr int kRowStrideU4 = kChunkU4 + 4;    // 36 or 68 (bank-conflict-free for LDS.128)
  constexpr int kMaxRoutes = kMaxSubTiles * 8;  // 8, 32, or 64
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int kLutU64Count = (kGateUpType == kGgmlTypeIQ2_S || kGateUpType == kGgmlTypeIQ1_S)
                                   ? 1024
                                   : ((kGateUpType == kGgmlTypeIQ2_XS)
                                          ? 512
                                          : ((kGateUpType == kGgmlTypeIQ2_XXS || kGateUpType == kGgmlTypeIQ3_S)
                                                 ? 256
                                                 : ((kGateUpType == kGgmlTypeIQ3_XXS) ? (128 + 512) : 1)));

  __shared__ uint4 s_x_u4[kMaxRoutes * kRowStrideU4];
  __shared__ uint64_t s_lut[kLutU64Count];
  __shared__ int s_routes[kMaxRoutes];
  __shared__ int s_token_rows[kMaxRoutes];

  const MoEPackedTile tile = tiles[tile_idx];
  const int count = tile.count;
  const int expert = tile.expert;
  const int num_subtiles = (count + 7) >> 3;
  const int padded_routes = num_subtiles * 8;

  const uint8_t* exp_gate_base = ResidentWeight<&MoEPackedSlotWeights::gate>(
      p, gate_weights, expert, GateExpStrideBytes(p));
  const uint8_t* exp_up_base = ResidentWeight<&MoEPackedSlotWeights::up>(
      p, up_weights, expert, UpExpStrideBytes(p));
  const bool aligned_gate_up_rows =
      (((reinterpret_cast<uintptr_t>(exp_gate_base) | reinterpret_cast<uintptr_t>(exp_up_base)) & 1u) == 0) &&
      (((p.gate_row_bytes | p.up_row_bytes) & 1) == 0);
  // A warp spans eight gate/up rows, so 4-byte row alignment must hold for all of them: a per-row test would split the
  // warp across the MMAs of different decode branches whenever the row stride is not a multiple of 4.
  const bool aligned4_gate_up_rows =
      (((reinterpret_cast<uintptr_t>(exp_gate_base) | reinterpret_cast<uintptr_t>(exp_up_base)) & 3u) == 0) &&
      (((p.gate_row_bytes | p.up_row_bytes) & 3) == 0);
  const bool fast_iq2s_all = fast_prefill && ((p.hidden_size & 127) == 0) && aligned_gate_up_rows;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kMaxRoutes) {
    const int r = (tid < count) ? __ldg(&sorted_routes[tile.start_route + tid]) : 0;
    s_routes[tid] = r;
    s_token_rows[tid] = r / p.k;
  }
  if constexpr (kGateUpType == kGgmlTypeIQ2_XXS) {
    for (int i = tid; i < 256; i += kThreads) {
      s_lut[i] = __ldg(iq2xxs_grid + i);
    }
  } else if constexpr (kGateUpType == kGgmlTypeIQ2_XS) {
    for (int i = tid; i < 512; i += kThreads) {
      s_lut[i] = __ldg(iq2xs_grid + i);
    }
  } else if constexpr (kGateUpType == kGgmlTypeIQ2_S) {
    if (fast_iq2s_all) {
      for (int i = tid; i < 1024; i += kThreads) {
        s_lut[i] = PipeIq2sSelectors(__ldg(iq2s_grid + i));
      }
    } else {
      for (int i = tid; i < 1024; i += kThreads) {
        s_lut[i] = __ldg(iq2s_grid + i);
      }
    }
  } else if constexpr (kGateUpType == kGgmlTypeIQ1_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 2048; i += kThreads) {
      s_lut32[i] = __ldg(gguf_cuda::iq1s_grid_gpu + i);
    }
  } else if constexpr (kGateUpType == kGgmlTypeIQ3_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 512; i += kThreads) {
      s_lut32[i] = __ldg(iq3s_grid + i);
    }
  } else if constexpr (kGateUpType == kGgmlTypeIQ3_XXS) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    uint32_t* s_lut32_rep = s_lut32 + 256;
    for (int i = tid; i < 256; i += kThreads) {
      const uint32_t v = __ldg(iq3xxs_grid + i);
      s_lut32[i] = v;
      s_lut32_rep[i * 4 + 0] = v;
      s_lut32_rep[i * 4 + 1] = v;
      s_lut32_rep[i * 4 + 2] = v;
      s_lut32_rep[i * 4 + 3] = v;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int j_out = (ch_blk * kWarps + warp) * 8 + g;
  const bool valid_row = (j_out < p.inter_size);

  const int64_t row_offset = static_cast<int64_t>(valid_row ? j_out : 0);
  const uint8_t* gate_row_ptr = exp_gate_base + row_offset * p.gate_row_bytes;
  const uint8_t* up_row_ptr = exp_up_base + row_offset * p.up_row_bytes;

  float acc[kMaxSubTiles][4];
#pragma unroll
  for (int st = 0; st < kMaxSubTiles; ++st) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[st][i] = 0.0f;
    }
  }

  const bool input_aligned = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0) && ((p.hidden_size & 7) == 0);
  for (int k_base = 0; k_base < p.hidden_size; k_base += kChunkK) {
    const int rem_k = p.hidden_size - k_base;
    const int actual_chunk_k = rem_k < kChunkK ? rem_k : kChunkK;
    const int actual_chunk_u4 = actual_chunk_k >> 3;
    const int total_u4 = padded_routes * actual_chunk_u4;

    if (actual_chunk_u4 == kChunkU4) {
      constexpr int kChunkShift = (kChunkU4 == 32) ? 5 : 6;
      constexpr int kChunkMask = kChunkU4 - 1;
      for (int idx = tid; idx < total_u4; idx += kThreads) {
        const int m = idx >> kChunkShift;
        const int u4_col = idx & kChunkMask;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (m < count) {
          const int token_row = s_token_rows[m];
          const __nv_bfloat16* src_ptr =
              input + static_cast<int64_t>(token_row) * p.hidden_size + k_base + (u4_col << 3);
          val = input_aligned ? __ldg(reinterpret_cast<const uint4*>(src_ptr)) : gguf_cuda::LoadU4Dev(src_ptr);
        }
        s_x_u4[m * kRowStrideU4 + u4_col] = val;
      }
    } else {
      for (int idx = tid; idx < total_u4; idx += kThreads) {
        const int m = idx / actual_chunk_u4;
        const int u4_col = idx - m * actual_chunk_u4;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (m < count) {
          const int token_row = s_token_rows[m];
          const __nv_bfloat16* src_ptr =
              input + static_cast<int64_t>(token_row) * p.hidden_size + k_base + (u4_col << 3);
          val = input_aligned ? __ldg(reinterpret_cast<const uint4*>(src_ptr)) : gguf_cuda::LoadU4Dev(src_ptr);
        }
        s_x_u4[m * kRowStrideU4 + u4_col] = val;
      }
    }
    __syncthreads();

    if (valid_row) {
      const int sb32_base = k_base >> 5;
      const int num_sb32 = actual_chunk_k >> 5;
      const bool can_fast_128 =
          (kGateUpType == kGgmlTypeIQ2_S)
              ? fast_iq2s_all
              : (fast_prefill && ((actual_chunk_k & 127) == 0) && aligned_gate_up_rows);
      if constexpr (kGateUpType == kGgmlTypeNVFP4) {
        if ((num_sb32 & 1) == 0 && (sb32_base & 1) == 0 &&
            (reinterpret_cast<uintptr_t>(gate_row_ptr) & 3u) == 0 &&
            (reinterpret_cast<uintptr_t>(up_row_ptr) & 3u) == 0) {
          const int pair_base = sb32_base >> 1;
          const int num_pairs = num_sb32 >> 1;
          for (int p_local = 0; p_local < num_pairs; ++p_local) {
            uint4 e0, e1, o0, o1;
            gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(gate_row_ptr + (pair_base + p_local) * 36, t, e0, e1);
            gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(up_row_ptr + (pair_base + p_local) * 36, t, o0, o1);
#pragma unroll
            for (int st = 0; st < kMaxSubTiles; ++st) {
              if (st < num_subtiles) {
                const uint4 b0 = s_x_u4[(st * 8 + g) * kRowStrideU4 + (2 * p_local) * 4 + t];
                const uint4 b1 = s_x_u4[(st * 8 + g) * kRowStrideU4 + (2 * p_local + 1) * 4 + t];
                gguf_cuda::MmaBf16(acc[st], e0.x, o0.x, e0.y, o0.y, b0.x, b0.y);
                gguf_cuda::MmaBf16(acc[st], e0.z, o0.z, e0.w, o0.w, b0.z, b0.w);
                gguf_cuda::MmaBf16(acc[st], e1.x, o1.x, e1.y, o1.y, b1.x, b1.y);
                gguf_cuda::MmaBf16(acc[st], e1.z, o1.z, e1.w, o1.w, b1.z, b1.w);
              }
            }
          }
        } else {
          for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
            const int sb32_idx = sb32_base + sb_local;
            float g_vals[8], u_vals[8];
            gguf_cuda::DecodeGgufSubBlock8Tpl<kGgmlTypeNVFP4>(gate_row_ptr, p.gate_type, sb32_idx, t, g_vals);
            gguf_cuda::DecodeGgufSubBlock8Tpl<kGgmlTypeNVFP4>(up_row_ptr, p.up_type, sb32_idx, t, u_vals);
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
#pragma unroll
            for (int st = 0; st < kMaxSubTiles; ++st) {
              if (st < num_subtiles) {
                const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
              }
            }
          }
        }
      } else if constexpr (kGateUpType == kGgmlTypeIQ3_XXS || kGateUpType == kGgmlTypeIQ4_XS ||
                           kGateUpType == kGgmlTypeIQ2_S || kGateUpType == kGgmlTypeQ4_K ||
                           kGateUpType == kGgmlTypeQ5_K) {
        if (can_fast_128) {
          const int num_halves = actual_chunk_k >> 7;
          const int half_base = k_base >> 7;
          for (int half_local = 0; half_local < num_halves; ++half_local) {
            const int half_idx = half_base + half_local;
            const int sb256 = half_idx >> 1;
            const int ip = half_idx & 1;
            if constexpr (kGateUpType == kGgmlTypeIQ3_XXS) {
              const uint32_t* s_lut32_rep = reinterpret_cast<const uint32_t*>(s_lut) + 256;
              const uint8_t* g_blk = gate_row_ptr + static_cast<int64_t>(sb256) * 98;
              const uint8_t* u_blk = up_row_ptr + static_cast<int64_t>(sb256) * 98;
              const float dg = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk))) * 0.5f;
              const float du = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk))) * 0.5f;
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int ib = ip * 4 + q;
                const auto* ag16 = reinterpret_cast<const uint16_t*>(g_blk + 66 + 4 * ib);
                const auto* au16 = reinterpret_cast<const uint16_t*>(u_blk + 66 + 4 * ib);
                const uint32_t aux_g = static_cast<uint32_t>(__ldg(ag16)) | (static_cast<uint32_t>(__ldg(ag16 + 1)) << 16);
                const uint32_t aux_u = static_cast<uint32_t>(__ldg(au16)) | (static_cast<uint32_t>(__ldg(au16 + 1)) << 16);
                const float dbg = dg * PipeHalfPlusNibble(aux_g >> 28);
                const float dbu = du * PipeHalfPlusNibble(aux_u >> 28);
                const uint16_t q2_g = __ldg(reinterpret_cast<const uint16_t*>(g_blk + 2 + 8 * ib + 2 * t));
                const uint16_t q2_u = __ldg(reinterpret_cast<const uint16_t*>(u_blk + 2 + 8 * ib + 2 * t));
                const uint4 e_vec = PipeIq3GridBf16(
                    s_lut32_rep[(q2_g & 0xFFu) * 4 + t], s_lut32_rep[(q2_g >> 8) * 4 + t], dbg,
                    gguf_cuda::Iq2xsSignsDev(aux_g >> (7 * t)));
                const uint4 o_vec = PipeIq3GridBf16(
                    s_lut32_rep[(q2_u & 0xFFu) * 4 + t], s_lut32_rep[(q2_u >> 8) * 4 + t], dbu,
                    gguf_cuda::Iq2xsSignsDev(aux_u >> (7 * t)));
                const int sb_local = half_local * 4 + q;
#pragma unroll
                for (int st = 0; st < kMaxSubTiles; ++st) {
                  if (st < num_subtiles) {
                    const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                    gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                    gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                  }
                }
              }
            } else if constexpr (kGateUpType == kGgmlTypeIQ4_XS) {
              const uint8_t* g_blk = gate_row_ptr + static_cast<int64_t>(sb256) * 136;
              const uint8_t* u_blk = up_row_ptr + static_cast<int64_t>(sb256) * 136;
              const float dg = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk)));
              const float du = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk)));
              const uint16_t g_sh = __ldg(reinterpret_cast<const uint16_t*>(g_blk + 2));
              const uint16_t u_sh = __ldg(reinterpret_cast<const uint16_t*>(u_blk + 2));
              const uint16_t g_sl2 = __ldg(reinterpret_cast<const uint16_t*>(g_blk + 4 + 2 * ip));
              const uint16_t u_sl2 = __ldg(reinterpret_cast<const uint16_t*>(u_blk + 4 + 2 * ip));
              const int shift = (t >> 1) * 4;
              const int off = (t & 1) * 8;
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int ib = ip * 4 + q;
                const int g_ls = static_cast<int>(((g_sl2 >> (4 * q)) & 0xFu) | (((g_sh >> (2 * ib)) & 3u) << 4)) - 32;
                const int u_ls = static_cast<int>(((u_sl2 >> (4 * q)) & 0xFu) | (((u_sh >> (2 * ib)) & 3u) << 4)) - 32;
                const uint32_t gq0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 8 + ib * 16 + off);
                const uint32_t gq1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 12 + ib * 16 + off);
                const uint32_t uq0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 8 + ib * 16 + off);
                const uint32_t uq1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 12 + ib * 16 + off);
                const uint4 e_vec = gguf_cuda::PackIq4NlWordsToBf16x2(gq0, gq1, shift, dg * static_cast<float>(g_ls));
                const uint4 o_vec = gguf_cuda::PackIq4NlWordsToBf16x2(uq0, uq1, shift, du * static_cast<float>(u_ls));
                const int sb_local = half_local * 4 + q;
#pragma unroll
                for (int st = 0; st < kMaxSubTiles; ++st) {
                  if (st < num_subtiles) {
                    const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                    gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                    gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                  }
                }
              }
            } else if constexpr (kGateUpType == kGgmlTypeQ4_K) {
              const uint8_t* g_blk = gate_row_ptr + static_cast<int64_t>(sb256) * 144;
              const uint8_t* u_blk = up_row_ptr + static_cast<int64_t>(sb256) * 144;
              const float dg_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk)));
              const float dg_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk + 2)));
              const float du_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk)));
              const float du_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk + 2)));
              const int off = t * 8;
#pragma unroll
              for (int qp = 0; qp < 2; ++qp) {
                const int ib0 = ip * 4 + qp * 2;
                const uint32_t gql0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 16 + (ib0 >> 1) * 32 + off);
                const uint32_t gql1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 20 + (ib0 >> 1) * 32 + off);
                const uint32_t uql0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 16 + (ib0 >> 1) * 32 + off);
                const uint32_t uql1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 20 + (ib0 >> 1) * 32 + off);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                  const int ib = ib0 + s;
                  uint8_t g_sc, g_mn, u_sc, u_mn;
                  gguf_cuda::GetScaleMinK4Dev(ib, g_blk + 4, g_sc, g_mn);
                  gguf_cuda::GetScaleMinK4Dev(ib, u_blk + 4, u_sc, u_mn);
                  const float gd = dg_all * static_cast<float>(g_sc);
                  const float gm = dg_min * static_cast<float>(g_mn);
                  const float ud = du_all * static_cast<float>(u_sc);
                  const float um = du_min * static_cast<float>(u_mn);
                  const int shift = s * 4;
                  float g_vals[8], u_vals[8];
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    g_vals[j] = gd * static_cast<float>((gql0 >> (8 * j + shift)) & 0xFu) - gm;
                    g_vals[j + 4] = gd * static_cast<float>((gql1 >> (8 * j + shift)) & 0xFu) - gm;
                    u_vals[j] = ud * static_cast<float>((uql0 >> (8 * j + shift)) & 0xFu) - um;
                    u_vals[j + 4] = ud * static_cast<float>((uql1 >> (8 * j + shift)) & 0xFu) - um;
                  }
                  const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
                  const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
                  const int sb_local = half_local * 4 + qp * 2 + s;
#pragma unroll
                  for (int st = 0; st < kMaxSubTiles; ++st) {
                    if (st < num_subtiles) {
                      const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                      gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                      gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                    }
                  }
                }
              }
            } else if constexpr (kGateUpType == kGgmlTypeQ5_K) {
              const uint8_t* g_blk = gate_row_ptr + static_cast<int64_t>(sb256) * 176;
              const uint8_t* u_blk = up_row_ptr + static_cast<int64_t>(sb256) * 176;
              const float dg_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk)));
              const float dg_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk + 2)));
              const float du_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk)));
              const float du_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk + 2)));
              const int off = t * 8;
              const uint32_t gqh0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 16 + off);
              const uint32_t gqh1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 20 + off);
              const uint32_t uqh0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 16 + off);
              const uint32_t uqh1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 20 + off);
#pragma unroll
              for (int qp = 0; qp < 2; ++qp) {
                const int ib0 = ip * 4 + qp * 2;
                const uint32_t gql0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 48 + (ib0 >> 1) * 32 + off);
                const uint32_t gql1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 52 + (ib0 >> 1) * 32 + off);
                const uint32_t uql0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 48 + (ib0 >> 1) * 32 + off);
                const uint32_t uql1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 52 + (ib0 >> 1) * 32 + off);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                  const int ib = ib0 + s;
                  uint8_t g_sc, g_mn, u_sc, u_mn;
                  gguf_cuda::GetScaleMinK4Dev(ib, g_blk + 4, g_sc, g_mn);
                  gguf_cuda::GetScaleMinK4Dev(ib, u_blk + 4, u_sc, u_mn);
                  const float gd = dg_all * static_cast<float>(g_sc);
                  const float gm = dg_min * static_cast<float>(g_mn);
                  const float ud = du_all * static_cast<float>(u_sc);
                  const float um = du_min * static_cast<float>(u_mn);
                  const int shift = s * 4;
                  float g_vals[8], u_vals[8];
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    const uint32_t gq0 = ((gql0 >> (8 * j + shift)) & 0xFu) | (((gqh0 >> (8 * j + ib)) & 1u) << 4);
                    const uint32_t gq1 = ((gql1 >> (8 * j + shift)) & 0xFu) | (((gqh1 >> (8 * j + ib)) & 1u) << 4);
                    const uint32_t uq0 = ((uql0 >> (8 * j + shift)) & 0xFu) | (((uqh0 >> (8 * j + ib)) & 1u) << 4);
                    const uint32_t uq1 = ((uql1 >> (8 * j + shift)) & 0xFu) | (((uqh1 >> (8 * j + ib)) & 1u) << 4);
                    g_vals[j] = gd * static_cast<float>(gq0) - gm;
                    g_vals[j + 4] = gd * static_cast<float>(gq1) - gm;
                    u_vals[j] = ud * static_cast<float>(uq0) - um;
                    u_vals[j + 4] = ud * static_cast<float>(uq1) - um;
                  }
                  const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
                  const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
                  const int sb_local = half_local * 4 + qp * 2 + s;
#pragma unroll
                  for (int st = 0; st < kMaxSubTiles; ++st) {
                    if (st < num_subtiles) {
                      const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                      gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                      gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                    }
                  }
                }
              }
            } else {
              const uint8_t* g_blk = gate_row_ptr + static_cast<int64_t>(sb256) * 82;
              const uint8_t* u_blk = up_row_ptr + static_cast<int64_t>(sb256) * 82;
              const float dg = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk))) * 0.25f;
              const float du = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk))) * 0.25f;
              const auto* g_sc16 = reinterpret_cast<const uint16_t*>(g_blk + 74 + 4 * ip);
              const auto* u_sc16 = reinterpret_cast<const uint16_t*>(u_blk + 74 + 4 * ip);
              const auto* g_qh16 = reinterpret_cast<const uint16_t*>(g_blk + 66 + 4 * ip);
              const auto* u_qh16 = reinterpret_cast<const uint16_t*>(u_blk + 66 + 4 * ip);
              const uint32_t g_sc4 = static_cast<uint32_t>(__ldg(g_sc16)) | (static_cast<uint32_t>(__ldg(g_sc16 + 1)) << 16);
              const uint32_t u_sc4 = static_cast<uint32_t>(__ldg(u_sc16)) | (static_cast<uint32_t>(__ldg(u_sc16 + 1)) << 16);
              const uint32_t g_qh4 = static_cast<uint32_t>(__ldg(g_qh16)) | (static_cast<uint32_t>(__ldg(g_qh16 + 1)) << 16);
              const uint32_t u_qh4 = static_cast<uint32_t>(__ldg(u_qh16)) | (static_cast<uint32_t>(__ldg(u_qh16 + 1)) << 16);
              const int sc_nibble_shift = 4 * (t >> 1);
              const int qh_shift_l = 8 - 2 * t;
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int ib = ip * 4 + q;
                const uint8_t g_sc = static_cast<uint8_t>((g_sc4 >> (8 * q)) & 0xFFu);
                const uint8_t u_sc = static_cast<uint8_t>((u_sc4 >> (8 * q)) & 0xFFu);
                const uint8_t g_qh = static_cast<uint8_t>((g_qh4 >> (8 * q)) & 0xFFu);
                const uint8_t u_qh = static_cast<uint8_t>((u_qh4 >> (8 * q)) & 0xFFu);
                const float dbg = dg * PipeHalfPlusNibble((g_sc >> sc_nibble_shift) & 0xFu);
                const float dbu = du * PipeHalfPlusNibble((u_sc >> sc_nibble_shift) & 0xFu);
                const int g_idx = static_cast<int>(__ldg(g_blk + 2 + 4 * ib + t)) | ((static_cast<int>(g_qh) << qh_shift_l) & 0x300);
                const int u_idx = static_cast<int>(__ldg(u_blk + 2 + 4 * ib + t)) | ((static_cast<int>(u_qh) << qh_shift_l) & 0x300);
                const uint4 e_vec = PipeIq2sGridBf16(s_lut[g_idx], dbg, __ldg(g_blk + 34 + 4 * ib + t));
                const uint4 o_vec = PipeIq2sGridBf16(s_lut[u_idx], dbu, __ldg(u_blk + 34 + 4 * ib + t));
                const int sb_local = half_local * 4 + q;
#pragma unroll
                for (int st = 0; st < kMaxSubTiles; ++st) {
                  if (st < num_subtiles) {
                    const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                    gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                    gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                  }
                }
              }
            }
          }
        } else {
          for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
            const int sb32_idx = sb32_base + sb_local;
            float g_vals[8];
            float u_vals[8];
            gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kGateUpType>(gate_row_ptr, p.gate_type, sb32_idx, t, s_lut, g_vals);
            gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kGateUpType>(up_row_ptr, p.up_type, sb32_idx, t, s_lut, u_vals);
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
#pragma unroll
            for (int st = 0; st < kMaxSubTiles; ++st) {
              if (st < num_subtiles) {
                const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
              }
            }
          }
        }
      } else if constexpr (kGateUpType == kGgmlTypeQ6_K) {
        if ((num_sb32 & 3) == 0 && ((sb32_base & 3) == 0)) {
          const int half_base = k_base >> 7;
          const int num_halves = actual_chunk_k >> 7;
          for (int h_loc = 0; h_loc < num_halves; ++h_loc) {
            if (aligned4_gate_up_rows) {
              gguf_cuda::Q6KHalf128Stage<true> sg, su;
              gguf_cuda::LoadQ6KHalf128Stage<true>(gate_row_ptr, half_base + h_loc, t, sg);
              gguf_cuda::LoadQ6KHalf128Stage<true>(up_row_ptr, half_base + h_loc, t, su);
#pragma unroll
              for (int qg = 0; qg < 4; ++qg) {
                const uint4 e_vec = gguf_cuda::DecodeQ6KHalf128GroupBf16x2<true>(sg, qg, t);
                const uint4 o_vec = gguf_cuda::DecodeQ6KHalf128GroupBf16x2<true>(su, qg, t);
                const int sb_local = h_loc * 4 + qg;
#pragma unroll
                for (int st = 0; st < kMaxSubTiles; ++st) {
                  if (st < num_subtiles) {
                    const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                    gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                    gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                  }
                }
              }
            } else {
              gguf_cuda::Q6KHalf128Stage<false> sg, su;
              gguf_cuda::LoadQ6KHalf128Stage<false>(gate_row_ptr, half_base + h_loc, t, sg);
              gguf_cuda::LoadQ6KHalf128Stage<false>(up_row_ptr, half_base + h_loc, t, su);
#pragma unroll
              for (int qg = 0; qg < 4; ++qg) {
                const uint4 e_vec = gguf_cuda::DecodeQ6KHalf128GroupBf16x2<false>(sg, qg, t);
                const uint4 o_vec = gguf_cuda::DecodeQ6KHalf128GroupBf16x2<false>(su, qg, t);
                const int sb_local = h_loc * 4 + qg;
#pragma unroll
                for (int st = 0; st < kMaxSubTiles; ++st) {
                  if (st < num_subtiles) {
                    const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                    gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                    gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                  }
                }
              }
            }
          }
        } else {
          for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
            const int sb32_idx = sb32_base + sb_local;
            float g_vals[8], u_vals[8];
            gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ6_K>(gate_row_ptr, sb32_idx, t, g_vals);
            gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ6_K>(up_row_ptr, sb32_idx, t, u_vals);
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
#pragma unroll
            for (int st = 0; st < kMaxSubTiles; ++st) {
              if (st < num_subtiles) {
                const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
              }
            }
          }
        }
      } else if constexpr (kGateUpType == kGgmlTypeQ8_0) {
        if ((num_sb32 & 1) == 0 && (sb32_base & 1) == 0 && aligned4_gate_up_rows) {
          const int pair_base = sb32_base >> 1;
          const int num_pairs = num_sb32 >> 1;
          for (int p_local = 0; p_local < num_pairs; ++p_local) {
            uint4 e0, e1, o0, o1;
            gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(gate_row_ptr + (pair_base + p_local) * 68, t, e0, e1);
            gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(up_row_ptr + (pair_base + p_local) * 68, t, o0, o1);
#pragma unroll
            for (int st = 0; st < kMaxSubTiles; ++st) {
              if (st < num_subtiles) {
                const uint4 b0 = s_x_u4[(st * 8 + g) * kRowStrideU4 + (2 * p_local) * 4 + t];
                const uint4 b1 = s_x_u4[(st * 8 + g) * kRowStrideU4 + (2 * p_local + 1) * 4 + t];
                gguf_cuda::MmaBf16(acc[st], e0.x, o0.x, e0.y, o0.y, b0.x, b0.y);
                gguf_cuda::MmaBf16(acc[st], e0.z, o0.z, e0.w, o0.w, b0.z, b0.w);
                gguf_cuda::MmaBf16(acc[st], e1.x, o1.x, e1.y, o1.y, b1.x, b1.y);
                gguf_cuda::MmaBf16(acc[st], e1.z, o1.z, e1.w, o1.w, b1.z, b1.w);
              }
            }
          }
        } else {
          for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
            const int sb32_idx = sb32_base + sb_local;
            float g_vals[8], u_vals[8];
            gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ8_0>(gate_row_ptr, sb32_idx, t, g_vals);
            gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ8_0>(up_row_ptr, sb32_idx, t, u_vals);
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
#pragma unroll
            for (int st = 0; st < kMaxSubTiles; ++st) {
              if (st < num_subtiles) {
                const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
              }
            }
          }
        }
      } else if constexpr (kGateUpType == kGgmlTypeQ4_K || kGateUpType == kGgmlTypeQ3_K || kGateUpType == kGgmlTypeIQ3_S) {
        if (can_fast_128) {
          const int num_halves = actual_chunk_k >> 7;
          const int half_base = k_base >> 7;
          for (int half_local = 0; half_local < num_halves; ++half_local) {
            const int half_idx = half_base + half_local;
            const int sb256 = half_idx >> 1;
            const int ip = half_idx & 1;
            if constexpr (kGateUpType == kGgmlTypeQ4_K) {
              const uint8_t* g_blk = gate_row_ptr + static_cast<int64_t>(sb256) * 144;
              const uint8_t* u_blk = up_row_ptr + static_cast<int64_t>(sb256) * 144;
              const float dg_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk)));
              const float dg_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk + 2)));
              const float du_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk)));
              const float du_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk + 2)));
              const int off = t * 8;
#pragma unroll
              for (int qp = 0; qp < 2; ++qp) {
                const int ib0 = ip * 4 + qp * 2;
                const uint32_t gql0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 16 + (ib0 >> 1) * 32 + off);
                const uint32_t gql1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 20 + (ib0 >> 1) * 32 + off);
                const uint32_t uql0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 16 + (ib0 >> 1) * 32 + off);
                const uint32_t uql1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 20 + (ib0 >> 1) * 32 + off);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                  const int ib = ib0 + s;
                  uint8_t g_sc, g_mn, u_sc, u_mn;
                  gguf_cuda::GetScaleMinK4Dev(ib, g_blk + 4, g_sc, g_mn);
                  gguf_cuda::GetScaleMinK4Dev(ib, u_blk + 4, u_sc, u_mn);
                  const float gd = dg_all * static_cast<float>(g_sc);
                  const float gm = dg_min * static_cast<float>(g_mn);
                  const float ud = du_all * static_cast<float>(u_sc);
                  const float um = du_min * static_cast<float>(u_mn);
                  const int shift = s * 4;
                  float g_vals[8], u_vals[8];
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    g_vals[j] = gd * static_cast<float>((gql0 >> (8 * j + shift)) & 0xFu) - gm;
                    g_vals[j + 4] = gd * static_cast<float>((gql1 >> (8 * j + shift)) & 0xFu) - gm;
                    u_vals[j] = ud * static_cast<float>((uql0 >> (8 * j + shift)) & 0xFu) - um;
                    u_vals[j + 4] = ud * static_cast<float>((uql1 >> (8 * j + shift)) & 0xFu) - um;
                  }
                  const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
                  const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
                  const int sb_local = half_local * 4 + qp * 2 + s;
#pragma unroll
                  for (int st = 0; st < kMaxSubTiles; ++st) {
                    if (st < num_subtiles) {
                      const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                      gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                      gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                    }
                  }
                }
              }
            } else if constexpr (kGateUpType == kGgmlTypeQ3_K) {
              const uint8_t* g_blk = gate_row_ptr + static_cast<int64_t>(sb256) * 110;
              const uint8_t* u_blk = up_row_ptr + static_cast<int64_t>(sb256) * 110;
              const float dg_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk + 108)));
              const float du_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk + 108)));
              const uint32_t ghm0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 8 * t);
              const uint32_t ghm1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 8 * t + 4);
              const uint32_t uhm0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 8 * t);
              const uint32_t uhm1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 8 * t + 4);
              const uint32_t gq0 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 32 + ip * 32 + 8 * t);
              const uint32_t gq1 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 32 + ip * 32 + 8 * t + 4);
              const uint32_t uq0 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 32 + ip * 32 + 8 * t);
              const uint32_t uq1 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 32 + ip * 32 + 8 * t + 4);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int ib = ip * 4 + q;
                const int is = 2 * ib + (t >> 1);
                const uint8_t* g_sc12 = g_blk + 96;
                const uint8_t* u_sc12 = u_blk + 96;
                const int gus_lo = (is < 8) ? (__ldg(g_sc12 + is) & 0xF) : (__ldg(g_sc12 + is - 8) >> 4);
                const int gus_hi = (__ldg(g_sc12 + 8 + (is & 3)) >> (2 * (is >> 2))) & 3;
                const int uus_lo = (is < 8) ? (__ldg(u_sc12 + is) & 0xF) : (__ldg(u_sc12 + is - 8) >> 4);
                const int uus_hi = (__ldg(u_sc12 + 8 + (is & 3)) >> (2 * (is >> 2))) & 3;
                const float gdl = dg_all * static_cast<float>((gus_lo | (gus_hi << 4)) - 32);
                const float udl = du_all * static_cast<float>((uus_lo | (uus_hi << 4)) - 32);
                const int shift = 2 * q;
                const uint32_t m_bit = 1u << ib;
                float g_vals[8], u_vals[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  g_vals[j] = gdl * static_cast<float>(static_cast<int>((gq0 >> (8 * j + shift)) & 3u) - (((ghm0 >> (8 * j)) & m_bit) ? 0 : 4));
                  g_vals[j + 4] = gdl * static_cast<float>(static_cast<int>((gq1 >> (8 * j + shift)) & 3u) - (((ghm1 >> (8 * j)) & m_bit) ? 0 : 4));
                  u_vals[j] = udl * static_cast<float>(static_cast<int>((uq0 >> (8 * j + shift)) & 3u) - (((uhm0 >> (8 * j)) & m_bit) ? 0 : 4));
                  u_vals[j + 4] = udl * static_cast<float>(static_cast<int>((uq1 >> (8 * j + shift)) & 3u) - (((uhm1 >> (8 * j)) & m_bit) ? 0 : 4));
                }
                const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
                const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
                const int sb_local = half_local * 4 + q;
#pragma unroll
                for (int st = 0; st < kMaxSubTiles; ++st) {
                  if (st < num_subtiles) {
                    const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                    gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                    gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                  }
                }
              }
            } else {
              const uint32_t* lut32 = reinterpret_cast<const uint32_t*>(s_lut);
              const uint8_t* g_blk = gate_row_ptr + static_cast<int64_t>(sb256) * 110;
              const uint8_t* u_blk = up_row_ptr + static_cast<int64_t>(sb256) * 110;
              const float dg = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(g_blk)));
              const float du = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(u_blk)));
              const uint16_t g_sc16 = __ldg(reinterpret_cast<const uint16_t*>(g_blk + 106 + 2 * ip));
              const uint16_t u_sc16 = __ldg(reinterpret_cast<const uint16_t*>(u_blk + 106 + 2 * ip));
              const uint32_t g_qh4 = gguf_cuda::ReadU32Unaligned2BDev(g_blk + 66 + 4 * ip);
              const uint32_t u_qh4 = gguf_cuda::ReadU32Unaligned2BDev(u_blk + 66 + 4 * ip);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int ib = ip * 4 + q;
                const float gdb = dg * static_cast<float>(1 + 2 * ((g_sc16 >> (4 * q)) & 0xF));
                const float udb = du * static_cast<float>(1 + 2 * ((u_sc16 >> (4 * q)) & 0xF));
                const int g_qhb = static_cast<int>((g_qh4 >> (8 * q)) & 0xFFu);
                const int u_qhb = static_cast<int>((u_qh4 >> (8 * q)) & 0xFFu);
                const uint16_t g_q2 = __ldg(reinterpret_cast<const uint16_t*>(g_blk + 2 + 8 * ib + 2 * t));
                const uint16_t u_q2 = __ldg(reinterpret_cast<const uint16_t*>(u_blk + 2 + 8 * ib + 2 * t));
                const uint32_t gg1 = lut32[static_cast<int>(g_q2 & 0xFFu) | ((g_qhb << (8 - 2 * t)) & 256)];
                const uint32_t gg2 = lut32[static_cast<int>(g_q2 >> 8) | ((g_qhb << (7 - 2 * t)) & 256)];
                const uint32_t ug1 = lut32[static_cast<int>(u_q2 & 0xFFu) | ((u_qhb << (8 - 2 * t)) & 256)];
                const uint32_t ug2 = lut32[static_cast<int>(u_q2 >> 8) | ((u_qhb << (7 - 2 * t)) & 256)];
                const uint8_t g_signs = __ldg(g_blk + 74 + 4 * ib + t);
                const uint8_t u_signs = __ldg(u_blk + 74 + 4 * ib + t);
                float g_vals[8], u_vals[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  g_vals[j] = ((g_signs & (1u << j)) ? -gdb : gdb) * static_cast<float>(static_cast<uint8_t>(gg1 >> (8 * j)));
                  g_vals[j + 4] = ((g_signs & (1u << (j + 4))) ? -gdb : gdb) * static_cast<float>(static_cast<uint8_t>(gg2 >> (8 * j)));
                  u_vals[j] = ((u_signs & (1u << j)) ? -udb : udb) * static_cast<float>(static_cast<uint8_t>(ug1 >> (8 * j)));
                  u_vals[j + 4] = ((u_signs & (1u << (j + 4))) ? -udb : udb) * static_cast<float>(static_cast<uint8_t>(ug2 >> (8 * j)));
                }
                const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
                const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
                const int sb_local = half_local * 4 + q;
#pragma unroll
                for (int st = 0; st < kMaxSubTiles; ++st) {
                  if (st < num_subtiles) {
                    const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                    gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                    gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                  }
                }
              }
            }
          }
        } else {
          for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
            const int sb32_idx = sb32_base + sb_local;
            float g_vals[8], u_vals[8];
            gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kGateUpType>(gate_row_ptr, p.gate_type, sb32_idx, t, s_lut, g_vals);
            gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kGateUpType>(up_row_ptr, p.up_type, sb32_idx, t, s_lut, u_vals);
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
#pragma unroll
            for (int st = 0; st < kMaxSubTiles; ++st) {
              if (st < num_subtiles) {
                const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
              }
            }
          }
        }
      } else {
        for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
          const int sb32_idx = sb32_base + sb_local;
          float g_vals[8];
          float u_vals[8];
          gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kGateUpType>(gate_row_ptr, p.gate_type, sb32_idx, t, s_lut, g_vals);
          gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kGateUpType>(up_row_ptr, p.up_type, sb32_idx, t, s_lut, u_vals);
          const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
          const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
#pragma unroll
          for (int st = 0; st < kMaxSubTiles; ++st) {
            if (st < num_subtiles) {
              const uint4 b_vec = s_x_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
              gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
              gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
            }
          }
        }
      }
    }
    if (k_base + kChunkK < p.hidden_size) {
      __syncthreads();
    }
  }

  if constexpr (kMaxSubTiles > 1) {
    // Stage BF16 SwiGLU outputs through the now-free s_x_u4 buffer so each route writes one full 128-byte cache line
    // (8 x uint4 = 64 BF16s) instead of scattered 16-byte writes across fc1_out.
    const int ch_base = ch_blk * (kWarps * 8);
    const bool coalesced_out = (ch_base + kWarps * 8 <= p.inter_size) && ((p.inter_size & 7) == 0) &&
                               ((reinterpret_cast<uintptr_t>(fc1_out) & 15u) == 0);
    if (coalesced_out) {
      __syncthreads();
      __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(s_x_u4);
      const int col_local = warp * 8 + g;
#pragma unroll
      for (int st = 0; st < kMaxSubTiles; ++st) {
        if (st < num_subtiles) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int m = st * 8 + 2 * t + h;
            if (m < count) {
              const float g_raw = (h == 0) ? acc[st][0] : acc[st][1];
              const float u_raw = (h == 0) ? acc[st][2] : acc[st][3];
              s_out[m * 64 + col_local] =
                  EvalMoEPackedFc1Activation<__nv_bfloat16>(g_raw, u_raw, expert, p);
            }
          }
        }
      }
      __syncthreads();
      const uint4* s_out_u4 = reinterpret_cast<const uint4*>(s_out);
      const int total_out_u4 = count * 8;
      for (int idx = tid; idx < total_out_u4; idx += kThreads) {
        const int m = idx >> 3;
        const int c_u4 = idx & 7;
        const int route = s_routes[m];
        reinterpret_cast<uint4*>(fc1_out + static_cast<int64_t>(route) * p.inter_size + ch_base)[c_u4] =
            s_out_u4[idx];
      }
      return;
    }
  }

  if (valid_row) {
#pragma unroll
    for (int st = 0; st < kMaxSubTiles; ++st) {
      if (st < num_subtiles) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = st * 8 + 2 * t + h;
          if (m < count) {
            const float g_raw = (h == 0) ? acc[st][0] : acc[st][1];
            const float u_raw = (h == 0) ? acc[st][2] : acc[st][3];
            const int route = s_routes[m];
            fc1_out[static_cast<int64_t>(route) * p.inter_size + j_out] =
                EvalMoEPackedFc1Activation<__nv_bfloat16>(g_raw, u_raw, expert, p);
          }
        }
      }
    }
  }
#endif
}

// Tensor-Core BF16 FC2 kernel (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32).
// Each warp (32 threads) computes 16 hidden_size channels across up to kMaxSubTiles * 8 routes.
// 4 warps per CTA (64 hidden_size channels) in decode (kMaxSubTiles == 1), 8 warps per CTA (128 channels) in prefill.
template <int kMaxSubTiles, int kDownType>
__global__ __launch_bounds__((kMaxSubTiles == 1) ? 128 : 256) void MoEPackedFc2Bf16TcKernel(
    const __nv_bfloat16* __restrict__ fc1_out,
    const uint8_t* __restrict__ down_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc2_out,
    const uint8_t* const* __restrict__ uva_down_ptrs = nullptr,
    bool fast_prefill = true) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  (void)fc1_out;
  (void)down_weights;
  (void)sorted_routes;
  (void)tiles;
  (void)d_num_tiles;
  (void)p;
  (void)fc2_out;
  (void)uva_down_ptrs;
  (void)fast_prefill;
#else
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= __ldg(d_num_tiles)) return;

  constexpr int kWarps = (kMaxSubTiles == 1) ? 4 : 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunkK = (kMaxSubTiles > 4) ? 256 : 640;
  constexpr int kChunkU4 = kChunkK / 8;         // 32 or 80
  constexpr int kRowStrideU4 = kChunkU4 + 4;    // 36 or 84 (bank-conflict-free for LDS.128)
  constexpr int kMaxRoutes = kMaxSubTiles * 8;  // 8, 32, or 64
  constexpr int kSmemActSize = (kMaxSubTiles == 1) ? 1 : (kMaxRoutes * kRowStrideU4);
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int kLutU64Count = (kMaxSubTiles != 1)
                                   ? 1
                                   : ((kDownType == kGgmlTypeIQ2_S)
                                          ? 1024
                                          : ((kDownType == kGgmlTypeIQ2_XS)
                                                 ? 512
                                                 : ((kDownType == kGgmlTypeIQ2_XXS)
                                                        ? 256
                                                        : ((kDownType == kGgmlTypeIQ3_XXS) ? 128 : 1))));

  __shared__ uint4 s_act_u4[kSmemActSize];
  __shared__ uint64_t s_lut[kLutU64Count];
  __shared__ float s_kv[16];
  __shared__ int s_routes[kMaxRoutes];

  const MoEPackedTile tile = tiles[tile_idx];
  const int count = tile.count;
  const int expert = tile.expert;
  const int num_subtiles = (count + 7) >> 3;
  const int padded_routes = num_subtiles * 8;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kMaxRoutes) {
    s_routes[tid] = (tid < count) ? __ldg(&sorted_routes[tile.start_route + tid]) : 0;
  }
  if constexpr (kDownType == kGgmlTypeIQ4_NL) {
    if (tid < 16) s_kv[tid] = static_cast<float>(kvalues_iq4nl[tid]);
  }
  if constexpr (kMaxSubTiles == 1) {
    if constexpr (kDownType == kGgmlTypeIQ2_XXS) {
      for (int i = tid; i < 256; i += kThreads) s_lut[i] = __ldg(iq2xxs_grid + i);
    } else if constexpr (kDownType == kGgmlTypeIQ2_XS) {
      for (int i = tid; i < 512; i += kThreads) s_lut[i] = __ldg(iq2xs_grid + i);
    } else if constexpr (kDownType == kGgmlTypeIQ2_S) {
      for (int i = tid; i < 1024; i += kThreads) s_lut[i] = __ldg(iq2s_grid + i);
    } else if constexpr (kDownType == kGgmlTypeIQ3_XXS) {
      uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
      for (int i = tid; i < 256; i += kThreads) s_lut32[i] = __ldg(iq3xxs_grid + i);
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int n_out_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * 16;
  const int r_lo = n_out_base + 2 * g;
  const int r_hi = r_lo + 1;
  const bool valid_lo = (r_lo < p.hidden_size);
  const bool valid_hi = (r_hi < p.hidden_size);

  const uint8_t* exp_down_base = (uva_down_ptrs != nullptr)
                                     ? uva_down_ptrs[expert]
                                     : ResidentWeight<&MoEPackedSlotWeights::down>(
                                           p, down_weights, expert, p.hidden_size * p.down_row_bytes);
  const uint8_t* down_row_lo = exp_down_base + static_cast<int64_t>(valid_lo ? r_lo : 0) * p.down_row_bytes;
  const uint8_t* down_row_hi = exp_down_base + static_cast<int64_t>(valid_hi ? r_hi : 0) * p.down_row_bytes;

  float acc[kMaxSubTiles][4];
#pragma unroll
  for (int st = 0; st < kMaxSubTiles; ++st) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[st][i] = 0.0f;
    }
  }

  if constexpr (kMaxSubTiles == 1) {
    if (valid_lo) {
      const bool route_valid = (g < count);
      const __nv_bfloat16* fc1_row =
          fc1_out + static_cast<int64_t>(route_valid ? s_routes[g] : 0) * p.inter_size;
      if constexpr (kDownType == kGgmlTypeIQ4_NL || kDownType == kGgmlTypeNVFP4) {
        if ((reinterpret_cast<uintptr_t>(exp_down_base) & 3u) == 0 &&
            (p.down_row_bytes & 3) == 0 &&
            (p.inter_size & 63) == 0 &&
            (reinterpret_cast<uintptr_t>(fc1_out) & 15u) == 0) {
          const int num_pairs = p.inter_size >> 6;
          for (int pair_idx = 0; pair_idx < num_pairs; ++pair_idx) {
            const uint4 b_vec0 = route_valid
                                     ? __ldg(reinterpret_cast<const uint4*>(fc1_row + pair_idx * 64 + t * 8))
                                     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 b_vec1 = route_valid
                                     ? __ldg(reinterpret_cast<const uint4*>(fc1_row + pair_idx * 64 + 32 + t * 8))
                                     : make_uint4(0u, 0u, 0u, 0u);
            uint4 e0, e1;
            uint4 o0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 o1 = o0;
            if constexpr (kDownType == kGgmlTypeNVFP4) {
              gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(down_row_lo + pair_idx * 36, t, e0, e1);
              if (valid_hi) {
                gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(down_row_hi + pair_idx * 36, t, o0, o1);
              }
            } else {
              gguf_cuda::DecodeIq4NlPair64AlignedBf16x2(down_row_lo + pair_idx * 36, t, e0, e1);
              if (valid_hi) {
                gguf_cuda::DecodeIq4NlPair64AlignedBf16x2(down_row_hi + pair_idx * 36, t, o0, o1);
              }
            }
            gguf_cuda::MmaBf16(acc[0], e0.x, o0.x, e0.y, o0.y, b_vec0.x, b_vec0.y);
            gguf_cuda::MmaBf16(acc[0], e0.z, o0.z, e0.w, o0.w, b_vec0.z, b_vec0.w);
            gguf_cuda::MmaBf16(acc[0], e1.x, o1.x, e1.y, o1.y, b_vec1.x, b_vec1.y);
            gguf_cuda::MmaBf16(acc[0], e1.z, o1.z, e1.w, o1.w, b_vec1.z, b_vec1.w);
          }
        } else {
          const int num_sb32 = p.inter_size >> 5;
          for (int sb32_idx = 0; sb32_idx < num_sb32; ++sb32_idx) {
            const uint4 b_vec = route_valid
                                    ? __ldg(reinterpret_cast<const uint4*>(fc1_row + sb32_idx * 32 + t * 8))
                                    : make_uint4(0u, 0u, 0u, 0u);
            float d_lo[8];
            float d_hi[8] = {};
            gguf_cuda::DecodeGgufSubBlock8Impl<kDownType>(down_row_lo, sb32_idx, t, d_lo);
            if (valid_hi) {
              gguf_cuda::DecodeGgufSubBlock8Impl<kDownType>(down_row_hi, sb32_idx, t, d_hi);
            }
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(d_lo);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(d_hi);
            gguf_cuda::MmaBf16(acc[0], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
            gguf_cuda::MmaBf16(acc[0], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
          }
        }
      } else {
        const int num_sb32 = p.inter_size >> 5;
        for (int sb32_idx = 0; sb32_idx < num_sb32; ++sb32_idx) {
          const uint4 b_vec = route_valid
                                  ? __ldg(reinterpret_cast<const uint4*>(fc1_row + sb32_idx * 32 + t * 8))
                                  : make_uint4(0u, 0u, 0u, 0u);
          float d_lo[8];
          float d_hi[8];
          gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kDownType>(down_row_lo, p.down_type, sb32_idx, t, s_lut, d_lo);
          if (valid_hi) {
            gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kDownType>(down_row_hi, p.down_type, sb32_idx, t, s_lut, d_hi);
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) d_hi[j] = 0.0f;
          }
          const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(d_lo);
          const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(d_hi);
          gguf_cuda::MmaBf16(acc[0], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
          gguf_cuda::MmaBf16(acc[0], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
        }
      }
    }
  } else {
    for (int k_base = 0; k_base < p.inter_size; k_base += kChunkK) {
      const int rem_k = p.inter_size - k_base;
      const int actual_chunk_k = rem_k < kChunkK ? rem_k : kChunkK;
      const int actual_chunk_u4 = actual_chunk_k >> 3;
      const int total_u4 = padded_routes * actual_chunk_u4;

      if (actual_chunk_u4 == 32) {
        for (int idx = tid; idx < total_u4; idx += kThreads) {
          const int m = idx >> 5;
          const int u4_col = idx & 31;
          uint4 val = make_uint4(0u, 0u, 0u, 0u);
          if (m < count) {
            const int route = s_routes[m];
            const __nv_bfloat16* src_ptr =
                fc1_out + static_cast<int64_t>(route) * p.inter_size + k_base + (u4_col << 3);
            val = __ldg(reinterpret_cast<const uint4*>(src_ptr));
          }
          s_act_u4[m * kRowStrideU4 + u4_col] = val;
        }
      } else if (actual_chunk_u4 == 16) {
        for (int idx = tid; idx < total_u4; idx += kThreads) {
          const int m = idx >> 4;
          const int u4_col = idx & 15;
          uint4 val = make_uint4(0u, 0u, 0u, 0u);
          if (m < count) {
            const int route = s_routes[m];
            const __nv_bfloat16* src_ptr =
                fc1_out + static_cast<int64_t>(route) * p.inter_size + k_base + (u4_col << 3);
            val = __ldg(reinterpret_cast<const uint4*>(src_ptr));
          }
          s_act_u4[m * kRowStrideU4 + u4_col] = val;
        }
      } else {
        for (int idx = tid; idx < total_u4; idx += kThreads) {
          const int m = idx / actual_chunk_u4;
          const int u4_col = idx - m * actual_chunk_u4;
          uint4 val = make_uint4(0u, 0u, 0u, 0u);
          if (m < count) {
            const int route = s_routes[m];
            const __nv_bfloat16* src_ptr =
                fc1_out + static_cast<int64_t>(route) * p.inter_size + k_base + (u4_col << 3);
            val = __ldg(reinterpret_cast<const uint4*>(src_ptr));
          }
          s_act_u4[m * kRowStrideU4 + u4_col] = val;
        }
      }
      __syncthreads();

      if (valid_lo) {
        const int sb32_base = k_base >> 5;
        const int num_sb32 = actual_chunk_k >> 5;
        if constexpr (kDownType == kGgmlTypeIQ4_NL) {
          if (fast_prefill && ((reinterpret_cast<uintptr_t>(exp_down_base) & 3u) == 0) &&
              ((p.down_row_bytes & 3) == 0) && ((actual_chunk_k & 63) == 0)) {
            const int pair_base = k_base >> 6;
            const int num_pairs = actual_chunk_k >> 6;
            for (int pair_local = 0; pair_local < num_pairs; ++pair_local) {
              const int pair_idx = pair_base + pair_local;
              uint4 e0, e1;
              uint4 o0 = make_uint4(0u, 0u, 0u, 0u);
              uint4 o1 = o0;
              LdgIq4NlPair(down_row_lo + pair_idx * 36, t, s_kv, e0, e1);
              if (valid_hi) {
                LdgIq4NlPair(down_row_hi + pair_idx * 36, t, s_kv, o0, o1);
              }
              const int sb0 = pair_local * 2;
#pragma unroll
              for (int st = 0; st < kMaxSubTiles; ++st) {
                if (st < num_subtiles) {
                  const uint4 b_vec0 = s_act_u4[(st * 8 + g) * kRowStrideU4 + sb0 * 4 + t];
                  const uint4 b_vec1 = s_act_u4[(st * 8 + g) * kRowStrideU4 + (sb0 + 1) * 4 + t];
                  gguf_cuda::MmaBf16(acc[st], e0.x, o0.x, e0.y, o0.y, b_vec0.x, b_vec0.y);
                  gguf_cuda::MmaBf16(acc[st], e0.z, o0.z, e0.w, o0.w, b_vec0.z, b_vec0.w);
                  gguf_cuda::MmaBf16(acc[st], e1.x, o1.x, e1.y, o1.y, b_vec1.x, b_vec1.y);
                  gguf_cuda::MmaBf16(acc[st], e1.z, o1.z, e1.w, o1.w, b_vec1.z, b_vec1.w);
                }
              }
            }
          } else {
            for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
              const int sb32_idx = sb32_base + sb_local;
              float d_lo[8];
              float d_hi[8] = {};
              gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeIQ4_NL>(down_row_lo, sb32_idx, t, d_lo);
              if (valid_hi) {
                gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeIQ4_NL>(down_row_hi, sb32_idx, t, d_hi);
              }
              const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(d_lo);
              const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(d_hi);
#pragma unroll
              for (int st = 0; st < kMaxSubTiles; ++st) {
                if (st < num_subtiles) {
                  const uint4 b_vec = s_act_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                  gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                  gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                }
              }
            }
          }
        } else if constexpr (kDownType == kGgmlTypeNVFP4) {
          if ((num_sb32 & 1) == 0 && (sb32_base & 1) == 0 &&
              (reinterpret_cast<uintptr_t>(down_row_lo) & 3u) == 0 &&
              (!valid_hi || (reinterpret_cast<uintptr_t>(down_row_hi) & 3u) == 0)) {
            const int pair_base = sb32_base >> 1;
            const int num_pairs = num_sb32 >> 1;
            for (int p_local = 0; p_local < num_pairs; ++p_local) {
              uint4 e0, e1;
              uint4 o0 = make_uint4(0u, 0u, 0u, 0u);
              uint4 o1 = o0;
              gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(down_row_lo + (pair_base + p_local) * 36, t, e0, e1);
              if (valid_hi) {
                gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(down_row_hi + (pair_base + p_local) * 36, t, o0, o1);
              }
#pragma unroll
              for (int st = 0; st < kMaxSubTiles; ++st) {
                if (st < num_subtiles) {
                  const uint4 b0 = s_act_u4[(st * 8 + g) * kRowStrideU4 + (2 * p_local) * 4 + t];
                  const uint4 b1 = s_act_u4[(st * 8 + g) * kRowStrideU4 + (2 * p_local + 1) * 4 + t];
                  gguf_cuda::MmaBf16(acc[st], e0.x, o0.x, e0.y, o0.y, b0.x, b0.y);
                  gguf_cuda::MmaBf16(acc[st], e0.z, o0.z, e0.w, o0.w, b0.z, b0.w);
                  gguf_cuda::MmaBf16(acc[st], e1.x, o1.x, e1.y, o1.y, b1.x, b1.y);
                  gguf_cuda::MmaBf16(acc[st], e1.z, o1.z, e1.w, o1.w, b1.z, b1.w);
                }
              }
            }
          } else {
            for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
              const int sb32_idx = sb32_base + sb_local;
              float d_lo[8], d_hi[8] = {};
              gguf_cuda::DecodeGgufSubBlock8Tpl<kGgmlTypeNVFP4>(down_row_lo, p.down_type, sb32_idx, t, d_lo);
              if (valid_hi) gguf_cuda::DecodeGgufSubBlock8Tpl<kGgmlTypeNVFP4>(down_row_hi, p.down_type, sb32_idx, t, d_hi);
              const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(d_lo);
              const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(d_hi);
#pragma unroll
              for (int st = 0; st < kMaxSubTiles; ++st) {
                if (st < num_subtiles) {
                  const uint4 b_vec = s_act_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                  gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                  gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                }
              }
            }
          }
        } else if constexpr (kDownType == kGgmlTypeQ4_K || kDownType == kGgmlTypeQ5_K || kDownType == kGgmlTypeQ6_K) {
          const bool aligned2 = ((reinterpret_cast<uintptr_t>(exp_down_base) & 1u) == 0) && ((p.down_row_bytes & 1) == 0);
          if (fast_prefill && ((actual_chunk_k & 127) == 0) && aligned2) {
            const int num_halves = actual_chunk_k >> 7;
            const int half_base = k_base >> 7;
            for (int half_local = 0; half_local < num_halves; ++half_local) {
              const int half_idx = half_base + half_local;
              const int sb256 = half_idx >> 1;
              const int ip = half_idx & 1;
              if constexpr (kDownType == kGgmlTypeQ4_K) {
                const uint8_t* lo_blk = down_row_lo + static_cast<int64_t>(sb256) * 144;
                const uint8_t* hi_blk = down_row_hi + static_cast<int64_t>(sb256) * 144;
                const float dlo_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(lo_blk)));
                const float dlo_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(lo_blk + 2)));
                const float dhi_all = valid_hi ? gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(hi_blk))) : 0.0f;
                const float dhi_min = valid_hi ? gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(hi_blk + 2))) : 0.0f;
                const int off = t * 8;
#pragma unroll
                for (int qp = 0; qp < 2; ++qp) {
                  const int ib0 = ip * 4 + qp * 2;
                  const uint32_t lql0 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + 16 + (ib0 >> 1) * 32 + off);
                  const uint32_t lql1 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + 20 + (ib0 >> 1) * 32 + off);
                  const uint32_t hql0 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + 16 + (ib0 >> 1) * 32 + off) : 0u;
                  const uint32_t hql1 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + 20 + (ib0 >> 1) * 32 + off) : 0u;
#pragma unroll
                  for (int s = 0; s < 2; ++s) {
                    const int ib = ib0 + s;
                    uint8_t l_sc, l_mn, h_sc = 0, h_mn = 0;
                    gguf_cuda::GetScaleMinK4Dev(ib, lo_blk + 4, l_sc, l_mn);
                    if (valid_hi) gguf_cuda::GetScaleMinK4Dev(ib, hi_blk + 4, h_sc, h_mn);
                    const float ld = dlo_all * static_cast<float>(l_sc);
                    const float lm = dlo_min * static_cast<float>(l_mn);
                    const float hd = dhi_all * static_cast<float>(h_sc);
                    const float hm = dhi_min * static_cast<float>(h_mn);
                    const int shift = s * 4;
                    float e_vals[8], o_vals[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                      e_vals[j] = ld * static_cast<float>((lql0 >> (8 * j + shift)) & 0xFu) - lm;
                      e_vals[j + 4] = ld * static_cast<float>((lql1 >> (8 * j + shift)) & 0xFu) - lm;
                      o_vals[j] = valid_hi ? (hd * static_cast<float>((hql0 >> (8 * j + shift)) & 0xFu) - hm) : 0.0f;
                      o_vals[j + 4] = valid_hi ? (hd * static_cast<float>((hql1 >> (8 * j + shift)) & 0xFu) - hm) : 0.0f;
                    }
                    const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(e_vals);
                    const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(o_vals);
                    const int sb_local = half_local * 4 + qp * 2 + s;
#pragma unroll
                    for (int st = 0; st < kMaxSubTiles; ++st) {
                      if (st < num_subtiles) {
                        const uint4 b_vec = s_act_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                        gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                        gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                      }
                    }
                  }
                }
              } else if constexpr (kDownType == kGgmlTypeQ5_K) {
                const uint8_t* lo_blk = down_row_lo + static_cast<int64_t>(sb256) * 176;
                const uint8_t* hi_blk = down_row_hi + static_cast<int64_t>(sb256) * 176;
                const float dlo_all = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(lo_blk)));
                const float dlo_min = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(lo_blk + 2)));
                const float dhi_all = valid_hi ? gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(hi_blk))) : 0.0f;
                const float dhi_min = valid_hi ? gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(hi_blk + 2))) : 0.0f;
                const int off = t * 8;
                const uint32_t lqh0 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + 16 + off);
                const uint32_t lqh1 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + 20 + off);
                const uint32_t hqh0 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + 16 + off) : 0u;
                const uint32_t hqh1 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + 20 + off) : 0u;
#pragma unroll
                for (int qp = 0; qp < 2; ++qp) {
                  const int ib0 = ip * 4 + qp * 2;
                  const uint32_t lql0 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + 48 + (ib0 >> 1) * 32 + off);
                  const uint32_t lql1 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + 52 + (ib0 >> 1) * 32 + off);
                  const uint32_t hql0 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + 48 + (ib0 >> 1) * 32 + off) : 0u;
                  const uint32_t hql1 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + 52 + (ib0 >> 1) * 32 + off) : 0u;
#pragma unroll
                  for (int s = 0; s < 2; ++s) {
                    const int ib = ib0 + s;
                    uint8_t l_sc, l_mn, h_sc = 0, h_mn = 0;
                    gguf_cuda::GetScaleMinK4Dev(ib, lo_blk + 4, l_sc, l_mn);
                    if (valid_hi) gguf_cuda::GetScaleMinK4Dev(ib, hi_blk + 4, h_sc, h_mn);
                    const float ld = dlo_all * static_cast<float>(l_sc);
                    const float lm = dlo_min * static_cast<float>(l_mn);
                    const float hd = dhi_all * static_cast<float>(h_sc);
                    const float hm = dhi_min * static_cast<float>(h_mn);
                    const int shift = s * 4;
                    float e_vals[8], o_vals[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                      const uint32_t lq0 = ((lql0 >> (8 * j + shift)) & 0xFu) | (((lqh0 >> (8 * j + ib)) & 1u) << 4);
                      const uint32_t lq1 = ((lql1 >> (8 * j + shift)) & 0xFu) | (((lqh1 >> (8 * j + ib)) & 1u) << 4);
                      const uint32_t hq0 = ((hql0 >> (8 * j + shift)) & 0xFu) | (((hqh0 >> (8 * j + ib)) & 1u) << 4);
                      const uint32_t hq1 = ((hql1 >> (8 * j + shift)) & 0xFu) | (((hqh1 >> (8 * j + ib)) & 1u) << 4);
                      e_vals[j] = ld * static_cast<float>(lq0) - lm;
                      e_vals[j + 4] = ld * static_cast<float>(lq1) - lm;
                      o_vals[j] = valid_hi ? (hd * static_cast<float>(hq0) - hm) : 0.0f;
                      o_vals[j + 4] = valid_hi ? (hd * static_cast<float>(hq1) - hm) : 0.0f;
                    }
                    const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(e_vals);
                    const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(o_vals);
                    const int sb_local = half_local * 4 + qp * 2 + s;
#pragma unroll
                    for (int st = 0; st < kMaxSubTiles; ++st) {
                      if (st < num_subtiles) {
                        const uint4 b_vec = s_act_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                        gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                        gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                      }
                    }
                  }
                }
              } else {
                const uint8_t* lo_blk = down_row_lo + static_cast<int64_t>(sb256) * 210;
                const uint8_t* hi_blk = down_row_hi + static_cast<int64_t>(sb256) * 210;
                const float d_lo = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(lo_blk + 208));
                const float d_hi = valid_hi ? gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(hi_blk + 208)) : 0.0f;
                const int half16 = t >> 1;
                const int off = (t & 1) * 8;
                const int qh_off = 128 + 32 * ip + half16 * 16 + off;
                const uint32_t lqh0 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + qh_off);
                const uint32_t lqh1 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + qh_off + 4);
                const uint32_t hqh0 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + qh_off) : 0u;
                const uint32_t hqh1 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + qh_off + 4) : 0u;
                const int ql_base = 64 * ip + half16 * 16 + off;
                const uint32_t lql_a0 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + ql_base);
                const uint32_t lql_a1 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + ql_base + 4);
                const uint32_t lql_b0 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + ql_base + 32);
                const uint32_t lql_b1 = gguf_cuda::ReadU32Unaligned2BDev(lo_blk + ql_base + 36);
                const uint32_t hql_a0 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + ql_base) : 0u;
                const uint32_t hql_a1 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + ql_base + 4) : 0u;
                const uint32_t hql_b0 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + ql_base + 32) : 0u;
                const uint32_t hql_b1 = valid_hi ? gguf_cuda::ReadU32Unaligned2BDev(hi_blk + ql_base + 36) : 0u;
#pragma unroll
                for (int q_grp = 0; q_grp < 4; ++q_grp) {
                  const int sc_off = 192 + 8 * ip + 2 * q_grp + half16;
                  const float dl_lo = d_lo * static_cast<float>(static_cast<int8_t>(__ldg(lo_blk + sc_off)));
                  const float dl_hi = valid_hi ? (d_hi * static_cast<float>(static_cast<int8_t>(__ldg(hi_blk + sc_off)))) : 0.0f;
                  const uint32_t lql0 = (q_grp & 1) ? lql_b0 : lql_a0;
                  const uint32_t lql1 = (q_grp & 1) ? lql_b1 : lql_a1;
                  const uint32_t hql0 = (q_grp & 1) ? hql_b0 : hql_a0;
                  const uint32_t hql1 = (q_grp & 1) ? hql_b1 : hql_a1;
                  const int ql_shift = (q_grp >> 1) * 4;
                  const int qh_shift = q_grp * 2;
                  float e_vals[8], o_vals[8];
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    const int e0 = static_cast<int>(((lql0 >> (8 * j + ql_shift)) & 0xFu) |
                                                    (((lqh0 >> (8 * j + qh_shift)) & 3u) << 4)) -
                                   32;
                    const int e1 = static_cast<int>(((lql1 >> (8 * j + ql_shift)) & 0xFu) |
                                                    (((lqh1 >> (8 * j + qh_shift)) & 3u) << 4)) -
                                   32;
                    const int o0 = static_cast<int>(((hql0 >> (8 * j + ql_shift)) & 0xFu) |
                                                    (((hqh0 >> (8 * j + qh_shift)) & 3u) << 4)) -
                                   32;
                    const int o1 = static_cast<int>(((hql1 >> (8 * j + ql_shift)) & 0xFu) |
                                                    (((hqh1 >> (8 * j + qh_shift)) & 3u) << 4)) -
                                   32;
                    e_vals[j] = dl_lo * static_cast<float>(e0);
                    e_vals[j + 4] = dl_lo * static_cast<float>(e1);
                    o_vals[j] = dl_hi * static_cast<float>(o0);
                    o_vals[j + 4] = dl_hi * static_cast<float>(o1);
                  }
                  const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(e_vals);
                  const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(o_vals);
                  const int sb_local = half_local * 4 + q_grp;
#pragma unroll
                  for (int st = 0; st < kMaxSubTiles; ++st) {
                    if (st < num_subtiles) {
                      const uint4 b_vec = s_act_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                      gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                      gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                    }
                  }
                }
              }
            }
          } else {
            for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
              const int sb32_idx = sb32_base + sb_local;
              float d_lo[8];
              float d_hi[8];
              gguf_cuda::DecodeGgufSubBlock8Tpl<kDownType>(down_row_lo, p.down_type, sb32_idx, t, d_lo);
              if (valid_hi) {
                gguf_cuda::DecodeGgufSubBlock8Tpl<kDownType>(down_row_hi, p.down_type, sb32_idx, t, d_hi);
              } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) d_hi[j] = 0.0f;
              }
              const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(d_lo);
              const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(d_hi);
#pragma unroll
              for (int st = 0; st < kMaxSubTiles; ++st) {
                if (st < num_subtiles) {
                  const uint4 b_vec = s_act_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                  gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                  gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
                }
              }
            }
          }
        } else {
          for (int sb_local = 0; sb_local < num_sb32; ++sb_local) {
            const int sb32_idx = sb32_base + sb_local;
            float d_lo[8];
            float d_hi[8];
            gguf_cuda::DecodeGgufSubBlock8Tpl<kDownType>(down_row_lo, p.down_type, sb32_idx, t, d_lo);
            if (valid_hi) {
              gguf_cuda::DecodeGgufSubBlock8Tpl<kDownType>(down_row_hi, p.down_type, sb32_idx, t, d_hi);
            } else {
#pragma unroll
              for (int j = 0; j < 8; ++j) d_hi[j] = 0.0f;
            }
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(d_lo);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(d_hi);
#pragma unroll
            for (int st = 0; st < kMaxSubTiles; ++st) {
              if (st < num_subtiles) {
                const uint4 b_vec = s_act_u4[(st * 8 + g) * kRowStrideU4 + sb_local * 4 + t];
                gguf_cuda::MmaBf16(acc[st], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
                gguf_cuda::MmaBf16(acc[st], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
              }
            }
          }
        }
      }
      if (k_base + kChunkK < p.inter_size) {
        __syncthreads();
      }
    }
  }

  if constexpr (kMaxSubTiles > 1) {
    // Stage BF16 outputs through the now-free s_act_u4 buffer so each route writes two full 128-byte cache lines
    // (16 x uint4 = 128 BF16s) instead of scattered 32-byte writes across fc2_out.
    const int ch_base = static_cast<int>(blockIdx.x) * (kWarps * 16);
    const bool coalesced_out = (ch_base + kWarps * 16 <= p.hidden_size) && ((p.hidden_size & 7) == 0) &&
                               ((reinterpret_cast<uintptr_t>(fc2_out) & 15u) == 0);
    if (coalesced_out) {
      __syncthreads();
      const float down_sc = p.down_scales ? __ldg(p.down_scales + expert) : 1.0f;
      __nv_bfloat162* s_out_bf2 = reinterpret_cast<__nv_bfloat162*>(s_act_u4);
      const int pair_local = warp * 8 + g;
#pragma unroll
      for (int st = 0; st < kMaxSubTiles; ++st) {
        if (st < num_subtiles) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int m = st * 8 + 2 * t + h;
            if (m < count) {
              const float v_lo = ((h == 0) ? acc[st][0] : acc[st][1]) * down_sc;
              const float v_hi = ((h == 0) ? acc[st][2] : acc[st][3]) * down_sc;
              s_out_bf2[m * 64 + pair_local] = __floats2bfloat162_rn(v_lo, v_hi);
            }
          }
        }
      }
      __syncthreads();
      const uint4* s_out_u4 = reinterpret_cast<const uint4*>(s_out_bf2);
      const int total_out_u4 = count * 16;
      for (int idx = tid; idx < total_out_u4; idx += kThreads) {
        const int m = idx >> 4;
        const int c_u4 = idx & 15;
        const int route = s_routes[m];
        reinterpret_cast<uint4*>(fc2_out + static_cast<int64_t>(route) * p.hidden_size + ch_base)[c_u4] =
            s_out_u4[idx];
      }
      return;
    }
  }

  if (valid_lo) {
    const float down_sc = p.down_scales ? __ldg(p.down_scales + expert) : 1.0f;
#pragma unroll
    for (int st = 0; st < kMaxSubTiles; ++st) {
      if (st < num_subtiles) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = st * 8 + 2 * t + h;
          if (m < count) {
            const int route = s_routes[m];
            const float v_lo = ((h == 0) ? acc[st][0] : acc[st][1]) * down_sc;
            const float v_hi = ((h == 0) ? acc[st][2] : acc[st][3]) * down_sc;
            __nv_bfloat16* dst = fc2_out + static_cast<int64_t>(route) * p.hidden_size + r_lo;
            if (valid_hi && ((p.hidden_size & 1) == 0)) {
              *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v_lo, v_hi);
            } else {
              dst[0] = __float2bfloat16_rn(v_lo);
              if (valid_hi) dst[1] = __float2bfloat16_rn(v_hi);
            }
          }
        }
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Pipelined decode FC1/FC2 for GPU-resident expert tiles (ORT_MOE_PACKED_DECODE_PIPE, default 1).
//
// The WarpKSplit kernels read each lane's weight bytes with scattered 1- to 4-byte loads and spend about eight
// instructions per weight; they reach 40-65% of DRAM bandwidth. These kernels run one CTA per SM. A producer warp
// streams the weight rows of each work item into shared memory with TMA bulk copies, and kGroups consumer groups of
// four warps decode them. A work item is one tile (expert) and either 8 FC1 channels (8 gate and 8 up rows) or 16
// FC2 rows; the CTA takes items blockIdx.x, blockIdx.x + gridDim.x, ... in order, and CTA-local item j goes to group
// j % kGroups and buffer j % kBufs. Each group splits K over its four warps, issues the MMAs in the same order and
// reduces the warps in the same order as the WarpKSplit kernels, and every decoded weight is the same BF16 value, so
// the outputs are bit-identical.
//
// The producer keeps at most kDepth copies in flight: copies issued together share the bandwidth and complete
// together, so issuing a whole buffer ring at once would leave the consumers idle until all of it had arrived.
// Buffer handoff: the consumer of fill f of a buffer arrives on empty[buffer]; the producer waits for that before
// fill f + 1. A consumer of fill f first waits for issued[buffer] > f, which implies that fill f - 1 has completed,
// so its parity wait on full[buffer] cannot be satisfied by the previous fill.
constexpr int kMoEPackedPipeGroups = 4;
constexpr int kMoEPackedPipeThreads = 128 * kMoEPackedPipeGroups + 32;
constexpr int kMoEPackedPipeDepth = 2;
constexpr int kMoEPackedPipeRedBytes = 4 * 16 * 8 * static_cast<int>(sizeof(float));

__device__ __forceinline__ uint32_t PipeSmemAddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void PipeMbarInit(uint64_t* bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(PipeSmemAddr(bar)) : "memory");
}

__device__ __forceinline__ void PipeMbarArrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(PipeSmemAddr(bar)) : "memory");
}

__device__ __forceinline__ bool PipeMbarTryWait(uint64_t* bar, uint32_t parity) {
  uint32_t done;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(done)
      : "r"(PipeSmemAddr(bar)), "r"(parity)
      : "memory");
  return done != 0;
}

__device__ __forceinline__ void PipeMbarWait(uint64_t* bar, uint32_t parity) {
  while (!PipeMbarTryWait(bar, parity)) {
  }
}

__device__ __forceinline__ uint64_t PipeL2EvictFirstPolicy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

// Arms `bar` for `bytes` and copies them; the copies complete the barrier's current phase.
__device__ __forceinline__ void PipeBulkCopy(uint8_t* dst, const uint8_t* src, uint32_t bytes, uint64_t* bar,
                                             uint64_t l2_policy = 0) {
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)
  // A .shared::cluster destination (the only form before PTX 8.6) makes the driver reserve about 3.4 GB of device
  // memory on the kernel's first launch (RTX 5090, driver 610.88), which the expert slots then cannot use.
  if (l2_policy != 0) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
            PipeSmemAddr(dst)),
        "l"(src), "r"(bytes), "r"(PipeSmemAddr(bar)), "l"(l2_policy)
        : "memory");
    return;
  }
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   PipeSmemAddr(dst)),
               "l"(src), "r"(bytes), "r"(PipeSmemAddr(bar))
               : "memory");
#else
  (void)l2_policy;
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   PipeSmemAddr(dst)),
               "l"(src), "r"(bytes), "r"(PipeSmemAddr(bar))
               : "memory");
#endif
}

__device__ __forceinline__ void PipeArmAndCopy(uint64_t* bar, uint8_t* dst0, const uint8_t* src0, uint8_t* dst1,
                                               const uint8_t* src1, uint32_t bytes, uint64_t l2_policy = 0) {
  const uint32_t total = src1 != nullptr ? 2 * bytes : bytes;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(PipeSmemAddr(bar)), "r"(total)
               : "memory");
  PipeBulkCopy(dst0, src0, bytes, bar, l2_policy);
  if (src1 != nullptr) PipeBulkCopy(dst1, src1, bytes, bar, l2_policy);
}

__device__ __forceinline__ void PipeGroupBarrier(int id) {
  asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory");
}

__device__ __forceinline__ void PipeConsumersBarrier() {
  asm volatile("bar.sync %0, %1;" ::"r"(kMoEPackedPipeGroups + 1), "r"(128 * kMoEPackedPipeGroups) : "memory");
}
#endif

__device__ __forceinline__ uint16_t PipeSmemU16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }

__device__ __forceinline__ void PipeGetScaleMinK4Smem(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// One 128-element half super-block (ip) of the gate and up rows of lane row g, from shared memory: the arithmetic of
// the IQ3_XXS and IQ2_S paths of MoEPackedFc1DecodeWarpKSplitKernel.
template <int kGateUpType>
__device__ __forceinline__ void PipeFc1Half(const uint8_t* g_blk, const uint8_t* u_blk, int ip, int t,
                                            const uint64_t* s_lut, const uint4 (&b_vecs)[4], float (&acc)[4]) {
  using namespace onnxruntime::contrib::gguf_quant;
  if constexpr (kGateUpType == kGgmlTypeIQ3_XXS) {
    const uint32_t* s_lut32 = reinterpret_cast<const uint32_t*>(s_lut);
    const float dg = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(g_blk)) * 0.5f;
    const float du = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(u_blk)) * 0.5f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int ib = ip * 4 + q;
      const uint32_t aux_g = static_cast<uint32_t>(PipeSmemU16(g_blk + 66 + 4 * ib)) |
                             (static_cast<uint32_t>(PipeSmemU16(g_blk + 68 + 4 * ib)) << 16);
      const uint32_t aux_u = static_cast<uint32_t>(PipeSmemU16(u_blk + 66 + 4 * ib)) |
                             (static_cast<uint32_t>(PipeSmemU16(u_blk + 68 + 4 * ib)) << 16);
      const float dbg = dg * PipeHalfPlusNibble(aux_g >> 28);
      const float dbu = du * PipeHalfPlusNibble(aux_u >> 28);
      const uint16_t q2_g = PipeSmemU16(g_blk + 2 + 8 * ib + 2 * t);
      const uint16_t q2_u = PipeSmemU16(u_blk + 2 + 8 * ib + 2 * t);
      const uint4 e_vec = PipeIq3GridBf16(s_lut32[(q2_g & 0xFFu) * 4 + t], s_lut32[(q2_g >> 8) * 4 + t], dbg,
                                          gguf_cuda::Iq2xsSignsDev(aux_g >> (7 * t)));
      const uint4 o_vec = PipeIq3GridBf16(s_lut32[(q2_u & 0xFFu) * 4 + t], s_lut32[(q2_u >> 8) * 4 + t], dbu,
                                          gguf_cuda::Iq2xsSignsDev(aux_u >> (7 * t)));
      gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[q].x, b_vecs[q].y);
      gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[q].z, b_vecs[q].w);
    }
  } else if constexpr (kGateUpType == kGgmlTypeIQ4_XS) {
    // Super-block rows are 8-byte multiples (136 B each), so the 4-byte quant words below are aligned in the stage.
    const float dg = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(g_blk));
    const float du = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(u_blk));
    const uint16_t g_sh = PipeSmemU16(g_blk + 2);
    const uint16_t u_sh = PipeSmemU16(u_blk + 2);
    const uint16_t g_sl2 = PipeSmemU16(g_blk + 4 + 2 * ip);
    const uint16_t u_sl2 = PipeSmemU16(u_blk + 4 + 2 * ip);
    const int shift = (t >> 1) * 4;
    const int off = (t & 1) * 8;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int ib = ip * 4 + q;
      const int g_ls = static_cast<int>(((g_sl2 >> (4 * q)) & 0xFu) | (((g_sh >> (2 * ib)) & 3u) << 4)) - 32;
      const int u_ls = static_cast<int>(((u_sl2 >> (4 * q)) & 0xFu) | (((u_sh >> (2 * ib)) & 3u) << 4)) - 32;
      const uint32_t gq0 = *reinterpret_cast<const uint32_t*>(g_blk + 8 + ib * 16 + off);
      const uint32_t gq1 = *reinterpret_cast<const uint32_t*>(g_blk + 12 + ib * 16 + off);
      const uint32_t uq0 = *reinterpret_cast<const uint32_t*>(u_blk + 8 + ib * 16 + off);
      const uint32_t uq1 = *reinterpret_cast<const uint32_t*>(u_blk + 12 + ib * 16 + off);
      const uint4 e_vec = gguf_cuda::PackIq4NlWordsToBf16x2(gq0, gq1, shift, dg * static_cast<float>(g_ls));
      const uint4 o_vec = gguf_cuda::PackIq4NlWordsToBf16x2(uq0, uq1, shift, du * static_cast<float>(u_ls));
      gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[q].x, b_vecs[q].y);
      gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[q].z, b_vecs[q].w);
    }
  } else if constexpr (kGateUpType == kGgmlTypeQ4_K) {
    // Q4_K: 144 B per 256-element super-block (16 B aligned in stage).
    const float dg_all = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(g_blk));
    const float dg_min = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(g_blk + 2));
    const float du_all = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(u_blk));
    const float du_min = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(u_blk + 2));
    const int off = t * 8;
#pragma unroll
    for (int qp = 0; qp < 2; ++qp) {
      const int ib0 = ip * 4 + qp * 2;
      const uint32_t gql0 = *reinterpret_cast<const uint32_t*>(g_blk + 16 + (ib0 >> 1) * 32 + off);
      const uint32_t gql1 = *reinterpret_cast<const uint32_t*>(g_blk + 20 + (ib0 >> 1) * 32 + off);
      const uint32_t uql0 = *reinterpret_cast<const uint32_t*>(u_blk + 16 + (ib0 >> 1) * 32 + off);
      const uint32_t uql1 = *reinterpret_cast<const uint32_t*>(u_blk + 20 + (ib0 >> 1) * 32 + off);
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int ib = ib0 + s;
        uint8_t g_sc, g_mn, u_sc, u_mn;
        PipeGetScaleMinK4Smem(ib, g_blk + 4, g_sc, g_mn);
        PipeGetScaleMinK4Smem(ib, u_blk + 4, u_sc, u_mn);
        const float gd = dg_all * static_cast<float>(g_sc);
        const float gm = dg_min * static_cast<float>(g_mn);
        const float ud = du_all * static_cast<float>(u_sc);
        const float um = du_min * static_cast<float>(u_mn);
        const int shift = s * 4;
        float g_vals[8], u_vals[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          g_vals[j] = gd * static_cast<float>((gql0 >> (8 * j + shift)) & 0xFu) - gm;
          g_vals[j + 4] = gd * static_cast<float>((gql1 >> (8 * j + shift)) & 0xFu) - gm;
          u_vals[j] = ud * static_cast<float>((uql0 >> (8 * j + shift)) & 0xFu) - um;
          u_vals[j + 4] = ud * static_cast<float>((uql1 >> (8 * j + shift)) & 0xFu) - um;
        }
        const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
        const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
        const int q = qp * 2 + s;
        gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[q].x, b_vecs[q].y);
        gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[q].z, b_vecs[q].w);
      }
    }
  } else if constexpr (kGateUpType == kGgmlTypeQ5_K) {
    // Q5_K: 176 B per 256-element super-block (16 B aligned in stage).
    const float dg_all = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(g_blk));
    const float dg_min = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(g_blk + 2));
    const float du_all = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(u_blk));
    const float du_min = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(u_blk + 2));
    const int off = t * 8;
    const uint32_t gqh0 = *reinterpret_cast<const uint32_t*>(g_blk + 16 + off);
    const uint32_t gqh1 = *reinterpret_cast<const uint32_t*>(g_blk + 20 + off);
    const uint32_t uqh0 = *reinterpret_cast<const uint32_t*>(u_blk + 16 + off);
    const uint32_t uqh1 = *reinterpret_cast<const uint32_t*>(u_blk + 20 + off);
#pragma unroll
    for (int qp = 0; qp < 2; ++qp) {
      const int ib0 = ip * 4 + qp * 2;
      const uint32_t gql0 = *reinterpret_cast<const uint32_t*>(g_blk + 48 + (ib0 >> 1) * 32 + off);
      const uint32_t gql1 = *reinterpret_cast<const uint32_t*>(g_blk + 52 + (ib0 >> 1) * 32 + off);
      const uint32_t uql0 = *reinterpret_cast<const uint32_t*>(u_blk + 48 + (ib0 >> 1) * 32 + off);
      const uint32_t uql1 = *reinterpret_cast<const uint32_t*>(u_blk + 52 + (ib0 >> 1) * 32 + off);
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int ib = ib0 + s;
        uint8_t g_sc, g_mn, u_sc, u_mn;
        PipeGetScaleMinK4Smem(ib, g_blk + 4, g_sc, g_mn);
        PipeGetScaleMinK4Smem(ib, u_blk + 4, u_sc, u_mn);
        const float gd = dg_all * static_cast<float>(g_sc);
        const float gm = dg_min * static_cast<float>(g_mn);
        const float ud = du_all * static_cast<float>(u_sc);
        const float um = du_min * static_cast<float>(u_mn);
        const int shift = s * 4;
        float g_vals[8], u_vals[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t gq0 = ((gql0 >> (8 * j + shift)) & 0xFu) | (((gqh0 >> (8 * j + ib)) & 1u) << 4);
          const uint32_t gq1 = ((gql1 >> (8 * j + shift)) & 0xFu) | (((gqh1 >> (8 * j + ib)) & 1u) << 4);
          const uint32_t uq0 = ((uql0 >> (8 * j + shift)) & 0xFu) | (((uqh0 >> (8 * j + ib)) & 1u) << 4);
          const uint32_t uq1 = ((uql1 >> (8 * j + shift)) & 0xFu) | (((uqh1 >> (8 * j + ib)) & 1u) << 4);
          g_vals[j] = gd * static_cast<float>(gq0) - gm;
          g_vals[j + 4] = gd * static_cast<float>(gq1) - gm;
          u_vals[j] = ud * static_cast<float>(uq0) - um;
          u_vals[j + 4] = ud * static_cast<float>(uq1) - um;
        }
        const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(g_vals);
        const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(u_vals);
        const int q = qp * 2 + s;
        gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[q].x, b_vecs[q].y);
        gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[q].z, b_vecs[q].w);
      }
    }
  } else {
    static_assert(kGateUpType == kGgmlTypeIQ2_S, "unsupported pipelined FC1 type");
    const float dg = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(g_blk)) * 0.25f;
    const float du = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(u_blk)) * 0.25f;
    const uint32_t g_sc4 = static_cast<uint32_t>(PipeSmemU16(g_blk + 74 + 4 * ip)) |
                           (static_cast<uint32_t>(PipeSmemU16(g_blk + 76 + 4 * ip)) << 16);
    const uint32_t u_sc4 = static_cast<uint32_t>(PipeSmemU16(u_blk + 74 + 4 * ip)) |
                           (static_cast<uint32_t>(PipeSmemU16(u_blk + 76 + 4 * ip)) << 16);
    // Bits 2t and 2t+1 of qh byte q hold the high index bits of lane t; this shift moves them to bits 8q, 8q+1.
    const uint32_t g_qh = (static_cast<uint32_t>(PipeSmemU16(g_blk + 66 + 4 * ip)) |
                           (static_cast<uint32_t>(PipeSmemU16(g_blk + 68 + 4 * ip)) << 16)) >>
                          (2 * t);
    const uint32_t u_qh = (static_cast<uint32_t>(PipeSmemU16(u_blk + 66 + 4 * ip)) |
                           (static_cast<uint32_t>(PipeSmemU16(u_blk + 68 + 4 * ip)) << 16)) >>
                          (2 * t);
    const int sc_shift = 4 * (t >> 1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int ib = ip * 4 + q;
      const float dbg = dg * PipeHalfPlusNibble((g_sc4 >> (8 * q + sc_shift)) & 0xFu);
      const float dbu = du * PipeHalfPlusNibble((u_sc4 >> (8 * q + sc_shift)) & 0xFu);
      const uint32_t g_hi = (q == 0 ? (g_qh << 8) : (g_qh >> (8 * q - 8))) & 0x300u;
      const uint32_t u_hi = (q == 0 ? (u_qh << 8) : (u_qh >> (8 * q - 8))) & 0x300u;
      const uint4 e_vec = PipeIq2sGridBf16(s_lut[g_blk[2 + 4 * ib + t] | g_hi], dbg, g_blk[34 + 4 * ib + t]);
      const uint4 o_vec = PipeIq2sGridBf16(s_lut[u_blk[2 + 4 * ib + t] | u_hi], dbu, u_blk[34 + 4 * ib + t]);
      gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[q].x, b_vecs[q].y);
      gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[q].z, b_vecs[q].w);
    }
  }
}

// Shared memory of a pipelined kernel: kBufs buffers of stage_bytes (128-byte aligned), the LUT, one reduction
// buffer per group, the full and empty barriers and the issued counters.
struct MoEPackedPipeLayout {
  int stage_stride;
  int lut_offset;
  int red_offset;
  int bar_offset;
  int issued_offset;
  int total;
};

__host__ __device__ inline MoEPackedPipeLayout MoEPackedPipeSmem(int stage_bytes, int bufs, int lut_bytes) {
  MoEPackedPipeLayout l{};
  l.stage_stride = (stage_bytes + 127) & ~127;
  l.lut_offset = bufs * l.stage_stride;
  l.red_offset = l.lut_offset + lut_bytes;
  l.bar_offset = l.red_offset + kMoEPackedPipeGroups * kMoEPackedPipeRedBytes;
  l.issued_offset = l.bar_offset + 2 * bufs * static_cast<int>(sizeof(uint64_t));
  l.total = l.issued_offset + bufs * static_cast<int>(sizeof(int));
  return l;
}

template <int kGateUpType>
struct MoEPackedPipeFc1Type {
  static constexpr bool kIq2s = kGateUpType == onnxruntime::contrib::gguf_quant::kGgmlTypeIQ2_S;
  static constexpr bool kIq4xs = kGateUpType == onnxruntime::contrib::gguf_quant::kGgmlTypeIQ4_XS;
  static constexpr bool kQ4k = kGateUpType == onnxruntime::contrib::gguf_quant::kGgmlTypeQ4_K;
  static constexpr bool kQ5k = kGateUpType == onnxruntime::contrib::gguf_quant::kGgmlTypeQ5_K;
  static constexpr bool kNeedsLut = kIq2s || (kGateUpType == onnxruntime::contrib::gguf_quant::kGgmlTypeIQ3_XXS);
  static constexpr int kBlockBytes = kIq2s ? 82 : (kIq4xs ? 136 : (kQ4k ? 144 : (kQ5k ? 176 : 98)));
  static constexpr int kLutBytes = kIq2s ? 1024 * 8 : (kNeedsLut ? 256 * 4 * 4 : 0);
  // sm_120 allows ~99 KB SMEM/CTA: 4 buffers for IQ4_XS/Q4_K, 3 buffers for Q5_K (25.3 KB/stage at K=2304).
  static constexpr int kBufs = kIq2s ? 6 : (kQ5k ? 3 : ((kIq4xs || kQ4k) ? 4 : 5));
};

constexpr int kMoEPackedPipeFc2Bufs = 8;

// FC1 + SwiGLU. Requires hidden_size % 256 == 0, inter_size % 8 == 0, 16-byte aligned input rows and 16-byte multiples
// for 8 weight rows and for each expert (checked by LaunchMoEPackedFc1Pipe).
template <int kGateUpType>
__global__ __launch_bounds__(kMoEPackedPipeThreads, 1) void MoEPackedFc1PipeKernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ gate_weights,
    const uint8_t* __restrict__ up_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc1_out,
    bool evict_first = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using namespace onnxruntime::contrib::gguf_quant;
  using Type = MoEPackedPipeFc1Type<kGateUpType>;
  constexpr int kBufs = Type::kBufs;
  constexpr int KW = 4;
  // Without PDL both are no-ops. FC2 reads only FC1's output after its own griddepcontrol.wait.
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int row_bytes = static_cast<int>(p.gate_row_bytes);
  const int half_bytes = 8 * row_bytes;
  const MoEPackedPipeLayout layout = MoEPackedPipeSmem(2 * half_bytes, kBufs, Type::kLutBytes);
  extern __shared__ __align__(128) uint8_t pipe_smem[];
  uint64_t* s_lut = reinterpret_cast<uint64_t*>(pipe_smem + layout.lut_offset);
  uint64_t* full = reinterpret_cast<uint64_t*>(pipe_smem + layout.bar_offset);
  uint64_t* empty = full + kBufs;
  volatile int* s_issued = reinterpret_cast<volatile int*>(pipe_smem + layout.issued_offset);

  const int tid = static_cast<int>(threadIdx.x);
  const int cpt = p.inter_size >> 3;
  const int items = __ldg(d_num_tiles) * cpt;
  const int first = static_cast<int>(blockIdx.x);
  const int stride = static_cast<int>(gridDim.x);
  const int local_items = items > first ? (items - 1 - first) / stride + 1 : 0;
  if (local_items == 0) return;
  const int64_t expert_bytes = static_cast<int64_t>(p.inter_size) * row_bytes;
  const int64_t gate_stride = p.gate_exp_stride_bytes > 0 ? p.gate_exp_stride_bytes : expert_bytes;
  const int64_t up_stride = p.up_exp_stride_bytes > 0 ? p.up_exp_stride_bytes : expert_bytes;
  constexpr int kProducer = 128 * kMoEPackedPipeGroups;
  const uint64_t l2_policy = evict_first ? PipeL2EvictFirstPolicy() : 0;

  auto issue = [&](int j) {
    const int item = first + j * stride;
    const int buf = j % kBufs;
    const int tile_idx = item / cpt;
    const int cb = item - tile_idx * cpt;
    const int expert = __ldg(&tiles[tile_idx].expert);
    const int64_t off = static_cast<int64_t>(cb) * half_bytes;
    uint8_t* dst = pipe_smem + buf * layout.stage_stride;
    PipeArmAndCopy(&full[buf], dst,
                   ResidentWeight<&MoEPackedSlotWeights::gate>(p, gate_weights, expert, gate_stride) + off,
                   dst + half_bytes,
                   ResidentWeight<&MoEPackedSlotWeights::up>(p, up_weights, expert, up_stride) + off,
                   static_cast<uint32_t>(half_bytes), l2_policy);
    s_issued[buf] = j / kBufs + 1;
  };

  if (tid == kProducer) {
#pragma unroll
    for (int b = 0; b < kBufs; ++b) {
      PipeMbarInit(&full[b]);
      PipeMbarInit(&empty[b]);
      s_issued[b] = 0;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (tid >= kProducer) {
    if (tid == kProducer) {
      for (int j = 0; j < local_items; ++j) {
        const int buf = j % kBufs;
        const int fill = j / kBufs;
        if (fill > 0) PipeMbarWait(&empty[buf], static_cast<uint32_t>(fill - 1) & 1u);
        if (j >= kMoEPackedPipeDepth) {
          const int prev = j - kMoEPackedPipeDepth;
          PipeMbarWait(&full[prev % kBufs], static_cast<uint32_t>(prev / kBufs) & 1u);
        }
        issue(j);
      }
    }
    return;
  }

  // The LUT is built while the first copies are in flight.
  if constexpr (Type::kIq2s) {
    for (int i = tid; i < 1024; i += kProducer) s_lut[i] = PipeIq2sSelectors(__ldg(iq2s_grid + i));
  } else if constexpr (Type::kNeedsLut) {
    // Replicated 4x across banks [entry * 4 + lane % 4], as in the WarpKSplit kernel.
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 256 * 4; i += kProducer) s_lut32[i] = __ldg(iq3xxs_grid + (i >> 2));
  }
  PipeConsumersBarrier();

  const int group = tid >> 7;
  const int warp = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const bool leader = (tid & 127) == 0;
  float (*s_red)[16][8] = reinterpret_cast<float (*)[16][8]>(pipe_smem + layout.red_offset +
                                                             group * kMoEPackedPipeRedBytes);
  for (int j = group; j < local_items; j += kMoEPackedPipeGroups) {
    const int item = first + j * stride;
    const int buf = j % kBufs;
    const int fill = j / kBufs;
    const int tile_idx = item / cpt;
    const int ch_base = (item - tile_idx * cpt) * 8;
    const MoEPackedTile tile = tiles[tile_idx];
    const bool x_valid = g < tile.count;
    const int x_route = x_valid ? __ldg(&sorted_routes[tile.start_route + g]) : 0;
    const __nv_bfloat16* x_row = input + static_cast<int64_t>(x_route / p.k) * p.hidden_size;
    const uint8_t* stage_gate = pipe_smem + buf * layout.stage_stride + g * row_bytes;
    const uint8_t* stage_up = stage_gate + half_bytes;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    while (s_issued[buf] <= fill) {
    }
    PipeMbarWait(&full[buf], static_cast<uint32_t>(fill) & 1u);
    for (int half_idx = warp; half_idx < (p.hidden_size >> 7); half_idx += KW) {
      uint4 b_vecs[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        b_vecs[q] = x_valid ? __ldg(reinterpret_cast<const uint4*>(x_row + half_idx * 128 + q * 32 + t * 8))
                            : make_uint4(0u, 0u, 0u, 0u);
      }
      const int blk = (half_idx >> 1) * Type::kBlockBytes;
      PipeFc1Half<kGateUpType>(stage_gate + blk, stage_up + blk, half_idx & 1, t, s_lut, b_vecs, acc);
    }
    s_red[warp][g][2 * t + 0] = acc[0];
    s_red[warp][g][2 * t + 1] = acc[1];
    s_red[warp][g + 8][2 * t + 0] = acc[2];
    s_red[warp][g + 8][2 * t + 1] = acc[3];
    PipeGroupBarrier(group + 1);
    if (leader) PipeMbarArrive(&empty[buf]);
    const int gtid = tid & 127;
    const int col = gtid >> 3;
    const int ch = gtid & 7;
    if (gtid < 64 && col < tile.count && ch_base + ch < p.inter_size) {
      float g_raw = 0.0f;
      float u_raw = 0.0f;
#pragma unroll
      for (int w = 0; w < KW; ++w) {
        g_raw += s_red[w][ch][col];
        u_raw += s_red[w][ch + 8][col];
      }
      const int route = __ldg(&sorted_routes[tile.start_route + col]);
      fc1_out[static_cast<int64_t>(route) * p.inter_size + ch_base + ch] =
          EvalMoEPackedFc1Activation<__nv_bfloat16>(g_raw, u_raw, tile.expert, p);
    }
    PipeGroupBarrier(group + 1);
  }
#endif
}

// DecodeIq4NlPair64AlignedBf16x2 from shared memory, with the code values read from an exact FP32 table.
__device__ __forceinline__ void PipeIq4NlPair(const uint8_t* pair_ptr, int t, const float* s_kv, uint4& out0,
                                              uint4& out1) {
  const auto* p32 = reinterpret_cast<const uint32_t*>(pair_ptr);
  const int shift = (t >> 1) * 4;
  const int off = (t & 1) * 2;
  const uint32_t w0 = p32[0];
  const float d0 = gguf_cuda::Fp16ToFloatDev(static_cast<uint16_t>(w0 & 0xFFFFu));
  const uint32_t a0 = (off == 0) ? w0 : p32[2];
  const uint32_t b0 = p32[off + 1];
  const uint32_t c0 = p32[off + 2];
  out0 = PipeIq4NlWordsBf16(__funnelshift_r(a0, b0, 16), __funnelshift_r(b0, c0, 16), shift, d0, s_kv);
  const float d1 = gguf_cuda::Fp16ToFloatDev(static_cast<uint16_t>(p32[4] >> 16));
  out1 = PipeIq4NlWordsBf16(p32[5 + off], p32[6 + off], shift, d1, s_kv);
}

__device__ __forceinline__ uint4 PipeQ20Sub32(const uint8_t* blk, int sub32, int t) {
  const auto* p16 = reinterpret_cast<const uint16_t*>(blk);
  const float d = gguf_cuda::Fp16ToFloatDev(p16[0]);
  const uint16_t q = p16[1 + sub32 * 4 + t];
  float v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = static_cast<float>(static_cast<int>((q >> (2 * j)) & 0x3u) - 1) * d;
  }
  return gguf_cuda::PackFloat8ToBf16x2(v);
}

__device__ __forceinline__ uint4 PipeQ50Sub32(const uint8_t* blk, int t) {
  const float d = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(blk));
  const uint32_t qh = (static_cast<uint32_t>(PipeSmemU16(blk + 2)) |
                       (static_cast<uint32_t>(PipeSmemU16(blk + 4)) << 16)) >>
                      (t * 8);
  const int shift = (t >> 1) * 4;
  const int off = (t & 1) * 8;
  const uint32_t q0 = static_cast<uint32_t>(PipeSmemU16(blk + 6 + off)) |
                      (static_cast<uint32_t>(PipeSmemU16(blk + 8 + off)) << 16);
  const uint32_t q1 = static_cast<uint32_t>(PipeSmemU16(blk + 10 + off)) |
                      (static_cast<uint32_t>(PipeSmemU16(blk + 12 + off)) << 16);
  float v[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int q5_lo = static_cast<int>(((q0 >> (8 * j + shift)) & 0xFu) | (((qh >> j) & 1u) << 4));
    const int q5_hi = static_cast<int>(((q1 >> (8 * j + shift)) & 0xFu) | (((qh >> (j + 4)) & 1u) << 4));
    v[j] = static_cast<float>(q5_lo - 16) * d;
    v[j + 4] = static_cast<float>(q5_hi - 16) * d;
  }
  return gguf_cuda::PackFloat8ToBf16x2(v);
}

__device__ __forceinline__ uint32_t PipeSmemU32FromU16(const uint8_t* p) {
  return static_cast<uint32_t>(PipeSmemU16(p)) | (static_cast<uint32_t>(PipeSmemU16(p + 2)) << 16);
}

__device__ __forceinline__ void PipeQ6KHalf(const uint8_t* lo_blk, const uint8_t* hi_blk, int ip, int t,
                                            const uint4 (&b_vecs)[4], float (&acc)[4]) {
  const float d_lo = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(lo_blk + 208));
  const float d_hi = gguf_cuda::Fp16ToFloatDev(PipeSmemU16(hi_blk + 208));
  const int half16 = t >> 1;
  const int off = (t & 1) * 8;
  const int qh_off = 128 + 32 * ip + half16 * 16 + off;
  const uint32_t lo_qh0 = PipeSmemU32FromU16(lo_blk + qh_off);
  const uint32_t lo_qh1 = PipeSmemU32FromU16(lo_blk + qh_off + 4);
  const uint32_t hi_qh0 = PipeSmemU32FromU16(hi_blk + qh_off);
  const uint32_t hi_qh1 = PipeSmemU32FromU16(hi_blk + qh_off + 4);
  const int ql_base = 64 * ip + half16 * 16 + off;
  const uint32_t lo_ql_a0 = PipeSmemU32FromU16(lo_blk + ql_base);
  const uint32_t lo_ql_a1 = PipeSmemU32FromU16(lo_blk + ql_base + 4);
  const uint32_t lo_ql_b0 = PipeSmemU32FromU16(lo_blk + ql_base + 32);
  const uint32_t lo_ql_b1 = PipeSmemU32FromU16(lo_blk + ql_base + 36);
  const uint32_t hi_ql_a0 = PipeSmemU32FromU16(hi_blk + ql_base);
  const uint32_t hi_ql_a1 = PipeSmemU32FromU16(hi_blk + ql_base + 4);
  const uint32_t hi_ql_b0 = PipeSmemU32FromU16(hi_blk + ql_base + 32);
  const uint32_t hi_ql_b1 = PipeSmemU32FromU16(hi_blk + ql_base + 36);
#pragma unroll
  for (int q_grp = 0; q_grp < 4; ++q_grp) {
    const int sc_off = 192 + 8 * ip + 2 * q_grp + half16;
    const float dl_lo = d_lo * static_cast<float>(static_cast<int8_t>(lo_blk[sc_off]));
    const float dl_hi = d_hi * static_cast<float>(static_cast<int8_t>(hi_blk[sc_off]));
    const uint32_t lo_ql0 = (q_grp & 1) ? lo_ql_b0 : lo_ql_a0;
    const uint32_t lo_ql1 = (q_grp & 1) ? lo_ql_b1 : lo_ql_a1;
    const uint32_t hi_ql0 = (q_grp & 1) ? hi_ql_b0 : hi_ql_a0;
    const uint32_t hi_ql1 = (q_grp & 1) ? hi_ql_b1 : hi_ql_a1;
    const int ql_shift = (q_grp >> 1) * 4;
    const int qh_shift = q_grp * 2;
    float e_vals[8], o_vals[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e0 = static_cast<int>(((lo_ql0 >> (8 * j + ql_shift)) & 0xFu) |
                                      (((lo_qh0 >> (8 * j + qh_shift)) & 3u) << 4)) -
                     32;
      const int e1 = static_cast<int>(((lo_ql1 >> (8 * j + ql_shift)) & 0xFu) |
                                      (((lo_qh1 >> (8 * j + qh_shift)) & 3u) << 4)) -
                     32;
      const int o0 = static_cast<int>(((hi_ql0 >> (8 * j + ql_shift)) & 0xFu) |
                                      (((hi_qh0 >> (8 * j + qh_shift)) & 3u) << 4)) -
                     32;
      const int o1 = static_cast<int>(((hi_ql1 >> (8 * j + ql_shift)) & 0xFu) |
                                      (((hi_qh1 >> (8 * j + qh_shift)) & 3u) << 4)) -
                     32;
      e_vals[j] = dl_lo * static_cast<float>(e0);
      e_vals[j + 4] = dl_lo * static_cast<float>(e1);
      o_vals[j] = dl_hi * static_cast<float>(o0);
      o_vals[j + 4] = dl_hi * static_cast<float>(o1);
    }
    const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(e_vals);
    const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(o_vals);
    gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[q_grp].x, b_vecs[q_grp].y);
    gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[q_grp].z, b_vecs[q_grp].w);
  }
}

// FC2 for IQ4_NL, Q2_0, Q5_0, Q4_K, Q5_K, and Q6_K down weights. Requires aligned rows (checked by
// LaunchMoEPackedFc2Pipe). Launched with PDL after FC1: the weights do not depend on FC1, so the producer
// streams them right away, and the consumers wait for FC1 before reading its output.
template <int kDownType, int kBufs = kMoEPackedPipeFc2Bufs>
__global__ __launch_bounds__(kMoEPackedPipeThreads, 1) void MoEPackedFc2PipeKernel(
    const __nv_bfloat16* __restrict__ fc1_out,
    const uint8_t* __restrict__ down_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc2_out,
    bool evict_first = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using namespace onnxruntime::contrib::gguf_quant;
  static_assert(kDownType == kGgmlTypeIQ4_NL || kDownType == kGgmlTypeQ2_0 || kDownType == kGgmlTypeQ5_0 ||
                    kDownType == kGgmlTypeQ4_K || kDownType == kGgmlTypeQ5_K || kDownType == kGgmlTypeQ6_K,
                "unsupported pipelined FC2 type");
  constexpr int kDepth = (kBufs >= 4) ? kMoEPackedPipeDepth : 1;
  constexpr int KW = 4;
  constexpr int kLutBytes = (kDownType == kGgmlTypeIQ4_NL) ? (16 * static_cast<int>(sizeof(float))) : 0;
  const int row_bytes = static_cast<int>(p.down_row_bytes);
  const int stage_bytes = 16 * row_bytes;
  const MoEPackedPipeLayout layout = MoEPackedPipeSmem(stage_bytes, kBufs, kLutBytes);
  extern __shared__ __align__(128) uint8_t pipe_smem[];
  float* s_kv = reinterpret_cast<float*>(pipe_smem + layout.lut_offset);
  uint64_t* full = reinterpret_cast<uint64_t*>(pipe_smem + layout.bar_offset);
  uint64_t* empty = full + kBufs;
  volatile int* s_issued = reinterpret_cast<volatile int*>(pipe_smem + layout.issued_offset);

  const int tid = static_cast<int>(threadIdx.x);
  const int cpt = p.hidden_size >> 4;
  // Written before FC1 started, so it may be read before griddepcontrol.wait.
  const int items = __ldg(d_num_tiles) * cpt;
  const int first = static_cast<int>(blockIdx.x);
  const int stride = static_cast<int>(gridDim.x);
  const int local_items = items > first ? (items - 1 - first) / stride + 1 : 0;
  if (local_items == 0) return;
  const int64_t expert_bytes = static_cast<int64_t>(p.hidden_size) * row_bytes;
  constexpr int kProducer = 128 * kMoEPackedPipeGroups;

  if (tid == kProducer) {
#pragma unroll
    for (int b = 0; b < kBufs; ++b) {
      PipeMbarInit(&full[b]);
      PipeMbarInit(&empty[b]);
      s_issued[b] = 0;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (kDownType == kGgmlTypeIQ4_NL) {
    if (tid < 16) s_kv[tid] = static_cast<float>(kvalues_iq4nl[tid]);
  }
  __syncthreads();

  if (tid >= kProducer) {
    if (tid == kProducer) {
      const uint64_t l2_policy = evict_first ? PipeL2EvictFirstPolicy() : 0;
      for (int j = 0; j < local_items; ++j) {
        const int item = first + j * stride;
        const int buf = j % kBufs;
        const int fill = j / kBufs;
        if (fill > 0) PipeMbarWait(&empty[buf], static_cast<uint32_t>(fill - 1) & 1u);
        if (j >= kDepth) {
          const int prev = j - kDepth;
          PipeMbarWait(&full[prev % kBufs], static_cast<uint32_t>(prev / kBufs) & 1u);
        }
        const int tile_idx = item / cpt;
        const int cb = item - tile_idx * cpt;
        const int expert = __ldg(&tiles[tile_idx].expert);
        PipeArmAndCopy(&full[buf], pipe_smem + buf * layout.stage_stride,
                       ResidentWeight<&MoEPackedSlotWeights::down>(p, down_weights, expert, expert_bytes) +
                           static_cast<int64_t>(cb) * stage_bytes,
                       nullptr, nullptr, static_cast<uint32_t>(stage_bytes), l2_policy);
        s_issued[buf] = fill + 1;
      }
    }
    return;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const int group = tid >> 7;
  const int warp = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const bool leader = (tid & 127) == 0;
  float (*s_red)[16][8] = reinterpret_cast<float (*)[16][8]>(pipe_smem + layout.red_offset +
                                                             group * kMoEPackedPipeRedBytes);
  for (int j = group; j < local_items; j += kMoEPackedPipeGroups) {
    const int item = first + j * stride;
    const int buf = j % kBufs;
    const int fill = j / kBufs;
    const int tile_idx = item / cpt;
    const int ch_base = (item - tile_idx * cpt) * 16;
    const MoEPackedTile tile = tiles[tile_idx];
    const bool route_valid = g < tile.count;
    const int my_route = route_valid ? __ldg(&sorted_routes[tile.start_route + g]) : 0;
    const __nv_bfloat16* fc1_row = fc1_out + static_cast<int64_t>(my_route) * p.inter_size;
    const uint8_t* lo_row = pipe_smem + buf * layout.stage_stride + 2 * g * row_bytes;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    while (s_issued[buf] <= fill) {
    }
    PipeMbarWait(&full[buf], static_cast<uint32_t>(fill) & 1u);
    if constexpr (kDownType == kGgmlTypeIQ4_NL) {
      for (int pair_idx = warp; pair_idx < (p.inter_size >> 6); pair_idx += KW) {
        const uint4 b_vec0 = route_valid ? __ldg(reinterpret_cast<const uint4*>(fc1_row + pair_idx * 64 + t * 8))
                                         : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b_vec1 = route_valid ? __ldg(reinterpret_cast<const uint4*>(fc1_row + pair_idx * 64 + 32 + t * 8))
                                         : make_uint4(0u, 0u, 0u, 0u);
        uint4 e0, e1, o0, o1;
        PipeIq4NlPair(lo_row + pair_idx * 36, t, s_kv, e0, e1);
        PipeIq4NlPair(lo_row + row_bytes + pair_idx * 36, t, s_kv, o0, o1);
        gguf_cuda::MmaBf16(acc, e0.x, o0.x, e0.y, o0.y, b_vec0.x, b_vec0.y);
        gguf_cuda::MmaBf16(acc, e0.z, o0.z, e0.w, o0.w, b_vec0.z, b_vec0.w);
        gguf_cuda::MmaBf16(acc, e1.x, o1.x, e1.y, o1.y, b_vec1.x, b_vec1.y);
        gguf_cuda::MmaBf16(acc, e1.z, o1.z, e1.w, o1.w, b_vec1.z, b_vec1.w);
      }
    } else if constexpr (kDownType == kGgmlTypeQ5_0) {
      for (int sb32 = warp; sb32 < (p.inter_size >> 5); sb32 += KW) {
        const uint4 b_vec = route_valid ? __ldg(reinterpret_cast<const uint4*>(fc1_row + sb32 * 32 + t * 8))
                                        : make_uint4(0u, 0u, 0u, 0u);
        const uint4 e_vec = PipeQ50Sub32(lo_row + sb32 * 22, t);
        const uint4 o_vec = PipeQ50Sub32(lo_row + row_bytes + sb32 * 22, t);
        gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    } else if constexpr (kDownType == kGgmlTypeQ4_K || kDownType == kGgmlTypeQ5_K || kDownType == kGgmlTypeQ6_K) {
      constexpr int kBlockBytes =
          (kDownType == kGgmlTypeQ4_K) ? 144 : ((kDownType == kGgmlTypeQ5_K) ? 176 : 210);
      for (int half_idx = warp; half_idx < (p.inter_size >> 7); half_idx += KW) {
        uint4 b_vecs[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b_vecs[q] = route_valid ? __ldg(reinterpret_cast<const uint4*>(fc1_row + half_idx * 128 + q * 32 + t * 8))
                                  : make_uint4(0u, 0u, 0u, 0u);
        }
        const int blk = (half_idx >> 1) * kBlockBytes;
        if constexpr (kDownType == kGgmlTypeQ6_K) {
          PipeQ6KHalf(lo_row + blk, lo_row + row_bytes + blk, half_idx & 1, t, b_vecs, acc);
        } else {
          PipeFc1Half<kDownType>(lo_row + blk, lo_row + row_bytes + blk, half_idx & 1, t, nullptr, b_vecs, acc);
        }
      }
    } else {
      // Preserve the 32-element subblock warp K-partition of MoEPackedFc2DecodeWarpKSplitKernel for Q2_0.
      for (int sb32 = warp; sb32 < (p.inter_size >> 5); sb32 += KW) {
        const int blk64 = sb32 >> 1;
        const int sub32 = sb32 & 1;
        const uint4 b_vec = route_valid ? __ldg(reinterpret_cast<const uint4*>(fc1_row + sb32 * 32 + t * 8))
                                        : make_uint4(0u, 0u, 0u, 0u);
        const uint4 e_vec = PipeQ20Sub32(lo_row + blk64 * 18, sub32, t);
        const uint4 o_vec = PipeQ20Sub32(lo_row + row_bytes + blk64 * 18, sub32, t);
        gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    }
    s_red[warp][2 * g + 0][2 * t + 0] = acc[0];
    s_red[warp][2 * g + 0][2 * t + 1] = acc[1];
    s_red[warp][2 * g + 1][2 * t + 0] = acc[2];
    s_red[warp][2 * g + 1][2 * t + 1] = acc[3];
    PipeGroupBarrier(group + 1);
    if (leader) PipeMbarArrive(&empty[buf]);
    const int gtid = tid & 127;
    const int pair_c = gtid >> 3;
    const int r_slot = gtid & 7;
    if (gtid < 64 && r_slot < tile.count) {
      float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
      for (int w = 0; w < KW; ++w) {
        v0 += s_red[w][2 * pair_c + 0][r_slot];
        v1 += s_red[w][2 * pair_c + 1][r_slot];
      }
      const float down_sc = (p.down_scales != nullptr) ? __ldg(p.down_scales + tile.expert) : 1.0f;
      const int route = __ldg(&sorted_routes[tile.start_route + r_slot]);
      *reinterpret_cast<__nv_bfloat162*>(fc2_out + static_cast<int64_t>(route) * p.hidden_size + ch_base +
                                         2 * pair_c) = __floats2bfloat162_rn(v0 * down_sc, v1 * down_sc);
    }
    PipeGroupBarrier(group + 1);
  }
#endif
}

// SIMT fallback for FP16 and BF16 builds without Tensor Core bodies.
template <typename CudaT, bool kUseShared>
__global__ __launch_bounds__(256) void MoEPackedFc1SwiGLUSimtKernel(
    const CudaT* __restrict__ input,
    const uint8_t* __restrict__ gate_weights,
    const uint8_t* __restrict__ up_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc1_out) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_num_tiles) return;

  extern __shared__ char smem_raw[];
  CudaT* s_x = reinterpret_cast<CudaT*>(smem_raw);

  const MoEPackedTile tile = tiles[tile_idx];
  const int count = tile.count < 8 ? tile.count : 8;
  const int expert = tile.expert;

  if constexpr (kUseShared) {
    const int total_elems = count * p.hidden_size;
    for (int idx = static_cast<int>(threadIdx.x); idx < total_elems; idx += 256) {
      const int m = idx / p.hidden_size;
      const int col = idx - m * p.hidden_size;
      const int token_row = sorted_routes[tile.start_route + m] / p.k;
      s_x[idx] = input[static_cast<int64_t>(token_row) * p.hidden_size + col];
    }
    __syncthreads();
  }

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j_out = static_cast<int>(blockIdx.x) * 8 + warp;
  if (j_out >= p.inter_size) return;

  const uint8_t* gate_row_ptr = ResidentWeight<&MoEPackedSlotWeights::gate>(
                                    p, gate_weights, expert, GateExpStrideBytes(p)) +
                                static_cast<int64_t>(j_out) * p.gate_row_bytes;
  const uint8_t* up_row_ptr = ResidentWeight<&MoEPackedSlotWeights::up>(
                                  p, up_weights, expert, UpExpStrideBytes(p)) +
                              static_cast<int64_t>(j_out) * p.up_row_bytes;

  float gate_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float up_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int total_halves = p.hidden_size / 16;
  for (int h_idx = lane; h_idx < total_halves; h_idx += 32) {
    const int sb32_idx = h_idx >> 1;
    const int half16 = h_idx & 1;
    float g_vals[16];
    float u_vals[16] = {};
    gguf_cuda::DecodeGgufSubBlock32(gate_row_ptr, p.gate_type, sb32_idx, half16, g_vals);
    if (!p.relu_squared) {
      gguf_cuda::DecodeGgufSubBlock32(up_row_ptr, p.up_type, sb32_idx, half16, u_vals);
    }
    if (p.relu_squared || std::is_same_v<CudaT, __nv_bfloat16>) {
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        g_vals[c] = gguf_cuda::CudaTypeToFloat(gguf_cuda::FloatToCudaType<CudaT>(g_vals[c]));
        u_vals[c] = gguf_cuda::CudaTypeToFloat(gguf_cuda::FloatToCudaType<CudaT>(u_vals[c]));
      }
    }

    const int k_offset = h_idx * 16;
    for (int m = 0; m < count; ++m) {
      const CudaT* xm;
      if constexpr (kUseShared) {
        xm = s_x + m * p.hidden_size + k_offset;
      } else {
        const int token_row = sorted_routes[tile.start_route + m] / p.k;
        xm = input + static_cast<int64_t>(token_row) * p.hidden_size + k_offset;
      }
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const float xv = gguf_cuda::CudaTypeToFloat<CudaT>(xm[c]);
        gate_acc[m] += g_vals[c] * xv;
        up_acc[m] += u_vals[c] * xv;
      }
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      gate_acc[m] += __shfl_down_sync(0xFFFFFFFFu, gate_acc[m], offset);
      up_acc[m] += __shfl_down_sync(0xFFFFFFFFu, up_acc[m], offset);
    }
  }

  if (lane == 0) {
    for (int m = 0; m < count; ++m) {
      fc1_out[static_cast<int64_t>(sorted_routes[tile.start_route + m]) * p.inter_size + j_out] =
          EvalMoEPackedFc1Activation<CudaT>(gate_acc[m], up_acc[m], expert, p);
    }
  }
}

// SIMT fallback for FP16 and BF16 builds without Tensor Core bodies.
template <typename CudaT, bool kUseShared>
__global__ __launch_bounds__(256) void MoEPackedFc2SimtKernel(
    const CudaT* __restrict__ fc1_out,
    const uint8_t* __restrict__ down_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    CudaT* __restrict__ fc2_out) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *d_num_tiles) return;

  extern __shared__ char smem_raw[];
  CudaT* s_act = reinterpret_cast<CudaT*>(smem_raw);

  const MoEPackedTile tile = tiles[tile_idx];
  const int count = tile.count < 8 ? tile.count : 8;
  const int expert = tile.expert;

  if constexpr (kUseShared) {
    const int total_elems = count * p.inter_size;
    for (int idx = static_cast<int>(threadIdx.x); idx < total_elems; idx += 256) {
      const int m = idx / p.inter_size;
      const int col = idx - m * p.inter_size;
      s_act[idx] = fc1_out[static_cast<int64_t>(sorted_routes[tile.start_route + m]) * p.inter_size + col];
    }
    __syncthreads();
  }

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n_out = static_cast<int>(blockIdx.x) * 8 + warp;
  if (n_out >= p.hidden_size) return;

  const uint8_t* down_row_ptr = ResidentWeight<&MoEPackedSlotWeights::down>(
                                    p, down_weights, expert, p.hidden_size * p.down_row_bytes) +
                                n_out * p.down_row_bytes;

  float down_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int total_halves = p.inter_size / 16;
  for (int h_idx = lane; h_idx < total_halves; h_idx += 32) {
    const int sb32_idx = h_idx >> 1;
    const int half16 = h_idx & 1;
    float d_vals[16];
    gguf_cuda::DecodeGgufSubBlock32(down_row_ptr, p.down_type, sb32_idx, half16, d_vals);
    if (p.relu_squared || std::is_same_v<CudaT, __nv_bfloat16>) {
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        d_vals[c] = gguf_cuda::CudaTypeToFloat(gguf_cuda::FloatToCudaType<CudaT>(d_vals[c]));
      }
    }

    const int k_offset = h_idx * 16;
    for (int m = 0; m < count; ++m) {
      const CudaT* am;
      if constexpr (kUseShared) {
        am = s_act + m * p.inter_size + k_offset;
      } else {
        am = fc1_out + static_cast<int64_t>(sorted_routes[tile.start_route + m]) * p.inter_size + k_offset;
      }
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        down_acc[m] += d_vals[c] * gguf_cuda::CudaTypeToFloat<CudaT>(am[c]);
      }
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      down_acc[m] += __shfl_down_sync(0xFFFFFFFFu, down_acc[m], offset);
    }
  }

  if (lane == 0) {
    const float down_sc = p.down_scales ? __ldg(p.down_scales + expert) : 1.0f;
    for (int m = 0; m < count; ++m) {
      fc2_out[static_cast<int64_t>(sorted_routes[tile.start_route + m]) * p.hidden_size + n_out] =
          gguf_cuda::FloatToCudaType<CudaT>(down_acc[m] * down_sc);
    }
  }
}

// Vectorized 128-bit Finalize: accumulates the k routed expert outputs per token in rank order 0..k-1.
// kSkipZeroScale skips routes whose fc2_out rows were never written (pruned or not executed).
template <typename CudaT, bool kSkipZeroScale = false, bool kPdl = false>
__global__ __launch_bounds__(256) void MoEPackedFinalizeVec8Kernel(
    const CudaT* __restrict__ fc2_out,
    const float* __restrict__ topk_scales,
    int num_rows,
    int hidden_size,
    int k,
    CudaT* __restrict__ output,
    const int64_t* __restrict__ d_active_rows = nullptr) {
  const int row = static_cast<int>(blockIdx.y);
  const int col8 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
  int eff_rows = num_rows;
  if (d_active_rows != nullptr) {
    const int64_t ar = *d_active_rows;
    if (ar > 0 && ar < static_cast<int64_t>(num_rows)) {
      eff_rows = static_cast<int>(ar);
    }
  }
  if constexpr (kPdl) {
    float sc_reg[kMoEPackedMaxK];
    if (row < eff_rows && col8 < hidden_size) {
      const float* scales = topk_scales + static_cast<int64_t>(row) * k;
#pragma unroll
      for (int r = 0; r < kMoEPackedMaxK; ++r) {
        sc_reg[r] = (r < k) ? __ldg(scales + r) : 0.0f;
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    if (row >= eff_rows || col8 >= hidden_size) return;
    const CudaT* row_fc2 = fc2_out + static_cast<int64_t>(row) * k * hidden_size + col8;
    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int r = 0; r < kMoEPackedMaxK; ++r) {
      if (r >= k) break;
      const float sc = sc_reg[r];
      if constexpr (kSkipZeroScale) {
        if (sc == 0.0f) continue;
      }
      const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(row_fc2 + static_cast<int64_t>(r) * hidden_size));
      const CudaT* vals = reinterpret_cast<const CudaT*>(&v_u4);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sum[j] += sc * gguf_cuda::CudaTypeToFloat<CudaT>(vals[j]);
      }
    }
    uint4 out_u4;
    CudaT* out_vals = reinterpret_cast<CudaT*>(&out_u4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      out_vals[j] = gguf_cuda::FloatToCudaType<CudaT>(sum[j]);
    }
    *reinterpret_cast<uint4*>(output + static_cast<int64_t>(row) * hidden_size + col8) = out_u4;
    return;
  }
  if (row >= eff_rows || col8 >= hidden_size) return;

  const float* scales = topk_scales + static_cast<int64_t>(row) * k;
  const CudaT* row_fc2 = fc2_out + static_cast<int64_t>(row) * k * hidden_size + col8;
  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int r = 0; r < k; ++r) {
    const float sc = __ldg(scales + r);
    if constexpr (kSkipZeroScale) {
      if (sc == 0.0f) continue;
    }
    const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(row_fc2 + static_cast<int64_t>(r) * hidden_size));
    const CudaT* vals = reinterpret_cast<const CudaT*>(&v_u4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sum[j] += sc * gguf_cuda::CudaTypeToFloat<CudaT>(vals[j]);
    }
  }
  uint4 out_u4;
  CudaT* out_vals = reinterpret_cast<CudaT*>(&out_u4);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    out_vals[j] = gguf_cuda::FloatToCudaType<CudaT>(sum[j]);
  }
  *reinterpret_cast<uint4*>(output + static_cast<int64_t>(row) * hidden_size + col8) = out_u4;
}

template <typename CudaT, bool kSkipZeroScale = false>
__global__ __launch_bounds__(256) void MoEPackedFinalizeKernel(
    const CudaT* __restrict__ fc2_out,
    const float* __restrict__ topk_scales,
    int num_rows,
    int hidden_size,
    int k,
    CudaT* __restrict__ output,
    const int64_t* __restrict__ d_active_rows = nullptr) {
  const int row = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  int eff_rows = num_rows;
  if (d_active_rows != nullptr) {
    const int64_t ar = *d_active_rows;
    if (ar > 0 && ar < static_cast<int64_t>(num_rows)) {
      eff_rows = static_cast<int>(ar);
    }
  }
  if (row >= eff_rows || col >= hidden_size) return;

  const float* scales = topk_scales + static_cast<int64_t>(row) * k;
  const CudaT* row_fc2 = fc2_out + static_cast<int64_t>(row) * k * hidden_size + col;
  float sum = 0.0f;
  for (int r = 0; r < k; ++r) {
    const float sc = scales[r];
    if constexpr (kSkipZeroScale) {
      if (sc == 0.0f) continue;
    }
    sum += sc * gguf_cuda::CudaTypeToFloat<CudaT>(row_fc2[static_cast<int64_t>(r) * hidden_size]);
  }
  output[static_cast<int64_t>(row) * hidden_size + col] = gguf_cuda::FloatToCudaType<CudaT>(sum);
}

size_t AlignUpWorkspace(size_t count, size_t element_bytes = 1) {
  size_t bytes = 0;
  ORT_ENFORCE(IAllocator::CalcMemSizeForArrayWithAlignment(count, element_bytes, 256, &bytes),
              "MoEPacked workspace byte size overflow");
  return bytes;
}

template <int KW>
void LaunchMoEPackedFc1DecodeBf16TcDispatchImpl(
    cudaStream_t stream,
    dim3 grid,
    const __nv_bfloat16* input,
    const uint8_t* gate_weights,
    const uint8_t* up_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    __nv_bfloat16* fc1_out,
    const uint8_t* const* uva_gate_ptrs = nullptr,
    const uint8_t* const* uva_up_ptrs = nullptr) {
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int MT = 1;
  constexpr unsigned int kBlock = KW * 32;
  if (params.gate_type == params.up_type) {
    switch (params.gate_type) {
      case kGgmlTypeIQ2_XXS:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ2_XXS><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeIQ2_XS:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ2_XS><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeIQ2_S:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ2_S><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeIQ3_XXS:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ3_XXS><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeIQ3_S:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ3_S><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeIQ1_S:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ1_S><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeQ3_K:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ3_K><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeIQ4_XS:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ4_XS><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeIQ4_NL:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ4_NL><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeQ2_0:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ2_0><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeQ5_0:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ5_0><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeQ8_0:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ8_0><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeNVFP4:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeNVFP4><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeQ4_K:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ4_K><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeQ5_K:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ5_K><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      case kGgmlTypeQ6_K:
        MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ6_K><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
        return;
      default:
        break;
    }
  }
  MoEPackedFc1DecodeWarpKSplitKernel<KW, MT, -1><<<grid, kBlock, 0, stream>>>(
      input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, uva_gate_ptrs, uva_up_ptrs);
}

void LaunchMoEPackedFc1DecodeBf16TcDispatch(
    cudaStream_t stream,
    dim3 grid,
    const __nv_bfloat16* input,
    const uint8_t* gate_weights,
    const uint8_t* up_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    __nv_bfloat16* fc1_out,
    const uint8_t* const* uva_gate_ptrs = nullptr,
    const uint8_t* const* uva_up_ptrs = nullptr) {
  if ((params.hidden_size % 384) == 0 && (params.hidden_size % 512) != 0) {
    LaunchMoEPackedFc1DecodeBf16TcDispatchImpl<6>(
        stream, grid, input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out,
        uva_gate_ptrs, uva_up_ptrs);
  } else {
    LaunchMoEPackedFc1DecodeBf16TcDispatchImpl<8>(
        stream, grid, input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out,
        uva_gate_ptrs, uva_up_ptrs);
  }
}

template <int KW, int MT, int kDownType>
__global__ __launch_bounds__(KW * 32) void MoEPackedFc2DecodeWarpKSplitKernel(
    const __nv_bfloat16* __restrict__ fc1_out,
    const uint8_t* __restrict__ down_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc2_out,
    const uint8_t* const* __restrict__ uva_down_ptrs = nullptr) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= __ldg(d_num_tiles)) return;

  constexpr int kThreads = KW * 32;
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int kLutU64Count = (kDownType == kGgmlTypeIQ2_S || kDownType == kGgmlTypeIQ1_S)
                                   ? 1024
                                   : ((kDownType == kGgmlTypeIQ2_XS)
                                          ? 512
                                          : ((kDownType == kGgmlTypeIQ2_XXS || kDownType == kGgmlTypeIQ3_S)
                                                 ? 256
                                                 : ((kDownType == kGgmlTypeIQ3_XXS) ? 128 : 1)));

  __shared__ uint64_t s_lut[kLutU64Count];
  __shared__ float s_red[KW][MT * 16][9];
  __shared__ int s_routes[8];

  const MoEPackedTile tile = tiles[tile_idx];
  const int count = tile.count;
  const int expert = tile.expert;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 8) {
    s_routes[tid] = (tid < count) ? __ldg(&sorted_routes[tile.start_route + tid]) : 0;
  }
  if constexpr (kDownType == kGgmlTypeIQ2_XXS) {
    for (int i = tid; i < 256; i += kThreads) s_lut[i] = __ldg(iq2xxs_grid + i);
  } else if constexpr (kDownType == kGgmlTypeIQ2_XS) {
    for (int i = tid; i < 512; i += kThreads) s_lut[i] = __ldg(iq2xs_grid + i);
  } else if constexpr (kDownType == kGgmlTypeIQ2_S) {
    for (int i = tid; i < 1024; i += kThreads) s_lut[i] = __ldg(iq2s_grid + i);
  } else if constexpr (kDownType == kGgmlTypeIQ1_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 2048; i += kThreads) s_lut32[i] = __ldg(gguf_cuda::iq1s_grid_gpu + i);
  } else if constexpr (kDownType == kGgmlTypeIQ3_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 512; i += kThreads) s_lut32[i] = __ldg(iq3s_grid + i);
  } else if constexpr (kDownType == kGgmlTypeIQ3_XXS) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 256; i += kThreads) s_lut32[i] = __ldg(iq3xxs_grid + i);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int cta_base = static_cast<int>(blockIdx.x) * (MT * 16);

  const uint8_t* exp_down_base = (uva_down_ptrs != nullptr)
                                     ? uva_down_ptrs[expert]
                                     : ResidentWeight<&MoEPackedSlotWeights::down>(
                                           p, down_weights, expert,
                                           static_cast<int64_t>(p.hidden_size) * p.down_row_bytes);
  const uint8_t* lo_ptrs[MT];
  const uint8_t* hi_ptrs[MT];
  bool valid_lo[MT];
  bool valid_hi[MT];
  float acc[MT][4] = {};

#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int r_lo = cta_base + m * 16 + 2 * g;
    const int r_hi = r_lo + 1;
    valid_lo[m] = (r_lo < p.hidden_size);
    valid_hi[m] = (r_hi < p.hidden_size);
    lo_ptrs[m] = exp_down_base + static_cast<int64_t>(valid_lo[m] ? r_lo : 0) * p.down_row_bytes;
    hi_ptrs[m] = exp_down_base + static_cast<int64_t>(valid_hi[m] ? r_hi : 0) * p.down_row_bytes;
  }

  const bool route_valid = (g < count);
  const __nv_bfloat16* fc1_row = fc1_out + static_cast<int64_t>(route_valid ? s_routes[g] : 0) * p.inter_size;
  const bool x_aligned = ((reinterpret_cast<uintptr_t>(fc1_row) & 15u) == 0) && ((p.inter_size & 7) == 0);

  if constexpr (kDownType == kGgmlTypeNVFP4 || kDownType == kGgmlTypeIQ4_NL || kDownType == kGgmlTypeQ8_0) {
    constexpr int kPairBytes = (kDownType == kGgmlTypeQ8_0) ? 68 : 36;
    if ((p.inter_size & 63) == 0 &&
        (reinterpret_cast<uintptr_t>(exp_down_base) & 3u) == 0 &&
        (p.down_row_bytes & 3) == 0) {
      const int num_pairs = p.inter_size >> 6;
      for (int pair_idx = warp; pair_idx < num_pairs; pair_idx += KW) {
        const __nv_bfloat16* xp0 = fc1_row + pair_idx * 64 + t * 8;
        const __nv_bfloat16* xp1 = xp0 + 32;
        const uint4 b0 = route_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(xp0)) : gguf_cuda::LoadU4Dev(xp0))
                                     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b1 = route_valid ? (x_aligned ? __ldg(reinterpret_cast<const uint4*>(xp1)) : gguf_cuda::LoadU4Dev(xp1))
                                     : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (valid_lo[m]) {
            uint4 e0, e1;
            uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
            if constexpr (kDownType == kGgmlTypeNVFP4) {
              gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(lo_ptrs[m] + pair_idx * kPairBytes, t, e0, e1);
              if (valid_hi[m]) gguf_cuda::DecodeNvfp4Pair64AlignedBf16x2(hi_ptrs[m] + pair_idx * kPairBytes, t, o0, o1);
            } else if constexpr (kDownType == kGgmlTypeQ8_0) {
              gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(lo_ptrs[m] + pair_idx * kPairBytes, t, e0, e1);
              if (valid_hi[m]) gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(hi_ptrs[m] + pair_idx * kPairBytes, t, o0, o1);
            } else {
              gguf_cuda::DecodeIq4NlPair64AlignedBf16x2(lo_ptrs[m] + pair_idx * kPairBytes, t, e0, e1);
              if (valid_hi[m]) gguf_cuda::DecodeIq4NlPair64AlignedBf16x2(hi_ptrs[m] + pair_idx * kPairBytes, t, o0, o1);
            }
            gguf_cuda::MmaBf16(acc[m], e0.x, o0.x, e0.y, o0.y, b0.x, b0.y);
            gguf_cuda::MmaBf16(acc[m], e0.z, o0.z, e0.w, o0.w, b0.z, b0.w);
            gguf_cuda::MmaBf16(acc[m], e1.x, o1.x, e1.y, o1.y, b1.x, b1.y);
            gguf_cuda::MmaBf16(acc[m], e1.z, o1.z, e1.w, o1.w, b1.z, b1.w);
          }
        }
      }
    } else {
      const int num_sb32 = p.inter_size >> 5;
      for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
        const uint4 b_vec = route_valid ? gguf_cuda::LoadU4Dev(fc1_row + sb32_idx * 32 + t * 8) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (valid_lo[m]) {
            float d_lo[8], d_hi[8] = {};
            gguf_cuda::DecodeGgufSubBlock8Impl<kDownType>(lo_ptrs[m], sb32_idx, t, d_lo);
            if (valid_hi[m]) gguf_cuda::DecodeGgufSubBlock8Impl<kDownType>(hi_ptrs[m], sb32_idx, t, d_hi);
            const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(d_lo);
            const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(d_hi);
            gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
            gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
          }
        }
      }
    }
  } else {
    const int num_sb32 = p.inter_size >> 5;
    for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
      const uint4 b_vec = route_valid ? gguf_cuda::LoadU4Dev(fc1_row + sb32_idx * 32 + t * 8) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (valid_lo[m]) {
          float d_lo[8], d_hi[8] = {};
          gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kDownType>(lo_ptrs[m], p.down_type, sb32_idx, t, s_lut, d_lo);
          if (valid_hi[m]) {
            gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kDownType>(hi_ptrs[m], p.down_type, sb32_idx, t, s_lut, d_hi);
          }
          const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(d_lo);
          const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(d_hi);
          gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
          gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MT; ++m) {
    s_red[warp][m * 16 + 2 * g + 0][2 * t + 0] = acc[m][0];
    s_red[warp][m * 16 + 2 * g + 0][2 * t + 1] = acc[m][1];
    s_red[warp][m * 16 + 2 * g + 1][2 * t + 0] = acc[m][2];
    s_red[warp][m * 16 + 2 * g + 1][2 * t + 1] = acc[m][3];
  }
  __syncthreads();

  const float down_sc = p.down_scales ? __ldg(p.down_scales + expert) : 1.0f;
  for (int idx = tid; idx < MT * 16 * 8; idx += kThreads) {
    const int col = idx / (MT * 16);
    const int ch = idx - col * (MT * 16);
    const int out_row = cta_base + ch;
    if (col < count && out_row < p.hidden_size) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < KW; ++w) {
        sum += s_red[w][ch][col];
      }
      fc2_out[static_cast<int64_t>(s_routes[col]) * p.hidden_size + out_row] =
          __float2bfloat16_rn(sum * down_sc);
    }
  }
}

template <int KW>
void LaunchMoEPackedFc2DecodeBf16TcDispatchImpl(
    cudaStream_t stream,
    dim3 grid,
    const __nv_bfloat16* fc1_out,
    const uint8_t* down_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    __nv_bfloat16* fc2_out,
    const uint8_t* const* uva_down_ptrs = nullptr) {
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int MT = 1;
  constexpr unsigned int kBlock = KW * 32;
  switch (params.down_type) {
    case kGgmlTypeQ2_0:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ2_0><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeIQ4_NL:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ4_NL><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeQ5_0:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ5_0><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeIQ2_XXS:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ2_XXS><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeIQ2_XS:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ2_XS><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeIQ2_S:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ2_S><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeIQ3_XXS:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ3_XXS><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeIQ3_S:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ3_S><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeIQ1_S:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ1_S><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeQ3_K:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ3_K><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeIQ4_XS:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeIQ4_XS><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeQ8_0:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ8_0><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeNVFP4:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeNVFP4><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeQ4_K:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ4_K><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeQ5_K:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ5_K><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    case kGgmlTypeQ6_K:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, kGgmlTypeQ6_K><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
    default:
      MoEPackedFc2DecodeWarpKSplitKernel<KW, MT, -1><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
      return;
  }
}

void LaunchMoEPackedFc2DecodeBf16TcDispatch(
    cudaStream_t stream,
    dim3 grid,
    const __nv_bfloat16* fc1_out,
    const uint8_t* down_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    __nv_bfloat16* fc2_out,
    const uint8_t* const* uva_down_ptrs = nullptr) {
  if ((params.inter_size % 384) == 0 && (params.inter_size % 512) != 0) {
    LaunchMoEPackedFc2DecodeBf16TcDispatchImpl<6>(
        stream, grid, fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
  } else {
    LaunchMoEPackedFc2DecodeBf16TcDispatchImpl<8>(
        stream, grid, fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs);
  }
}

template <int kMaxSubTiles>
void LaunchMoEPackedFc1Bf16TcDispatch(
    cudaStream_t stream,
    dim3 grid,
    const __nv_bfloat16* input,
    const uint8_t* gate_weights,
    const uint8_t* up_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    __nv_bfloat16* fc1_out) {
  using namespace onnxruntime::contrib::gguf_quant;
  static const bool fast_prefill =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_PREFILL_FAST_DECODE", 1) != 0;
  constexpr unsigned int kBlock = (kMaxSubTiles == 1) ? 128u : 256u;
  if constexpr (kMaxSubTiles > 1) {
    if (grid.y >= 16u) grid.y = (grid.y + 3u) & ~3u;
  }
  if (params.gate_type == params.up_type) {
    switch (params.gate_type) {
      case kGgmlTypeIQ2_XXS:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeIQ2_XXS><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
        return;
      case kGgmlTypeIQ2_XS:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeIQ2_XS><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
        return;
      case kGgmlTypeIQ2_S:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeIQ2_S><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
        return;
      case kGgmlTypeIQ3_XXS:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeIQ3_XXS><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
        return;
      case kGgmlTypeIQ3_S:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeIQ3_S><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
        return;
      case kGgmlTypeIQ1_S:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeIQ1_S><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
        return;
      case kGgmlTypeQ3_K:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeQ3_K><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
        return;
      case kGgmlTypeIQ4_XS:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeIQ4_XS><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
        return;
      case kGgmlTypeIQ4_NL:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeIQ4_NL><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
        return;
      case kGgmlTypeQ2_0:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeQ2_0><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
        return;
      case kGgmlTypeQ5_0:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeQ5_0><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
        return;
      case kGgmlTypeQ8_0:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeQ8_0><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
        return;
      case kGgmlTypeNVFP4:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeNVFP4><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
        return;
      case kGgmlTypeQ4_K:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeQ4_K><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
        return;
      case kGgmlTypeQ5_K:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeQ5_K><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
        return;
      case kGgmlTypeQ6_K:
        MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, kGgmlTypeQ6_K><<<grid, kBlock, 0, stream>>>(
            input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
        return;
      default:
        break;
    }
  }
  MoEPackedFc1SwiGLUBf16TcKernel<kMaxSubTiles, -1><<<grid, kBlock, 0, stream>>>(
      input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out, fast_prefill);
}

template <int kMaxSubTiles>
void LaunchMoEPackedFc2Bf16TcDispatch(
    cudaStream_t stream,
    dim3 grid,
    const __nv_bfloat16* fc1_out,
    const uint8_t* down_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    __nv_bfloat16* fc2_out,
    const uint8_t* const* uva_down_ptrs = nullptr) {
  using namespace onnxruntime::contrib::gguf_quant;
  static const bool fast_prefill =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_PREFILL_FAST_DECODE", 1) != 0;
  constexpr unsigned int kBlock = (kMaxSubTiles == 1) ? 128u : 256u;
  switch (params.down_type) {
    case kGgmlTypeQ2_0:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeQ2_0><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeIQ4_NL:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeIQ4_NL><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeQ5_0:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeQ5_0><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeIQ2_XXS:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeIQ2_XXS><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeIQ2_XS:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeIQ2_XS><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeIQ2_S:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeIQ2_S><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeIQ3_XXS:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeIQ3_XXS><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeIQ3_S:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeIQ3_S><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeIQ1_S:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeIQ1_S><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeQ3_K:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeQ3_K><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeIQ4_XS:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeIQ4_XS><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeQ8_0:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeQ8_0><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeNVFP4:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeNVFP4><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeQ4_K:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeQ4_K><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeQ5_K:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeQ5_K><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    case kGgmlTypeQ6_K:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, kGgmlTypeQ6_K><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
    default:
      MoEPackedFc2Bf16TcKernel<kMaxSubTiles, -1><<<grid, kBlock, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out, uva_down_ptrs, fast_prefill);
      return;
  }
}

template <bool kAligned>
__device__ __forceinline__ uint4 MoEPackedLoadContiguousIq2Input(const __nv_bfloat16* input) {
  if constexpr (kAligned) return __ldg(reinterpret_cast<const uint4*>(input));
  return LoadPacked8(input);
}

template <bool kFc1, int KW, bool kAlignedInput = false, bool kAlignedRecordWindow = false, int MT = 2>
__global__ __launch_bounds__(KW * 32, (kAlignedRecordWindow ? (1024 / (KW * 32)) : 0)) void MoEPackedReluIq2ContiguousKKernel(
    const __nv_bfloat16* input,
    const uint8_t* weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* output) {
  const int tile_index = static_cast<int>(blockIdx.y);
  if (tile_index >= __ldg(d_num_tiles)) return;
  const MoEPackedTile tile = tiles[tile_index];
  const int first = static_cast<int>(blockIdx.z) * 8;
  const int remaining = tile.count - first;
  if (remaining <= 0) return;
  const int count = remaining < 8 ? remaining : 8;
  __shared__ int routes[8];
  __shared__ float reduction[KW][MT * 16][8];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 8) {
    routes[tid] = tid < count ? __ldg(sorted_routes + tile.start_route + first + tid) : 0;
  }
  __syncthreads();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n = kFc1 ? p.inter_size : p.hidden_size;
  const int k = kFc1 ? p.hidden_size : p.inter_size;
  const int64_t row_bytes = kFc1 ? p.gate_row_bytes : p.down_row_bytes;
  const int base = static_cast<int>(blockIdx.x) * (MT * 16);
  const int input_row = kFc1 ? routes[g] / p.k : routes[g];
  const auto* x_row = input + static_cast<int64_t>(input_row) * k;
  const uint8_t* low_rows[MT];
  const uint8_t* high_rows[MT];
  bool valid_low[MT];
  bool valid_high[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int low_row = base + m * 16 + g;
    const int high_row = low_row + 8;
    valid_low[m] = low_row < n;
    valid_high[m] = high_row < n;
    low_rows[m] = weights + (static_cast<int64_t>(tile.expert) * n + (valid_low[m] ? low_row : 0)) * row_bytes;
    high_rows[m] = weights + (static_cast<int64_t>(tile.expert) * n + (valid_high[m] ? high_row : 0)) * row_bytes;
  }
  float acc[MT][4] = {};
  // IQ2 operands and activation fragments share contiguous 64-K partitions.
  // FC1 and FC2 retain their four- and eight-warp FP32 reduction boundaries.
  for (int chunk = warp; chunk < k / 64; chunk += KW) {
    const int offset = chunk * 64 + t * 16;
    const int sb32_idx = offset / 32;
    const int half16 = (offset / 16) & 1;
    const uint4 x0 = g < count ? MoEPackedLoadContiguousIq2Input<kAlignedInput>(x_row + offset) : make_uint4(0, 0, 0, 0);
    const uint4 x1 = g < count ? MoEPackedLoadContiguousIq2Input<kAlignedInput>(x_row + offset + 8) : make_uint4(0, 0, 0, 0);
    const uint32_t x_words[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      uint4 el = make_uint4(0u, 0u, 0u, 0u), eh = el, ol = el, oh = el;
      if (valid_low[m]) {
        uint32_t packed;
        float scale;
        gguf_cuda::LoadIq2SubBlock16Stage<kAlignedRecordWindow>(low_rows[m], sb32_idx, half16, packed, scale);
        gguf_cuda::DecodeIq2StageToBf16(packed, scale, el, eh);
      }
      if (valid_high[m]) {
        uint32_t packed;
        float scale;
        gguf_cuda::LoadIq2SubBlock16Stage<kAlignedRecordWindow>(high_rows[m], sb32_idx, half16, packed, scale);
        gguf_cuda::DecodeIq2StageToBf16(packed, scale, ol, oh);
      }
      const uint32_t el_w[4] = {el.x, el.y, el.z, el.w};
      const uint32_t eh_w[4] = {eh.x, eh.y, eh.z, eh.w};
      const uint32_t ol_w[4] = {ol.x, ol.y, ol.z, ol.w};
      const uint32_t oh_w[4] = {oh.x, oh.y, oh.z, oh.w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        gguf_cuda::MmaBf16(acc[m], el_w[s], ol_w[s], eh_w[s], oh_w[s], x_words[2 * s], x_words[2 * s + 1]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    reduction[warp][m * 16 + g][2 * t] = acc[m][0];
    reduction[warp][m * 16 + g][2 * t + 1] = acc[m][1];
    reduction[warp][m * 16 + g + 8][2 * t] = acc[m][2];
    reduction[warp][m * 16 + g + 8][2 * t + 1] = acc[m][3];
  }
  __syncthreads();
  for (int index = tid; index < MT * 16 * 8; index += KW * 32) {
    const int row = index / 8;
    const int column = index & 7;
    if (column < count && base + row < n) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < KW; ++w) sum += reduction[w][row][column];
      const float exp_scale =
          kFc1 ? (p.gate_up_scales ? __ldg(p.gate_up_scales + tile.expert) : 1.0f)
               : (p.down_scales ? __ldg(p.down_scales + tile.expert) : 1.0f);
      const auto rounded = __float2bfloat16_rn(sum * exp_scale);
      if constexpr (kFc1) {
        const float raw_value = __bfloat162float(rounded);
        const float value =
            p.relu2_softcap > 0.0f ? p.relu2_softcap * tanhf(raw_value / p.relu2_softcap) : raw_value;
        const float positive = value < 0.f ? 0.f : value;
        output[static_cast<int64_t>(routes[column]) * n + base + row] =
            __float2bfloat16_rn(positive * positive);
      } else {
        output[static_cast<int64_t>(routes[column]) * n + base + row] = rounded;
      }
    }
  }
}

template <bool kFc1, int kMaxSubTiles, bool kAlignedInput = false, bool kAlignedWeights = false>
__global__ __launch_bounds__(256, 2) void MoEPackedReluIq2PrefillTcKernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ output) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= __ldg(d_num_tiles)) return;

  constexpr int kWarps = 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunkK = 256;
  constexpr int kChunkU4 = kChunkK / 8;         // 32
  constexpr int kRowStrideU4 = kChunkU4 + 4;    // 36 (bank-conflict-free for LDS.128)
  constexpr int kMaxRoutes = kMaxSubTiles * 8;  // 64

  __shared__ uint4 s_x_u4[kMaxRoutes * kRowStrideU4];
  __shared__ int s_routes[kMaxRoutes];
  __shared__ int s_input_rows[kMaxRoutes];

  const MoEPackedTile tile = tiles[tile_idx];
  const int count = tile.count;
  const int num_subtiles = (count + 7) >> 3;
  const int padded_routes = num_subtiles * 8;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kMaxRoutes) {
    const int r = (tid < count) ? __ldg(&sorted_routes[tile.start_route + tid]) : 0;
    s_routes[tid] = r;
    s_input_rows[tid] = kFc1 ? (r / p.k) : r;
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int n = kFc1 ? p.inter_size : p.hidden_size;
  const int k = kFc1 ? p.hidden_size : p.inter_size;
  const int64_t row_bytes = kFc1 ? p.gate_row_bytes : p.down_row_bytes;

  const int warp_row_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * 16;
  const bool warp_valid = (warp_row_base < n);
  const int low_row = warp_row_base + g;
  const int high_row = low_row + 8;
  const bool valid_low = (low_row < n);
  const bool valid_high = (high_row < n);

  const uint8_t* low_ptr =
      weights + (static_cast<int64_t>(tile.expert) * n + (valid_low ? low_row : 0)) * row_bytes;
  const uint8_t* high_ptr =
      weights + (static_cast<int64_t>(tile.expert) * n + (valid_high ? high_row : 0)) * row_bytes;

  float acc[kMaxSubTiles][4] = {};

  const int total_u4 = padded_routes * kChunkU4;
  for (int k_base = 0; k_base < k; k_base += kChunkK) {
    for (int idx = tid; idx < total_u4; idx += kThreads) {
      const int m = idx >> 5;
      const int u4_col = idx & 31;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (m < count) {
        const __nv_bfloat16* src_ptr =
            input + static_cast<int64_t>(s_input_rows[m]) * k + k_base + (u4_col << 3);
        val = MoEPackedLoadContiguousIq2Input<kAlignedInput>(src_ptr);
      }
      s_x_u4[m * kRowStrideU4 + u4_col] = val;
    }
    __syncthreads();

    if (warp_valid) {
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int offset = k_base + step * 64 + t * 16;
        const int sb32_idx = offset >> 5;
        const int half16 = (offset >> 4) & 1;
        uint4 el = make_uint4(0u, 0u, 0u, 0u), eh = el, ol = el, oh = el;
        if (valid_low) {
          uint32_t packed;
          float scale;
          gguf_cuda::LoadIq2SubBlock16Stage<kAlignedWeights>(low_ptr, sb32_idx, half16, packed, scale);
          gguf_cuda::DecodeIq2StageToBf16(packed, scale, el, eh);
        }
        if (valid_high) {
          uint32_t packed;
          float scale;
          gguf_cuda::LoadIq2SubBlock16Stage<kAlignedWeights>(high_ptr, sb32_idx, half16, packed, scale);
          gguf_cuda::DecodeIq2StageToBf16(packed, scale, ol, oh);
        }
        const uint32_t el_w[4] = {el.x, el.y, el.z, el.w};
        const uint32_t eh_w[4] = {eh.x, eh.y, eh.z, eh.w};
        const uint32_t ol_w[4] = {ol.x, ol.y, ol.z, ol.w};
        const uint32_t oh_w[4] = {oh.x, oh.y, oh.z, oh.w};
        const int u4_base = step * 8 + t * 2;
#pragma unroll
        for (int st = 0; st < kMaxSubTiles; ++st) {
          if (st < num_subtiles) {
            const uint4 x0 = s_x_u4[(st * 8 + g) * kRowStrideU4 + u4_base];
            const uint4 x1 = s_x_u4[(st * 8 + g) * kRowStrideU4 + u4_base + 1];
            const uint32_t x_words[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            // A single MMA accumulator chain over all of K rounds noticeably worse than the warp-split decode
            // kernels; bound each chain to one 64-wide K step and combine the partials with FP32 adds.
            float part[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              gguf_cuda::MmaBf16(part, el_w[s], ol_w[s], eh_w[s], oh_w[s], x_words[2 * s], x_words[2 * s + 1]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[st][i] += part[i];
          }
        }
      }
    }
    if (k_base + kChunkK < k) {
      __syncthreads();
    }
  }

  if (valid_low) {
#pragma unroll
    for (int st = 0; st < kMaxSubTiles; ++st) {
      if (st < num_subtiles) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = st * 8 + 2 * t + h;
          if (m < count) {
            const int route = s_routes[m];
            const float exp_scale =
                kFc1 ? (p.gate_up_scales ? __ldg(p.gate_up_scales + tile.expert) : 1.0f)
                     : (p.down_scales ? __ldg(p.down_scales + tile.expert) : 1.0f);
            const auto write_elem = [&](int out_row, float sum) {
              const auto rounded = __float2bfloat16_rn(sum * exp_scale);
              if constexpr (kFc1) {
                const float raw_value = __bfloat162float(rounded);
                const float value =
                    p.relu2_softcap > 0.0f ? p.relu2_softcap * tanhf(raw_value / p.relu2_softcap) : raw_value;
                const float positive = value < 0.f ? 0.f : value;
                output[static_cast<int64_t>(route) * n + out_row] =
                    __float2bfloat16_rn(positive * positive);
              } else {
                output[static_cast<int64_t>(route) * n + out_row] = rounded;
              }
            };
            write_elem(low_row, acc[st][h]);
            if (valid_high) {
              write_elem(high_row, acc[st][2 + h]);
            }
          }
        }
      }
    }
  }
}

struct MoEPackedPipeDevice {
  bool available{false};
  int sms{0};
  int max_smem{0};
};

// The pipelined kernels need sm_90+ instructions (bulk copies, mbarrier parity waits, griddepcontrol); a kernel image
// JIT-compiled from older PTX would contain empty bodies.
MoEPackedPipeDevice GetMoEPackedPipeDevice() {
  static const bool enabled = ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_DECODE_PIPE", 1) != 0;
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_images;
  MoEPackedPipeDevice dev{};
  if (!enabled || !sm90_images.Get([](int device) {
        return onnxruntime::cuda::DeviceRunsSm90Kernels(
            device, MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeIQ4_NL, kMoEPackedPipeFc2Bufs>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeIQ4_NL, 6>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeIQ4_NL, 4>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ2_0, kMoEPackedPipeFc2Bufs>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ2_0, 6>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ2_0, 4>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ5_0, kMoEPackedPipeFc2Bufs>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ5_0, 6>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ5_0, 4>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ4_K, kMoEPackedPipeFc2Bufs>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ4_K, 6>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ4_K, 4>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ5_K, kMoEPackedPipeFc2Bufs>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ5_K, 6>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ5_K, 4>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ6_K, kMoEPackedPipeFc2Bufs>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ6_K, 6>,
            MoEPackedFc2PipeKernel<gguf_quant::kGgmlTypeQ6_K, 4>,
            MoEPackedFc1PipeKernel<gguf_quant::kGgmlTypeIQ2_S>,
            MoEPackedFc1PipeKernel<gguf_quant::kGgmlTypeIQ3_XXS>,
            MoEPackedFc1PipeKernel<gguf_quant::kGgmlTypeIQ4_XS>,
            MoEPackedFc1PipeKernel<gguf_quant::kGgmlTypeQ4_K>,
            MoEPackedFc1PipeKernel<gguf_quant::kGgmlTypeQ5_K>);
      })) {
    return dev;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) {
    static_cast<void>(cudaGetLastError());
    return MoEPackedPipeDevice{};
  }
  constexpr int kMaxCachedDevices = 16;
  static MoEPackedPipeDevice cached[kMaxCachedDevices]{};
  static std::atomic<uint8_t> state[kMaxCachedDevices]{};
  if (device < kMaxCachedDevices && state[device].load(std::memory_order_acquire) == 2u) {
    return cached[device];
  }
  if (cudaDeviceGetAttribute(&dev.sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&dev.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return MoEPackedPipeDevice{};
  }
  dev.available = dev.sms > 0;
  if (device < kMaxCachedDevices) {
    uint8_t expected = 0u;
    if (state[device].compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
      cached[device] = dev;
      state[device].store(2u, std::memory_order_release);
    }
  }
  return dev;
}

template <typename Kernel>
bool PrepareMoEPackedPipeKernel(Kernel kernel, const MoEPackedPipeDevice& dev, int smem) {
  if (smem > dev.max_smem) return false;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return true;
}

bool CheckMoEPackedFc1PipeGeometry(const MoEPackedParams& params, const void* input,
                                   const uint8_t* gate_bank, const uint8_t* up_bank) {
  using namespace onnxruntime::contrib::gguf_quant;
  if (params.relu_squared) return false;
  const bool iq2s = params.gate_type == kGgmlTypeIQ2_S;
  const bool iq4xs = params.gate_type == kGgmlTypeIQ4_XS;
  const bool q4k = params.gate_type == kGgmlTypeQ4_K;
  const bool q5k = params.gate_type == kGgmlTypeQ5_K;
  const bool iq3xxs = params.gate_type == kGgmlTypeIQ3_XXS;
  const int block_bytes = iq2s ? 82 : (iq4xs ? 136 : (q4k ? 144 : (q5k ? 176 : 98)));
  if ((!iq2s && !iq4xs && !iq3xxs && !q4k && !q5k) || params.up_type != params.gate_type ||
      params.up_row_bytes != params.gate_row_bytes || params.hidden_size % 256 != 0 || params.inter_size % 8 != 0 ||
      params.gate_row_bytes != static_cast<int64_t>(params.hidden_size / 256) * block_bytes ||
      (8 * params.gate_row_bytes) % 16 != 0 ||
      (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(gate_bank) |
         reinterpret_cast<uintptr_t>(up_bank)) &
        15u) != 0)) {
    return false;
  }
  const int64_t default_exp_bytes = static_cast<int64_t>(params.inter_size) * params.gate_row_bytes;
  const int64_t gate_stride = params.gate_exp_stride_bytes > 0 ? params.gate_exp_stride_bytes : default_exp_bytes;
  const int64_t up_stride = params.up_exp_stride_bytes > 0 ? params.up_exp_stride_bytes : default_exp_bytes;
  return ((gate_stride | up_stride) & 15) == 0;
}

bool CheckMoEPackedFc2PipeGeometry(const MoEPackedParams& params, const uint8_t* down_bank) {
  using namespace onnxruntime::contrib::gguf_quant;
  const bool iq4nl = params.down_type == kGgmlTypeIQ4_NL;
  const bool q20 = params.down_type == kGgmlTypeQ2_0;
  const bool q50 = params.down_type == kGgmlTypeQ5_0;
  const bool q4k = params.down_type == kGgmlTypeQ4_K;
  const bool q5k = params.down_type == kGgmlTypeQ5_K;
  const bool q6k = params.down_type == kGgmlTypeQ6_K;
  const bool k_quant = q4k || q5k || q6k;
  if (!iq4nl && !q20 && !q50 && !k_quant) return false;
  if (k_quant && (params.inter_size % 256 != 0)) return false;
  if (!k_quant && (params.inter_size % 64 != 0)) return false;
  const int64_t expected_row_bytes =
      iq4nl ? static_cast<int64_t>(params.inter_size / 32) * 18
            : (q50 ? static_cast<int64_t>(params.inter_size / 32) * 22
                   : (q20 ? static_cast<int64_t>(params.inter_size / 64) * 18
                          : static_cast<int64_t>(params.inter_size / 256) *
                                (q4k ? 144 : (q5k ? 176 : 210))));
  return params.hidden_size % 16 == 0 &&
         params.down_row_bytes == expected_row_bytes &&
         ((reinterpret_cast<uintptr_t>(down_bank) & 15u) == 0) &&
         (static_cast<int64_t>(params.hidden_size) * params.down_row_bytes) % 16 == 0 &&
         (16 * params.down_row_bytes) % 16 == 0;
}

// MoEPackedFc1PipeKernel for the resident tiles of decode; returns false (launching nothing) when the
// shapes, types or alignment do not fit it.
bool LaunchMoEPackedFc1Pipe(cudaStream_t stream, const __nv_bfloat16* input, const uint8_t* gate_bank,
                            const uint8_t* up_bank, const int* sorted_routes, const MoEPackedTile* tiles,
                            const int* d_num_tiles, const MoEPackedParams& params, __nv_bfloat16* fc1_out) {
  using namespace onnxruntime::contrib::gguf_quant;
  if (!CheckMoEPackedFc1PipeGeometry(params, input, gate_bank, up_bank)) return false;
  const MoEPackedPipeDevice dev = GetMoEPackedPipeDevice();
  if (!dev.available) return false;
  static const bool s_pipe_evict_first =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_PIPE_L2_EVICT_FIRST", 1) != 0;
  const bool pipe_evict_first = s_pipe_evict_first;
  const int stage_bytes = static_cast<int>(16 * params.gate_row_bytes);
  auto launch = [&, pipe_evict_first]<int kGateUpType>() -> bool {
    using Type = MoEPackedPipeFc1Type<kGateUpType>;
    const int smem = MoEPackedPipeSmem(stage_bytes, Type::kBufs, Type::kLutBytes).total;
    if (!PrepareMoEPackedPipeKernel(MoEPackedFc1PipeKernel<kGateUpType>, dev, smem)) return false;
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(static_cast<unsigned int>(dev.sms));
    config.blockDim = dim3(kMoEPackedPipeThreads);
    config.dynamicSmemBytes = static_cast<size_t>(smem);
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    if (cudaLaunchKernelEx(&config, MoEPackedFc1PipeKernel<kGateUpType>, input, gate_bank, up_bank, sorted_routes,
                           tiles, d_num_tiles, params, fc1_out, pipe_evict_first) == cudaSuccess) {
      return true;
    }
    static_cast<void>(cudaGetLastError());
    MoEPackedFc1PipeKernel<kGateUpType><<<dev.sms, kMoEPackedPipeThreads, smem, stream>>>(
        input, gate_bank, up_bank, sorted_routes, tiles, d_num_tiles, params, fc1_out, pipe_evict_first);
    return true;
  };
  if (params.gate_type == kGgmlTypeIQ2_S) return launch.template operator()<kGgmlTypeIQ2_S>();
  if (params.gate_type == kGgmlTypeIQ4_XS) return launch.template operator()<kGgmlTypeIQ4_XS>();
  if (params.gate_type == kGgmlTypeQ4_K) return launch.template operator()<kGgmlTypeQ4_K>();
  if (params.gate_type == kGgmlTypeQ5_K) return launch.template operator()<kGgmlTypeQ5_K>();
  return launch.template operator()<kGgmlTypeIQ3_XXS>();
}

// MoEPackedFc2PipeKernel for IQ4_NL and Q2_0 down weights, launched with PDL after FC1 when the driver accepts it.
bool LaunchMoEPackedFc2Pipe(cudaStream_t stream, const __nv_bfloat16* fc1_out, const uint8_t* down_bank,
                            const int* sorted_routes, const MoEPackedTile* tiles, const int* d_num_tiles,
                            const MoEPackedParams& params, __nv_bfloat16* fc2_out) {
  using namespace onnxruntime::contrib::gguf_quant;
  if ((reinterpret_cast<uintptr_t>(fc1_out) & 15u) != 0 || !CheckMoEPackedFc2PipeGeometry(params, down_bank)) {
    return false;
  }
  const MoEPackedPipeDevice dev = GetMoEPackedPipeDevice();
  if (!dev.available) return false;
  static const bool s_pipe_evict_first =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_PIPE_L2_EVICT_FIRST", 1) != 0;
  const bool pipe_evict_first = s_pipe_evict_first;
  const int stage_bytes = static_cast<int>(16 * params.down_row_bytes);
  auto try_launch = [&, pipe_evict_first]<int kDownType, int kBufs>() -> bool {
    constexpr int kLutBytes = (kDownType == kGgmlTypeIQ4_NL) ? (16 * static_cast<int>(sizeof(float))) : 0;
    const int smem = MoEPackedPipeSmem(stage_bytes, kBufs, kLutBytes).total;
    if (!PrepareMoEPackedPipeKernel(MoEPackedFc2PipeKernel<kDownType, kBufs>, dev, smem)) return false;
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(static_cast<unsigned int>(dev.sms));
    config.blockDim = dim3(kMoEPackedPipeThreads);
    config.dynamicSmemBytes = static_cast<size_t>(smem);
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    if (cudaLaunchKernelEx(&config, MoEPackedFc2PipeKernel<kDownType, kBufs>, fc1_out, down_bank, sorted_routes, tiles,
                           d_num_tiles, params, fc2_out, pipe_evict_first) == cudaSuccess) {
      return true;
    }
    // An older driver can reject the programmatic serialization attribute; a plain launch is always correct.
    static_cast<void>(cudaGetLastError());
    MoEPackedFc2PipeKernel<kDownType, kBufs><<<dev.sms, kMoEPackedPipeThreads, smem, stream>>>(
        fc1_out, down_bank, sorted_routes, tiles, d_num_tiles, params, fc2_out, pipe_evict_first);
    return true;
  };
  auto launch_type = [&]<int kDownType>() -> bool {
    return try_launch.template operator()<kDownType, kMoEPackedPipeFc2Bufs>() ||
           try_launch.template operator()<kDownType, 6>() ||
           try_launch.template operator()<kDownType, 4>();
  };
  if (params.down_type == kGgmlTypeIQ4_NL) return launch_type.template operator()<kGgmlTypeIQ4_NL>();
  if (params.down_type == kGgmlTypeQ5_0) return launch_type.template operator()<kGgmlTypeQ5_0>();
  if (params.down_type == kGgmlTypeQ4_K) return launch_type.template operator()<kGgmlTypeQ4_K>();
  if (params.down_type == kGgmlTypeQ5_K) return launch_type.template operator()<kGgmlTypeQ5_K>();
  if (params.down_type == kGgmlTypeQ6_K) return launch_type.template operator()<kGgmlTypeQ6_K>();
  return launch_type.template operator()<kGgmlTypeQ2_0>();
}

// Checks whether both FC1 and FC2 pipe kernels can actually launch for this call on the current device
// (matching LaunchMoEPackedFc1Pipe*, LaunchMoEPackedFc2Pipe* geometry, alignment, and shared-memory checks).
bool CanLaunchMoEPackedAllGpuPipe(const MoEPackedParams& params, const void* input, const uint8_t* gate_weights,
                                  const uint8_t* up_weights, const uint8_t* down_weights) {
  using namespace onnxruntime::contrib::gguf_quant;
  bool can_fc1 = false;
  bool can_fc2 = false;
#ifdef ORT_ENABLE_BLOCKQUANT_SM120
  can_fc1 = CanLaunchMoEPackedFc1PipeNvfp4Sm120(params, input, gate_weights, up_weights);
  can_fc2 = CanLaunchMoEPackedFc2PipeNvfp4Sm120(params, down_weights);
#endif
  if (!can_fc1 && CheckMoEPackedFc1PipeGeometry(params, input, gate_weights, up_weights)) {
    const MoEPackedPipeDevice dev = GetMoEPackedPipeDevice();
    if (dev.available) {
      const int fc1_stage_bytes = static_cast<int>(16 * params.gate_row_bytes);
      auto smem_for = [&](auto tag) {
        using T = MoEPackedPipeFc1Type<decltype(tag)::value>;
        return MoEPackedPipeSmem(fc1_stage_bytes, T::kBufs, T::kLutBytes).total;
      };
      int fc1_smem = smem_for(std::integral_constant<int, kGgmlTypeIQ3_XXS>{});
      if (params.gate_type == kGgmlTypeIQ2_S)
        fc1_smem = smem_for(std::integral_constant<int, kGgmlTypeIQ2_S>{});
      else if (params.gate_type == kGgmlTypeIQ4_XS)
        fc1_smem = smem_for(std::integral_constant<int, kGgmlTypeIQ4_XS>{});
      else if (params.gate_type == kGgmlTypeQ4_K)
        fc1_smem = smem_for(std::integral_constant<int, kGgmlTypeQ4_K>{});
      else if (params.gate_type == kGgmlTypeQ5_K)
        fc1_smem = smem_for(std::integral_constant<int, kGgmlTypeQ5_K>{});
      can_fc1 = fc1_smem <= dev.max_smem;
    }
  }
  if (!can_fc2 && CheckMoEPackedFc2PipeGeometry(params, down_weights)) {
    const MoEPackedPipeDevice dev = GetMoEPackedPipeDevice();
    if (dev.available) {
      const int fc2_lut_bytes = (params.down_type == kGgmlTypeIQ4_NL) ? (16 * static_cast<int>(sizeof(float))) : 0;
      const int fc2_smem = MoEPackedPipeSmem(static_cast<int>(16 * params.down_row_bytes), 4, fc2_lut_bytes).total;
      can_fc2 = fc2_smem <= dev.max_smem;
    }
  }
  return can_fc1 && can_fc2;
}

#if defined(COMPILE_HOPPER_TMA_GEMMS)
bool IsMoEPackedSm90WgmmaType(int type) {
  using namespace gguf_quant;
  switch (type) {
    case kGgmlTypeF32:
    case kGgmlTypeF16:
    case kGgmlTypeBF16:
    case kGgmlTypeQ2_0:
    case kGgmlTypeQ4_0:
    case kGgmlTypeQ5_0:
    case kGgmlTypeQ8_0:
    case kGgmlTypeQ4_K:
    case kGgmlTypeQ5_K:
    case kGgmlTypeQ6_K:
    case kGgmlTypeIQ2_XXS:
    case kGgmlTypeIQ2_XS:
    case kGgmlTypeIQ2_S:
    case kGgmlTypeIQ3_XXS:
    case kGgmlTypeIQ4_NL:
    case kGgmlTypeIQ4_XS:
      return true;
    default:
      return false;
  }
}
#endif

int MoEPackedPrefillTile64MinRoutes() {
  static const int value = ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_PREFILL_TILE64_MIN_ROUTES", 2048);
  return value;
}

bool UseTrellisPrefillTiles(const MoEPackedParams& params, int total_routes) {
  return gguf_quant::IsTrellisMoEAnyType(params.gate_type) && total_routes >= std::max(256, params.num_experts * 6);
}

size_t GetTrellisPrefillPipeWorkspaceBytes(const MoEPackedParams& params, int total_routes) {
  const int min_routes = MoEPackedPrefillTile64MinRoutes();
  const int64_t down_stride = static_cast<int64_t>(params.hidden_size) * params.down_row_bytes;
  if (!UseTrellisPrefillTiles(params, total_routes) || min_routes <= 0 || total_routes < min_routes ||
      params.borrowed_weights != nullptr || (down_stride & 15) != 0 ||
      gguf_quant::IsCptcVarType(params.gate_type)) {
    return 0;
  }
  size_t act_elem_bytes;
  if (MoEPackedCptcSupported(params) && MoEPackedCptcPrefillPipeEnabled()) {
    act_elem_bytes = sizeof(int8_t);
  } else if (MoEPackedExl3Supported(params) && MoEPackedExl3PrefillPipeEnabled()) {
    act_elem_bytes = sizeof(half);
  } else {
    return 0;
  }

  const int tiles = std::min((total_routes + 63) / 64 + params.num_experts, total_routes);
  const size_t tile_rows = static_cast<size_t>(tiles) * 64;
  const size_t full_bytes = AlignUpWorkspace(tile_rows * params.inter_size, act_elem_bytes) +
                            AlignUpWorkspace(tile_rows * (params.inter_size / 128), sizeof(float));
  // FC2 runs the pipelined tiles in batches that fit this staging buffer, so cap it to keep large prefills from
  // reserving memory for every tile. 512 bytes cover the 256-byte alignment of both regions.
  static const size_t staging_budget_bytes = static_cast<size_t>(std::max<int64_t>(
      0, ParseEnvironmentVariableWithDefault<int64_t>("ORT_MOE_TRELLIS_PREFILL_STAGING_BYTES", int64_t{64} << 20)));
  const size_t per_tile_bytes = size_t{64} * params.inter_size * act_elem_bytes +
                                static_cast<size_t>(params.inter_size / 128) * 64 * sizeof(float);
  return std::min(full_bytes, std::max(staging_budget_bytes, per_tile_bytes + 512));
}

template <typename CudaT>
Status DispatchMoEPackedCuda(
    cudaStream_t stream,
    const CudaT* input,
    const void* router_probs,
    const uint8_t* gate_weights,
    const uint8_t* up_weights,
    const uint8_t* down_weights,
    const MoEPackedParams& params,
    void* workspace,
    CudaT* output,
    const int64_t* d_active_rows = nullptr) {
  ORT_RETURN_IF_NOT(params.num_rows >= 0 && params.num_rows <= kMoEPackedMaxChunkRows &&
                        params.hidden_size > 0 && params.hidden_size <= kMoEPackedMaxDimension &&
                        params.inter_size > 0 && params.inter_size <= kMoEPackedMaxDimension &&
                        params.hidden_size % 32 == 0 && params.inter_size % 32 == 0 &&
                        params.num_experts > 0 && params.num_experts <= kMoEPackedMaxExperts &&
                        params.k > 0 && params.k <= 32 && params.k <= params.num_experts &&
                        (params.router_weights || params.sigmoid_routing || params.k <= kMoEPackedMaxK),
                    "MoEPacked parameters exceed the supported CUDA index range");
  if (params.num_rows == 0) return Status::OK();
  const int total_routes = params.num_rows * params.k;
  constexpr bool kIsBf16 = std::is_same<CudaT, __nv_bfloat16>::value;
  const bool is_exl3 = gguf_quant::IsTrellisMoEAnyType(params.gate_type);
  const bool use_tensor_cores = kIsBf16 && params.bf16_tc_supported && !is_exl3;
  static const bool use_allgpu_fused_topk =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_ALLGPU_FUSED_TOPK", 1) != 0;
  static const bool use_allgpu_pipe =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_ALLGPU_PIPE", 1) != 0;
  static const bool use_allgpu_finalize_pdl =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_ALLGPU_FINALIZE_PDL", 1) != 0;
  static const int allgpu_pipe_max_routes =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_ALLGPU_PIPE_MAX_ROUTES", 384);
  const bool allgpu_pipe_eligible =
      use_allgpu_pipe && use_tensor_cores && params.num_experts >= 128 &&
      CanLaunchMoEPackedAllGpuPipe(params, input, gate_weights, up_weights, down_weights);
  const int decode_max_routes = allgpu_pipe_eligible ? std::max(128, allgpu_pipe_max_routes) : 128;
  const bool use_prefill_tiles = use_tensor_cores && (total_routes > decode_max_routes);
  // 32/64-route chunked-K EXL3 prefill kernel pays off once average routes per expert approaches a full 8-route tile.
  const bool use_exl3_prefill_tiles = UseTrellisPrefillTiles(params, total_routes);
  const int prefill_tile64_min_routes = MoEPackedPrefillTile64MinRoutes();
  static const int trellis_prefill_128_min_routes =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_TRELLIS_PREFILL_128_MIN_ROUTES", 8192);
  const bool use_exl3_prefill_64 =
      use_exl3_prefill_tiles && (prefill_tile64_min_routes > 0) && (total_routes >= prefill_tile64_min_routes);
  const size_t trellis_fc2_prep_bytes =
      use_exl3_prefill_64 && (reinterpret_cast<uintptr_t>(down_weights) & 15u) == 0
          ? GetTrellisPrefillPipeWorkspaceBytes(params, total_routes)
          : 0;
  // Variable-rate CPTC has no paired 128-route accumulator, so it stays on 64-route tiles.
  const bool use_exl3_prefill_128 =
      use_exl3_prefill_64 && trellis_fc2_prep_bytes == 0 && !gguf_quant::IsCptcVarType(params.gate_type) &&
      (trellis_prefill_128_min_routes > 0) && (total_routes >= trellis_prefill_128_min_routes);
  const bool use_relu_iq2_prefill_64 =
      use_prefill_tiles && params.relu_squared &&
      params.gate_type == gguf_quant::kGgmlTypeIQ2_XXS &&
      params.down_type == gguf_quant::kGgmlTypeIQ2_XXS;
  const bool use_general_prefill_64 =
      use_prefill_tiles && !use_relu_iq2_prefill_64 &&
      (prefill_tile64_min_routes > 0) && (total_routes >= prefill_tile64_min_routes);
#ifdef ORT_ENABLE_BLOCKQUANT_SM120
  static const int prefill_tile128_min_routes =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_PREFILL_TILE128_MIN_ROUTES", 8192);
  const bool use_nvfp4_prefill_128 =
      use_general_prefill_64 &&
      params.gate_type == gguf_quant::kGgmlTypeNVFP4 &&
      params.up_type == gguf_quant::kGgmlTypeNVFP4 &&
      params.down_type == gguf_quant::kGgmlTypeNVFP4 &&
      (prefill_tile128_min_routes > 0) && (total_routes >= prefill_tile128_min_routes) &&
      IsMoEPackedMxf4Sm120Available() &&
      (params.hidden_size & 63) == 0 && (params.inter_size & 63) == 0 &&
      (params.gate_row_bytes & 3) == 0 && (params.up_row_bytes & 3) == 0 && (params.down_row_bytes & 3) == 0 &&
      ((reinterpret_cast<uintptr_t>(gate_weights) | reinterpret_cast<uintptr_t>(up_weights) |
        reinterpret_cast<uintptr_t>(down_weights)) &
       3u) == 0;
#else
  const bool use_nvfp4_prefill_128 = false;
#endif
#if defined(COMPILE_HOPPER_TMA_GEMMS)
  bool use_sm90_wgmma_prefill = false;
  // WGMMA 128-route tiles need sufficient per-expert route density (>=48 routes/expert on average)
  // to amortize their 82 KB shared-memory footprint over the lighter SM80 32/64-route tiles.
  if (use_prefill_tiles && total_routes > 640 && total_routes >= params.num_experts * 48 &&
      params.sm90_wgmma_supported &&
      !params.relu_squared && !params.situ_activation &&
      params.gate_up_scales == nullptr && params.down_scales == nullptr &&
      params.expert_to_slot == nullptr && params.physical_slots <= 0 &&
      params.borrowed_weights == nullptr &&
      (params.gate_exp_stride_bytes == 0 ||
       params.gate_exp_stride_bytes == params.inter_size * params.gate_row_bytes) &&
      (params.up_exp_stride_bytes == 0 ||
       params.up_exp_stride_bytes == params.inter_size * params.up_row_bytes) &&
      params.hidden_size % 128 == 0 && params.inter_size % 128 == 0 &&
      IsMoEPackedSm90WgmmaType(params.gate_type) && IsMoEPackedSm90WgmmaType(params.up_type) &&
      IsMoEPackedSm90WgmmaType(params.down_type)) {
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamIsCapturing(stream, &capture_status)));
    use_sm90_wgmma_prefill = capture_status == cudaStreamCaptureStatusNone;
  }
#else
  constexpr bool use_sm90_wgmma_prefill = false;
#endif
  const int max_tiles = use_relu_iq2_prefill_64
                            ? ((total_routes + 63) / 64 + params.num_experts)
                            : (use_prefill_tiles
                                   ? ((total_routes + 31) / 32 + params.num_experts)
                                   : ((total_routes <= 128) ? total_routes : ((total_routes + 7) / 8 + params.num_experts)));
  const int actual_max_tiles =
      (use_relu_iq2_prefill_64 || use_prefill_tiles) ? ((total_routes + 63) / 64 + params.num_experts) : max_tiles;
  (void)actual_max_tiles;
  // Compact tile descriptors each contain at least one route. Keep workspace offsets unchanged.
  const int launch_tiles = std::min(
      (use_nvfp4_prefill_128 || use_sm90_wgmma_prefill || use_exl3_prefill_128)
          ? ((total_routes + 127) / 128 + params.num_experts)
          : ((use_general_prefill_64 || use_exl3_prefill_64)
                 ? ((total_routes + 63) / 64 + params.num_experts)
                 : (use_exl3_prefill_tiles ? ((total_routes + 31) / 32 + params.num_experts) : max_tiles)),
      total_routes);

  uint8_t* ws_ptr = static_cast<uint8_t*>(workspace);
  float* topk_scales = reinterpret_cast<float*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(total_routes, sizeof(float));

  int* topk_indices = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(total_routes, sizeof(int));

  int* sorted_routes = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(total_routes, sizeof(int));

  MoEPackedTile* tiles = reinterpret_cast<MoEPackedTile*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(max_tiles, sizeof(MoEPackedTile));

  int* d_num_tiles = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(sizeof(int));

  CudaT* fc1_out = reinterpret_cast<CudaT*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(SafeInt<size_t>(total_routes) * params.inter_size, sizeof(CudaT));

  CudaT* fc2_out = reinterpret_cast<CudaT*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(SafeInt<size_t>(total_routes) * params.hidden_size, sizeof(CudaT));
  void* q_act_ws = ws_ptr;
  (void)q_act_ws;

  const bool can_fuse_topk_tiles =
      use_allgpu_fused_topk && params.expert_to_slot == nullptr && params.physical_slots <= 0 &&
      !params.sigmoid_routing && !params.router_weights && !params.router_is_float &&
      (params.num_experts == 512 || params.num_experts == 256) && !use_prefill_tiles && !use_exl3_prefill_tiles &&
      !use_relu_iq2_prefill_64 &&
      params.num_rows <= 32 && params.k <= kMoEPackedMaxK && total_routes <= 512;

  const bool can_fuse_sigmoid128_tiles =
      use_allgpu_fused_topk && params.expert_to_slot == nullptr && params.physical_slots <= 0 &&
      params.sigmoid_routing && !params.router_weights &&
      params.num_experts == 128 && !use_prefill_tiles && !use_exl3_prefill_tiles && !use_relu_iq2_prefill_64 &&
      params.num_rows <= 16 && params.k <= 8 && total_routes <= 128;

  if (can_fuse_sigmoid128_tiles) {
    static onnxruntime::cuda::CudaPerDeviceFlag sm90_fused_sig128;
    const bool use_pdl = sm90_fused_sig128.Get([](int device) {
      return onnxruntime::cuda::DeviceRunsSm90Kernels(
          device, MoEPackedSigmoidBias128AndBuildTiles8Kernel<float>,
          MoEPackedSigmoidBias128AndBuildTiles8Kernel<CudaT>);
    });
    auto launch_sig128 = [&]<typename LogitT>(const LogitT* rp_ptr) {
      if (use_pdl) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(1);
        cfg.blockDim = dim3(512);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(&cfg, MoEPackedSigmoidBias128AndBuildTiles8Kernel<LogitT>,
                               rp_ptr, params.router_bias, topk_scales, topk_indices,
                               params.num_rows, params.k, params.normalize_routing_weights,
                               params.routed_scaling_factor, params.routing_epsilon,
                               sorted_routes, tiles, d_num_tiles) == cudaSuccess) {
          return;
        }
        static_cast<void>(cudaGetLastError());
      }
      MoEPackedSigmoidBias128AndBuildTiles8Kernel<LogitT><<<1, 512, 0, stream>>>(
          rp_ptr, params.router_bias, topk_scales, topk_indices,
          params.num_rows, params.k, params.normalize_routing_weights,
          params.routed_scaling_factor, params.routing_epsilon,
          sorted_routes, tiles, d_num_tiles);
    };
    if (params.router_is_float) {
      launch_sig128(static_cast<const float*>(router_probs));
    } else {
      launch_sig128(static_cast<const CudaT*>(router_probs));
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  } else if (can_fuse_topk_tiles) {
    auto launch_fused_topk = [&]<int kExperts>() {
      static onnxruntime::cuda::CudaPerDeviceFlag sm90_fused_topk;
      const bool use_pdl = sm90_fused_topk.Get([](int device) {
        return onnxruntime::cuda::DeviceRunsSm90Kernels(
            device, MoEPackedSoftmaxTopKAndBuildTiles8Kernel<CudaT, kExperts>);
      });
      bool launched = false;
      if (use_pdl) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(1);
        cfg.blockDim = dim3(kExperts);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(&cfg, MoEPackedSoftmaxTopKAndBuildTiles8Kernel<CudaT, kExperts>,
                               static_cast<const CudaT*>(router_probs), topk_scales, topk_indices,
                               params.num_rows, params.k, params.normalize_routing_weights,
                               sorted_routes, tiles, d_num_tiles, d_active_rows) == cudaSuccess) {
          launched = true;
        } else {
          static_cast<void>(cudaGetLastError());
        }
      }
      if (!launched) {
        MoEPackedSoftmaxTopKAndBuildTiles8Kernel<CudaT, kExperts><<<1, kExperts, 0, stream>>>(
            static_cast<const CudaT*>(router_probs), topk_scales, topk_indices,
            params.num_rows, params.k, params.normalize_routing_weights,
            sorted_routes, tiles, d_num_tiles, d_active_rows);
      }
    };
    if (params.num_experts == 256) {
      launch_fused_topk.template operator()<256>();
    } else {
      launch_fused_topk.template operator()<512>();
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  } else {
    // Select internally from full scores, sigmoid+bias routing, or retain legacy softmax routing when mixing values are absent.
    const dim3 route_grid(static_cast<unsigned int>((params.num_rows + 7) / 8));
    if (params.sigmoid_routing && !params.router_weights) {
      const auto route_sig = [&](const auto* logits) {
        return DispatchSigmoidBiasRouting(
            logits, params.router_bias, topk_indices, topk_scales,
            params.num_rows, params.num_experts, params.k, params.normalize_routing_weights,
            params.routed_scaling_factor, params.routing_epsilon, stream);
      };
      ORT_RETURN_IF_ERROR(CUDA_CALL(params.router_is_float ? route_sig(static_cast<const float*>(router_probs))
                                                           : route_sig(static_cast<const CudaT*>(router_probs))));
    } else if (params.router_weights) {
      const auto route = [&](const auto* scores) {
        using RoutingT = std::remove_const_t<std::remove_pointer_t<decltype(scores)>>;
        return DispatchFullScoreRouting(
            scores, static_cast<const RoutingT*>(params.router_weights), topk_indices, topk_scales,
            params.num_rows, params.num_experts, params.k, params.normalize_routing_weights,
            params.routed_scaling_factor, params.routing_epsilon, stream);
      };
      ORT_RETURN_IF_ERROR(CUDA_CALL(params.router_is_float ? route(static_cast<const float*>(router_probs))
                                                           : route(static_cast<const CudaT*>(router_probs))));
    } else if (params.router_is_float) {
      MoEPackedSoftmaxTopKGenericKernel<float><<<route_grid, 256, 0, stream>>>(
          static_cast<const float*>(router_probs), topk_scales, topk_indices,
          params.num_rows, params.num_experts, params.k, params.normalize_routing_weights);
    } else if (params.num_experts == 512) {
      MoEPackedSoftmaxTopK512Kernel<CudaT><<<route_grid, 256, 0, stream>>>(
          static_cast<const CudaT*>(router_probs), topk_scales, topk_indices,
          params.num_rows, params.k, params.normalize_routing_weights);
    } else {
      MoEPackedSoftmaxTopKGenericKernel<CudaT><<<route_grid, 256, 0, stream>>>(
          static_cast<const CudaT*>(router_probs), topk_scales, topk_indices,
          params.num_rows, params.num_experts, params.k,
          params.normalize_routing_weights);
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    // 2. Build expert-grouped tiles (128 routes for native large prefill, 64 or 32 otherwise, 8 for decode).
    if (params.expert_to_slot != nullptr) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(onnxruntime::contrib::cuda::LaunchQMoERemapExpertIndicesInPlace(
          topk_indices, params.expert_to_slot, static_cast<int>(total_routes), stream)));
    }
    const int tile_expert_bound = params.physical_slots > 0 ? params.physical_slots : params.num_experts;
    if (use_nvfp4_prefill_128 || use_sm90_wgmma_prefill || use_exl3_prefill_128) {
      BuildMoEPackedTilesKernel<128><<<1, 512, 0, stream>>>(
          topk_indices, total_routes, tile_expert_bound, sorted_routes, tiles, d_num_tiles);
    } else if (use_relu_iq2_prefill_64 || use_general_prefill_64 || use_exl3_prefill_64) {
      BuildMoEPackedTilesKernel<64><<<1, 512, 0, stream>>>(
          topk_indices, total_routes, tile_expert_bound, sorted_routes, tiles, d_num_tiles);
    } else if (use_prefill_tiles || use_exl3_prefill_tiles) {
      BuildMoEPackedTilesKernel<32><<<1, 512, 0, stream>>>(
          topk_indices, total_routes, tile_expert_bound, sorted_routes, tiles, d_num_tiles);
    } else {
      BuildMoEPackedTilesKernel<8><<<1, 512, 0, stream>>>(
          topk_indices, total_routes, tile_expert_bound, sorted_routes, tiles, d_num_tiles);
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  }

  if (is_exl3) {
    ORT_RETURN_IF_ERROR(LaunchMoEPackedExl3Tiles<CudaT>(
        stream, input, gate_weights, up_weights, down_weights, sorted_routes, tiles, d_num_tiles, launch_tiles,
        params, fc1_out, fc2_out, nullptr, nullptr, nullptr, use_exl3_prefill_tiles, use_exl3_prefill_64,
        use_exl3_prefill_128, trellis_fc2_prep_bytes != 0 ? q_act_ws : nullptr,
        trellis_fc2_prep_bytes));
  } else if (use_tensor_cores) {
    if constexpr (kIsBf16) {
      if (use_sm90_wgmma_prefill) {
#if defined(COMPILE_HOPPER_TMA_GEMMS)
        ORT_RETURN_IF_ERROR(CUDA_CALL(LaunchMoEPackedSm90WgmmaPrefillCuda(
            stream, launch_tiles, input, gate_weights, up_weights, down_weights,
            sorted_routes, tiles, d_num_tiles, params, fc1_out, fc2_out)));
#endif
      } else if (params.relu_squared && params.gate_type == gguf_quant::kGgmlTypeIQ2_XXS &&
                 params.down_type == gguf_quant::kGgmlTypeIQ2_XXS) {
        const bool aligned_input = (reinterpret_cast<uintptr_t>(input) & 15u) == 0 && params.hidden_size % 8 == 0;
        const bool aligned_gate = (reinterpret_cast<uintptr_t>(gate_weights) & 1u) == 0;
        const bool aligned_fc1_out = (reinterpret_cast<uintptr_t>(fc1_out) & 15u) == 0 && params.inter_size % 8 == 0;
        const bool aligned_down = (reinterpret_cast<uintptr_t>(down_weights) & 1u) == 0;
        if (use_prefill_tiles) {
          const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 127) / 128),
                              static_cast<unsigned int>(launch_tiles));
          if (aligned_input && aligned_gate) {
            MoEPackedReluIq2PrefillTcKernel<true, 8, true, true><<<fc1_grid, 256, 0, stream>>>(
                input, gate_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          } else if (aligned_input) {
            MoEPackedReluIq2PrefillTcKernel<true, 8, true, false><<<fc1_grid, 256, 0, stream>>>(
                input, gate_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          } else if (aligned_gate) {
            MoEPackedReluIq2PrefillTcKernel<true, 8, false, true><<<fc1_grid, 256, 0, stream>>>(
                input, gate_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          } else {
            MoEPackedReluIq2PrefillTcKernel<true, 8, false, false><<<fc1_grid, 256, 0, stream>>>(
                input, gate_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          }
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
          const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 127) / 128),
                              static_cast<unsigned int>(launch_tiles));
          if (aligned_fc1_out && aligned_down) {
            MoEPackedReluIq2PrefillTcKernel<false, 8, true, true><<<fc2_grid, 256, 0, stream>>>(
                fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
          } else if (aligned_down) {
            MoEPackedReluIq2PrefillTcKernel<false, 8, false, true><<<fc2_grid, 256, 0, stream>>>(
                fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
          } else {
            MoEPackedReluIq2PrefillTcKernel<false, 8, false, false><<<fc2_grid, 256, 0, stream>>>(
                fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
          }
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
        } else {
          const bool narrow_fc1 = params.num_rows == 8 && aligned_input;
          const int fc1_columns = narrow_fc1 ? 16 : 32;
          const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + fc1_columns - 1) / fc1_columns),
                              static_cast<unsigned int>(launch_tiles), 1u);
          if (narrow_fc1 && aligned_gate) {
            MoEPackedReluIq2ContiguousKKernel<true, 4, true, true, 1><<<fc1_grid, 128, 0, stream>>>(
                input, gate_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          } else if (narrow_fc1) {
            MoEPackedReluIq2ContiguousKKernel<true, 4, true, false, 1><<<fc1_grid, 128, 0, stream>>>(
                input, gate_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          } else if (aligned_input && aligned_gate) {
            MoEPackedReluIq2ContiguousKKernel<true, 4, true, true><<<fc1_grid, 128, 0, stream>>>(
                input, gate_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          } else if (aligned_input) {
            MoEPackedReluIq2ContiguousKKernel<true, 4, true, false><<<fc1_grid, 128, 0, stream>>>(
                input, gate_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          } else {
            MoEPackedReluIq2ContiguousKKernel<true, 4><<<fc1_grid, 128, 0, stream>>>(
                input, gate_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          }
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
          const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 31) / 32),
                              static_cast<unsigned int>(launch_tiles), 1u);
          if (aligned_fc1_out && aligned_down) {
            MoEPackedReluIq2ContiguousKKernel<false, 8, true, true><<<fc2_grid, 256, 0, stream>>>(
                fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
          } else if (aligned_down) {
            MoEPackedReluIq2ContiguousKKernel<false, 8, false, true><<<fc2_grid, 256, 0, stream>>>(
                fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
          } else {
            MoEPackedReluIq2ContiguousKKernel<false, 8><<<fc2_grid, 256, 0, stream>>>(
                fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
          }
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
        }
      } else {
        // 3. Tensor-Core FC1 (native SM120a mxf4nvf4 or 64-ch BF16 TC in prefill, Pipe or 8-ch Warp-K-Split in decode)
        if (use_general_prefill_64) {
          bool ran_sm120 = false;
#ifdef ORT_ENABLE_BLOCKQUANT_SM120
          if (params.gate_type == gguf_quant::kGgmlTypeNVFP4 && params.up_type == gguf_quant::kGgmlTypeNVFP4) {
            ran_sm120 = LaunchMoEPackedFc1Mxf4Sm120(
                stream, use_nvfp4_prefill_128 ? 16 : 8, launch_tiles, input, gate_weights, up_weights, sorted_routes,
                tiles, d_num_tiles, params, q_act_ws, fc1_out);
          }
#endif
          // The BF16 fallback stages at most 64 routes per tile.
          ORT_RETURN_IF(use_nvfp4_prefill_128 && !ran_sm120,
                        "MoEPacked 128-route NVFP4 prefill tiles require the native SM120 FC1 kernel");
          if (!ran_sm120) {
            const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 63) / 64),
                                static_cast<unsigned int>(launch_tiles));
            LaunchMoEPackedFc1Bf16TcDispatch<8>(
                stream, fc1_grid, input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          }
        } else if (use_prefill_tiles) {
          bool ran_sm120 = false;
#ifdef ORT_ENABLE_BLOCKQUANT_SM120
          if (params.gate_type == gguf_quant::kGgmlTypeNVFP4 && params.up_type == gguf_quant::kGgmlTypeNVFP4) {
            ran_sm120 = LaunchMoEPackedFc1Mxf4Sm120(
                stream, 4, launch_tiles, input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params,
                q_act_ws, fc1_out);
          }
#endif
          if (!ran_sm120) {
            const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 63) / 64),
                                static_cast<unsigned int>(launch_tiles));
            LaunchMoEPackedFc1Bf16TcDispatch<4>(
                stream, fc1_grid, input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          }
        } else {
          bool ran_pipe = false;
          if (use_allgpu_pipe) {
#ifdef ORT_ENABLE_BLOCKQUANT_SM120
            ran_pipe = LaunchMoEPackedFc1PipeNvfp4Sm120(
                stream, input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
#endif
            if (!ran_pipe) {
              ran_pipe = LaunchMoEPackedFc1Pipe(
                  stream, input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
            }
          }
          if (!ran_pipe) {
            const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 7) / 8),
                                static_cast<unsigned int>(launch_tiles));
            LaunchMoEPackedFc1DecodeBf16TcDispatch(
                stream, fc1_grid, input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
          }
        }
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

        // 4. Tensor-Core FC2 (native SM120a mxf4nvf4 or 128-ch BF16 TC in prefill, Pipe or 16-ch Warp-K-Split in decode)
        if (use_general_prefill_64) {
          bool ran_sm120 = false;
#ifdef ORT_ENABLE_BLOCKQUANT_SM120
          if (params.down_type == gguf_quant::kGgmlTypeNVFP4) {
            ran_sm120 = LaunchMoEPackedFc2Mxf4Sm120(
                stream, use_nvfp4_prefill_128 ? 16 : 8, launch_tiles, fc1_out, down_weights, sorted_routes, tiles,
                d_num_tiles, params, q_act_ws, fc2_out);
          }
#endif
          ORT_RETURN_IF(use_nvfp4_prefill_128 && !ran_sm120,
                        "MoEPacked 128-route NVFP4 prefill tiles require the native SM120 FC2 kernel");
          if (!ran_sm120) {
            const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 127) / 128),
                                static_cast<unsigned int>(launch_tiles));
            LaunchMoEPackedFc2Bf16TcDispatch<8>(
                stream, fc2_grid, fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
          }
        } else if (use_prefill_tiles) {
          bool ran_sm120 = false;
#ifdef ORT_ENABLE_BLOCKQUANT_SM120
          if (params.down_type == gguf_quant::kGgmlTypeNVFP4) {
            ran_sm120 = LaunchMoEPackedFc2Mxf4Sm120(
                stream, 4, launch_tiles, fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params,
                q_act_ws, fc2_out);
          }
#endif
          if (!ran_sm120) {
            const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 127) / 128),
                                static_cast<unsigned int>(launch_tiles));
            LaunchMoEPackedFc2Bf16TcDispatch<4>(
                stream, fc2_grid, fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
          }
        } else {
          bool ran_pipe = false;
          if (use_allgpu_pipe) {
#ifdef ORT_ENABLE_BLOCKQUANT_SM120
            ran_pipe = LaunchMoEPackedFc2PipeNvfp4Sm120(
                stream, fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
#endif
            if (!ran_pipe) {
              ran_pipe = LaunchMoEPackedFc2Pipe(
                  stream, fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
            }
          }
          if (!ran_pipe) {
            const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 15) / 16),
                                static_cast<unsigned int>(launch_tiles));
            LaunchMoEPackedFc2DecodeBf16TcDispatch(
                stream, fc2_grid, fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
          }
        }
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      }
    }
  } else {
    // Keep staging within CUDA's default shared-memory limit; larger shapes read activations directly.
    constexpr size_t kMaxStagingBytes = 48 * 1024;
    const size_t fc1_smem = SafeInt<size_t>(8) * params.hidden_size * sizeof(CudaT);
    const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 7) / 8), static_cast<unsigned int>(launch_tiles));
    if (fc1_smem <= kMaxStagingBytes) {
      MoEPackedFc1SwiGLUSimtKernel<CudaT, true><<<fc1_grid, 256, fc1_smem, stream>>>(
          input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
    } else {
      MoEPackedFc1SwiGLUSimtKernel<CudaT, false><<<fc1_grid, 256, 0, stream>>>(
          input, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params, fc1_out);
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

    const size_t fc2_smem = SafeInt<size_t>(8) * params.inter_size * sizeof(CudaT);
    const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 7) / 8), static_cast<unsigned int>(launch_tiles));
    if (fc2_smem <= kMaxStagingBytes) {
      MoEPackedFc2SimtKernel<CudaT, true><<<fc2_grid, 256, fc2_smem, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
    } else {
      MoEPackedFc2SimtKernel<CudaT, false><<<fc2_grid, 256, 0, stream>>>(
          fc1_out, down_weights, sorted_routes, tiles, d_num_tiles, params, fc2_out);
    }
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  }

  // IO-bound output may only be element-aligned.
  if ((params.hidden_size & 7) == 0 && (reinterpret_cast<uintptr_t>(output) & 15u) == 0) {
    const int vec_cols = params.hidden_size >> 3;
    const dim3 fin_grid(static_cast<unsigned int>((vec_cols + 255) / 256),
                        static_cast<unsigned int>(params.num_rows));
    bool fin_launched = false;
    const int finalize_pdl_max_routes = std::max(kMoEPackedMaxDecodeRoutes, decode_max_routes);
    if (use_allgpu_finalize_pdl && total_routes <= finalize_pdl_max_routes && params.k <= kMoEPackedMaxK) {
      static onnxruntime::cuda::CudaPerDeviceFlag sm90_fin_pdl;
      if (sm90_fin_pdl.Get([](int device) {
            return onnxruntime::cuda::DeviceRunsSm90Kernels(device, MoEPackedFinalizeVec8Kernel<CudaT, false, true>);
          })) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = fin_grid;
        cfg.blockDim = dim3(256);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(&cfg, MoEPackedFinalizeVec8Kernel<CudaT, false, true>,
                               fc2_out, topk_scales, params.num_rows, params.hidden_size, params.k, output,
                               can_fuse_topk_tiles ? d_active_rows : nullptr) ==
            cudaSuccess) {
          fin_launched = true;
        } else {
          static_cast<void>(cudaGetLastError());
        }
      }
    }
    if (!fin_launched) {
      MoEPackedFinalizeVec8Kernel<CudaT><<<fin_grid, 256, 0, stream>>>(
          fc2_out, topk_scales, params.num_rows, params.hidden_size, params.k, output,
          can_fuse_topk_tiles ? d_active_rows : nullptr);
    }
  } else {
    const dim3 fin_grid(static_cast<unsigned int>((params.hidden_size + 255) / 256),
                        static_cast<unsigned int>(params.num_rows));
    MoEPackedFinalizeKernel<CudaT><<<fin_grid, 256, 0, stream>>>(
        fc2_out, topk_scales, params.num_rows, params.hidden_size, params.k, output,
        can_fuse_topk_tiles ? d_active_rows : nullptr);
  }
  return CUDA_CALL(cudaGetLastError());
}

// Workspace slot (in the 256-byte padding of the cold-count slot) with a bit per decode row that has a cold route; the
// other rows' CPU partial sums are zero, so the finalize does not read them over PCIe.
__device__ __forceinline__ int* MoEPackedColdRowsSlot(int* d_cold_count) { return d_cold_count + 48; }
__device__ __forceinline__ const int* MoEPackedColdRowsSlot(const int* d_cold_count) { return d_cold_count + 48; }
// Per-peer routed counts live in the same 256-byte cold-count slot (ints 32..38), between the wait-done flag (int 16)
// and the cold-row mask (int 48).
static_assert(kMaxMoEPackedPeerDevices <= 16, "MoEPacked peer counts must fit between the wait flag and cold-row mask");
__host__ __device__ __forceinline__ int* MoEPackedPeerCountSlot(int* d_cold_count) { return d_cold_count + 32; }
__host__ __device__ __forceinline__ const int* MoEPackedPeerCountSlot(const int* d_cold_count) {
  return d_cold_count + 32;
}

// Copies the first `rows` rows of `input` into the pinned host buffer the CPU experts read, with `threads` threads
// numbered `t0`, then (with `fence`) fences so the copy is visible to the host before any later doorbell write.
template <typename CudaT>
__device__ __forceinline__ void MoEPackedCopyInputToHost(const CudaT* __restrict__ input, MoEPackedDecodePinned* pinned,
                                                         int rows, int hidden_size, int t0, int threads,
                                                         bool fence = true) {
  const int total_elems = rows * hidden_size;
  const uint16_t* src_u16 = reinterpret_cast<const uint16_t*>(input);
  // I/O-bound inputs may only be element-aligned.
  if ((total_elems & 7) == 0 && (reinterpret_cast<uintptr_t>(input) & 15u) == 0) {
    const int total_u4 = total_elems >> 3;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_u16);
    uint4* dst_u4 = reinterpret_cast<uint4*>(pinned->host_input);
    for (int idx = t0; idx < total_u4; idx += threads) {
      dst_u4[idx] = src_u4[idx];
    }
  } else {
    for (int idx = t0; idx < total_elems; idx += threads) {
      pinned->host_input[idx] = src_u16[idx];
    }
  }
  if (fence) __threadfence_system();
}

// Routes the decode rows: resident experts (tiles for the GPU), PCIe UVA experts (tiles read over the bus) and cold
// experts (a list for the CPU experts), then rings the CPU doorbell. The doorbell is rung as soon as the cold list
// and the input rows are in pinned memory; the GPU tiles are built after it, while the CPU experts already run.
// With kFusedTopK the kernel also computes the softmax + top-10 over the 512 router logits (one warp per active row,
// the same arithmetic as MoEPackedSoftmaxTopK512Kernel) while the other warps copy the input rows to the host.
template <int kTileRoutes, typename CudaT, bool kFusedTopK = false>
__global__ __launch_bounds__(512) void MoEPackedOffloadClassifyAndBuildTilesKernel(
    const CudaT* __restrict__ input,
    float* __restrict__ topk_scales,
    int* __restrict__ topk_indices,
    const int* __restrict__ expert_to_slot,
    const int* __restrict__ peer_expert_to_slot,
    int num_rows,
    int num_experts,
    int hidden_size,
    int k,
    int resident_slots,
    int num_peers,
    float min_expert_weight,
    bool skip_tail_cold_only,
    int* __restrict__ sorted_routes,
    MoEPackedTile* __restrict__ tiles,
    int* __restrict__ d_num_tiles,
    int* __restrict__ d_seq_counter,
    int* __restrict__ d_cold_count,
    MoEPackedDecodePinned* __restrict__ pinned,
    MoEPackedPeerDecodePinned* __restrict__ peer_pinned,
    const uint8_t* const* __restrict__ d_uva_gate_ptrs,
    const uint8_t* const* __restrict__ d_uva_up_ptrs,
    const uint8_t* const* __restrict__ d_uva_down_ptrs,
    int uva_share_256,
    int* __restrict__ uva_sorted_routes,
    MoEPackedTile* __restrict__ uva_tiles,
    int* __restrict__ d_uva_num_tiles,
    int active_rows,
    const int64_t* __restrict__ d_active_rows = nullptr,
    const CudaT* __restrict__ router_logits = nullptr,
    bool normalize_scales = true) {
  __shared__ int s_exp_counts[kMoEPackedMaxExperts];
  __shared__ int s_counts[kMoEPackedMaxExperts];
  __shared__ int s_cursor[kMoEPackedMaxExperts];
  __shared__ int s_uva_cursor[kMoEPackedMaxExperts];
  __shared__ uint8_t s_exp_mode[kMoEPackedMaxExperts];
  __shared__ int s_slot[kMoEPackedMaxExperts];
  __shared__ int s_route_e[kMoEPackedMaxDecodeRoutes];
  __shared__ float s_route_sc[kMoEPackedMaxDecodeRoutes];
  __shared__ int s_warp_routes[16];
  __shared__ int s_warp_tiles[16];
  __shared__ int s_cold_count;
  __shared__ int s_cold_rows;
  __shared__ int s_total_uva_cands;
  __shared__ int s_peer_counts[kMaxMoEPackedPeerDevices];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_routes = num_rows * k;

  s_exp_counts[tid] = 0;
  s_counts[tid] = 0;
  s_exp_mode[tid] = 0;
  if (tid < kMaxMoEPackedPeerDevices) {
    s_peer_counts[tid] = 0;
  }
  if (tid == 0) {
    s_cold_count = 0;
    s_cold_rows = 0;
    s_total_uva_cands = 0;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // Launched with programmatic dependent launch behind the router, which triggers at its start: this CTA becomes
  // resident during the router and reads nothing before it finishes. It never triggers early itself, because FC1/FC2
  // rely on the tiles being complete when FC1 starts.
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  int dyn_active = active_rows;
  if (d_active_rows != nullptr) {
    const int64_t raw_cap = *d_active_rows;
    if (raw_cap > 0 && raw_cap < num_rows) {
      dyn_active = (dyn_active > 0 && dyn_active < static_cast<int>(raw_cap))
                       ? dyn_active
                       : static_cast<int>(raw_cap);
    }
  }
  const int eff_rows = (dyn_active > 0 && dyn_active < num_rows) ? dyn_active : num_rows;
  const int active_routes = eff_rows * k;

  // Rows past eff_rows are never routed, so only the active rows need their top-k. The routes and expert_to_slot are
  // also kept in shared memory, so the route passes below make no global round trips.
  bool input_copied = false;
  if constexpr (kFusedTopK) {
    if (warp < eff_rows) {
      MoEPackedSoftmaxTopK512Warp(router_logits, topk_scales, topk_indices, warp, lane, k, normalize_scales,
                                  s_route_sc, s_route_e);
    } else {
      // The slot table is read while the host writes are in flight, before the fence that waits for them.
      const int t0 = tid - eff_rows * 32;
      const int threads = 512 - eff_rows * 32;
      MoEPackedCopyInputToHost(input, pinned, eff_rows, hidden_size, t0, threads, false);
      for (int e = t0; e < num_experts; e += threads) s_slot[e] = expert_to_slot[e];
      __threadfence_system();
    }
    input_copied = eff_rows < 16;
    if (!input_copied && tid < num_experts) s_slot[tid] = expert_to_slot[tid];
  } else {
    if (tid < num_experts) s_slot[tid] = expert_to_slot[tid];
    for (int r = tid; r < active_routes && r < kMoEPackedMaxDecodeRoutes; r += 512) {
      s_route_e[r] = topk_indices[r];
      s_route_sc[r] = topk_scales[r];
    }
  }
  __syncthreads();

  // Without PCIe UVA experts a route is cold exactly when its expert has no resident slot, so this one pass also
  // builds the cold list for the doorbell; the per-expert modes for the GPU tiles are set after the doorbell.
  const bool uva_routes = uva_share_256 > 0;
  for (int r = tid; r < total_routes; r += 512) {
    const bool cached = r < kMoEPackedMaxDecodeRoutes;
    if (r >= active_routes) {
      topk_scales[r] = 0.0f;
      topk_indices[r] = -1;
      if (cached) {
        pinned->all_topk_experts[r] = -1;
        s_route_e[r] = -1;
        s_route_sc[r] = 0.0f;
      }
      continue;
    }
    const int rank = r % k;
    int e = cached ? s_route_e[r] : topk_indices[r];
    float sc = cached ? s_route_sc[r] : topk_scales[r];
    const bool valid_e = static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts);
    const int slot = valid_e ? s_slot[e] : -1;
    const bool on_primary = slot >= 0 && slot < resident_slots;
    // Peer slot entries pack (peer index << 20) | peer slot; only experts without a primary slot go to a peer.
    const int packed_peer =
        (valid_e && !on_primary && peer_expert_to_slot != nullptr && num_peers > 0) ? peer_expert_to_slot[e] : -1;
    const int p_dev = (packed_peer >= 0) ? (packed_peer >> 20) : -1;
    const int pslot = (packed_peer >= 0) ? (packed_peer & 0xFFFFF) : -1;
    const bool valid_peer = peer_pinned != nullptr && p_dev >= 0 && p_dev < num_peers;
    if (min_expert_weight > 0.0f && rank > 0 && fabsf(sc) < min_expert_weight &&
        (!skip_tail_cold_only || (slot < 0 && !valid_peer))) {
      sc = 0.0f;
      e = -1;
      topk_scales[r] = 0.0f;
      topk_indices[r] = -1;
    }
    const bool active_scale = (sc != 0.0f && isfinite(sc));
    if (cached) {
      pinned->all_topk_experts[r] = active_scale ? e : -1;
    }
    if (e >= 0 && e < num_experts && active_scale && valid_peer) {
      // Peer-GPU route: the peer computes and reduces it; the primary tiles and the CPU skip it.
      topk_scales[r] = 0.0f;
      const int p_idx = atomicAdd(&s_peer_counts[p_dev], 1);
      if (p_idx < kMoEPackedMaxDecodeRoutes) {
        peer_pinned[p_dev].peer_routes[p_idx] = r;
        peer_pinned[p_dev].peer_slots[p_idx] = pslot;
        peer_pinned[p_dev].peer_scales[p_idx] = sc;
      }
      sc = 0.0f;
    } else if (e >= 0 && e < num_experts && active_scale) {
      atomicAdd(&s_exp_counts[e], 1);
      if (!uva_routes && !on_primary) {
        topk_scales[r] = 0.0f;
        const int c_idx = atomicAdd(&s_cold_count, 1);
        if (c_idx < kMoEPackedMaxDecodeRoutes) {
          pinned->cold_routes[c_idx] = r;
          pinned->cold_experts[c_idx] = e;
          pinned->cold_scales[c_idx] = sc;
        }
        atomicOr(&s_cold_rows, 1 << (r / k));
        sc = 0.0f;
      }
    }
    if (cached) {
      s_route_e[r] = e;
      s_route_sc[r] = sc;
    }
  }
  __syncthreads();

  const int e_cnt = (tid < num_experts) ? s_exp_counts[tid] : 0;
  if (uva_routes) {
    const int my_slot = (e_cnt > 0) ? s_slot[tid] : -1;
    const bool is_vram = (e_cnt > 0 && my_slot >= 0 && my_slot < resident_slots);
    const bool is_miss = (e_cnt > 0 && !is_vram);
    const bool can_uva = is_miss && (d_uva_gate_ptrs != nullptr) && (d_uva_gate_ptrs[tid] != nullptr) &&
                         (d_uva_up_ptrs != nullptr) && (d_uva_up_ptrs[tid] != nullptr) &&
                         (d_uva_down_ptrs != nullptr) && (d_uva_down_ptrs[tid] != nullptr);
    if (is_vram) {
      s_counts[my_slot] = e_cnt;
      s_exp_mode[tid] = 1;
    }
    const int total_miss_distinct = __syncthreads_count(is_miss);
    int u_scan = can_uva ? 1 : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int u_up = __shfl_up_sync(0xFFFFFFFFu, u_scan, offset);
      if (lane >= offset) u_scan += u_up;
    }
    if (lane == 31) s_warp_routes[warp] = u_scan;
    __syncthreads();
    if (warp == 0) {
      int wu = (lane < 16) ? s_warp_routes[lane] : 0;
#pragma unroll
      for (int offset = 1; offset < 16; offset <<= 1) {
        const int wu_up = __shfl_up_sync(0xFFFFFFFFu, wu, offset);
        if (lane >= offset) wu += wu_up;
      }
      if (lane < 16) s_warp_routes[lane] = wu;
      if (lane == 15) s_total_uva_cands = wu;
    }
    __syncthreads();
    const int uva_rank = ((warp > 0) ? s_warp_routes[warp - 1] : 0) + u_scan - (can_uva ? 1 : 0);
    const int target_uva = min(s_total_uva_cands, (total_miss_distinct * uva_share_256 + 128) >> 8);
    if (can_uva && uva_rank < target_uva) {
      s_exp_mode[tid] = 2;
    } else if (is_miss) {
      s_exp_mode[tid] = 3;
    }
    __syncthreads();

    // Cold routes for the CPU experts, then the doorbell; the GPU tiles below do not delay the CPU.
    for (int r = tid; r < total_routes; r += 512) {
      const bool cached = r < kMoEPackedMaxDecodeRoutes;
      const int e = cached ? s_route_e[r] : topk_indices[r];
      const float sc = cached ? s_route_sc[r] : topk_scales[r];
      if (sc != 0.0f && isfinite(sc) && static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts) &&
          s_exp_mode[e] == 3) {
        topk_scales[r] = 0.0f;
        if (cached) s_route_sc[r] = 0.0f;
        const int c_idx = atomicAdd(&s_cold_count, 1);
        if (c_idx < kMoEPackedMaxDecodeRoutes) {
          pinned->cold_routes[c_idx] = r;
          pinned->cold_experts[c_idx] = e;
          pinned->cold_scales[c_idx] = sc;
        }
        atomicOr(&s_cold_rows, 1 << (r / k));
      }
    }
    __syncthreads();
  }
  const int cc = s_cold_count;
  int pc_total = 0;
  for (int p = 0; p < num_peers; ++p) {
    pc_total += s_peer_counts[p];
  }
  if ((cc > 0 || pc_total > 0) && !input_copied) {
    MoEPackedCopyInputToHost(input, pinned, eff_rows, hidden_size, tid, 512);
  }
  if (pc_total > 0) {
    // Every writer of the peer mailboxes fences its own system-scope stores before the block barrier, so the
    // doorbell below cannot become visible to a peer GPU ahead of the routes and input rows it announces.
    __threadfence_system();
  }
  __syncthreads();
  if (tid == 0) {
    *d_cold_count = cc;
    *MoEPackedColdRowsSlot(d_cold_count) = s_cold_rows;
    int* d_peer_count = MoEPackedPeerCountSlot(d_cold_count);
    for (int p = 0; p < kMaxMoEPackedPeerDevices; ++p) {
      d_peer_count[p] = (p < num_peers) ? s_peer_counts[p] : 0;
    }
    // Unsigned arithmetic keeps the sequence well defined across the 32-bit wrap.
    const int seq = static_cast<int>(static_cast<unsigned int>(*d_seq_counter) + 1u);
    *d_seq_counter = seq;
    if (peer_pinned != nullptr && num_peers > 0) {
      for (int p = 0; p < num_peers; ++p) {
        peer_pinned[p].num_rows = eff_rows;
        peer_pinned[p].peer_count = s_peer_counts[p];
      }
      __threadfence_system();
      for (int p = 0; p < num_peers; ++p) {
        peer_pinned[p].peer_doorbell_seq = seq;
      }
    }
    pinned->num_rows = eff_rows;
    pinned->cold_count = cc;
    if (cc <= 0) {
      pinned->doorbell_done = seq;
    }
    __threadfence_system();
    pinned->doorbell_seq = seq;
  }
  if (!uva_routes) {
    const int my_slot = (e_cnt > 0) ? s_slot[tid] : -1;
    if (e_cnt > 0 && my_slot >= 0 && my_slot < resident_slots) {
      s_counts[my_slot] = e_cnt;
      s_exp_mode[tid] = 1;
    } else if (e_cnt > 0) {
      s_exp_mode[tid] = 3;
    }
    __syncthreads();
  }

  // Prefix scan 1: VRAM resident tiles
  const int c = (tid < resident_slots) ? s_counts[tid] : 0;
  const int n_tiles = (c + kTileRoutes - 1) / kTileRoutes;

  int r_scan = c;
  int t_scan = n_tiles;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int r_up = __shfl_up_sync(0xFFFFFFFFu, r_scan, offset);
    const int t_up = __shfl_up_sync(0xFFFFFFFFu, t_scan, offset);
    if (lane >= offset) {
      r_scan += r_up;
      t_scan += t_up;
    }
  }
  if (lane == 31) {
    s_warp_routes[warp] = r_scan;
    s_warp_tiles[warp] = t_scan;
  }
  __syncthreads();

  if (warp == 0) {
    int wr = (lane < 16) ? s_warp_routes[lane] : 0;
    int wt = (lane < 16) ? s_warp_tiles[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1) {
      const int wr_up = __shfl_up_sync(0xFFFFFFFFu, wr, offset);
      const int wt_up = __shfl_up_sync(0xFFFFFFFFu, wt, offset);
      if (lane >= offset) {
        wr += wr_up;
        wt += wt_up;
      }
    }
    if (lane < 16) {
      s_warp_routes[lane] = wr;
      s_warp_tiles[lane] = wt;
    }
    if (lane == 15) {
      *d_num_tiles = wt;
    }
  }
  __syncthreads();

  const int warp_r_base = (warp > 0) ? s_warp_routes[warp - 1] : 0;
  const int warp_t_base = (warp > 0) ? s_warp_tiles[warp - 1] : 0;
  const int exc_r = warp_r_base + r_scan - c;
  const int exc_t = warp_t_base + t_scan - n_tiles;
  if (tid < resident_slots) {
    s_cursor[tid] = exc_r;
  }
  if (tid < resident_slots && n_tiles > 0) {
    for (int t = 0; t < n_tiles; ++t) {
      MoEPackedTile tile{};
      tile.expert = tid;
      tile.start_route = exc_r + t * kTileRoutes;
      const int rem = c - t * kTileRoutes;
      tile.count = rem < kTileRoutes ? rem : kTileRoutes;
      tile.pad = 0;
      tiles[exc_t + t] = tile;
    }
  }
  __syncthreads();

  // Prefix scan 2: GPU PCIe UVA cold-expert tiles (tile.expert = actual expert index tid)
  if (uva_share_256 > 0 && d_uva_num_tiles != nullptr && uva_tiles != nullptr) {
    const int uc = (s_exp_mode[tid] == 2) ? e_cnt : 0;
    const int un_tiles = (uc + kTileRoutes - 1) / kTileRoutes;
    int ur_scan = uc;
    int ut_scan = un_tiles;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int ur_up = __shfl_up_sync(0xFFFFFFFFu, ur_scan, offset);
      const int ut_up = __shfl_up_sync(0xFFFFFFFFu, ut_scan, offset);
      if (lane >= offset) {
        ur_scan += ur_up;
        ut_scan += ut_up;
      }
    }
    if (lane == 31) {
      s_warp_routes[warp] = ur_scan;
      s_warp_tiles[warp] = ut_scan;
    }
    __syncthreads();
    if (warp == 0) {
      int wr = (lane < 16) ? s_warp_routes[lane] : 0;
      int wt = (lane < 16) ? s_warp_tiles[lane] : 0;
#pragma unroll
      for (int offset = 1; offset < 16; offset <<= 1) {
        const int wr_up = __shfl_up_sync(0xFFFFFFFFu, wr, offset);
        const int wt_up = __shfl_up_sync(0xFFFFFFFFu, wt, offset);
        if (lane >= offset) {
          wr += wr_up;
          wt += wt_up;
        }
      }
      if (lane < 16) {
        s_warp_routes[lane] = wr;
        s_warp_tiles[lane] = wt;
      }
      if (lane == 15) {
        *d_uva_num_tiles = wt;
      }
    }
    __syncthreads();
    const int uw_r_base = (warp > 0) ? s_warp_routes[warp - 1] : 0;
    const int uw_t_base = (warp > 0) ? s_warp_tiles[warp - 1] : 0;
    const int uexc_r = uw_r_base + ur_scan - uc;
    const int uexc_t = uw_t_base + ut_scan - un_tiles;
    if (s_exp_mode[tid] == 2) {
      s_uva_cursor[tid] = uexc_r;
      for (int t = 0; t < un_tiles; ++t) {
        MoEPackedTile tile{};
        tile.expert = tid;
        tile.start_route = uexc_r + t * kTileRoutes;
        const int rem = uc - t * kTileRoutes;
        tile.count = rem < kTileRoutes ? rem : kTileRoutes;
        tile.pad = 0;
        uva_tiles[uexc_t + t] = tile;
      }
    }
    __syncthreads();
  } else if (tid == 0 && d_uva_num_tiles != nullptr) {
    *d_uva_num_tiles = 0;
  }

  for (int r = tid; r < total_routes; r += 512) {
    const bool cached = r < kMoEPackedMaxDecodeRoutes;
    const int e = cached ? s_route_e[r] : topk_indices[r];
    const float sc = cached ? s_route_sc[r] : topk_scales[r];
    if (sc != 0.0f && isfinite(sc) && static_cast<unsigned int>(e) < static_cast<unsigned int>(num_experts)) {
      const uint8_t mode = s_exp_mode[e];
      if (mode == 1) {
        sorted_routes[atomicAdd(&s_cursor[s_slot[e]], 1)] = r;
      } else if (mode == 2) {
        uva_sorted_routes[atomicAdd(&s_uva_cursor[e], 1)] = r;
      }
    }
  }
}

__global__ void MoEPackedDoorbellWaitKernel(
    const int* __restrict__ d_seq_counter,
    const int* __restrict__ d_cold_count,
    MoEPackedDecodePinned* __restrict__ pinned,
    int* __restrict__ d_wait_done,
    int num_peers = 0,
    const MoEPackedPeerDecodePinned* __restrict__ peer_pinned = nullptr) {
  const bool wait_peers = peer_pinned != nullptr && num_peers > 0;
  if (*d_cold_count <= 0 && !wait_peers) {
    return;
  }
  const int target_seq = *d_seq_counter;
  if (*d_cold_count > 0) {
    volatile int32_t* done_ptr = &pinned->doorbell_done;
    // Wrap-safe: the CPU has not finished target_seq while done - target is negative.
    while (static_cast<int>(static_cast<unsigned int>(*done_ptr) - static_cast<unsigned int>(target_seq)) < 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
      __nanosleep(64);
#endif
    }
  }
  if (wait_peers) {
    for (int p = 0; p < num_peers; ++p) {
      const volatile int32_t* peer_done_ptr = &peer_pinned[p].peer_doorbell_done;
      while (static_cast<int>(static_cast<unsigned int>(*peer_done_ptr) - static_cast<unsigned int>(target_seq)) < 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#endif
      }
    }
  }
  __threadfence_system();
  if (d_wait_done != nullptr) {
    // Device memory, so the L2 prefetch can watch for the end of the wait without PCIe reads.
    *reinterpret_cast<volatile int*>(d_wait_done) = target_seq;
    __threadfence();
  }
}

constexpr int kMoEPackedL2PrefetchBlocks = 32;
__device__ unsigned int g_moe_packed_l2_prefetch_sink;

// One lane per block issues bulk L2 prefetches over the ranges laid end to end, 128 KiB per step. After a step the
// lane reads its last 16 bytes, so at most one step per block is in flight, and it stops once the wait for the CPU
// experts is over: from then on the GPU's own kernels need the memory bandwidth.
__global__ void MoEPackedL2PrefetchKernel(MoEPackedL2PrefetchRanges ranges,
                                          const int* __restrict__ d_seq_counter,
                                          const int* __restrict__ d_cold_count,
                                          const int* __restrict__ d_wait_done) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (threadIdx.x != 0 || *d_cold_count <= 0) return;
  const int target_seq = *d_seq_counter;
  const volatile int* done_ptr = d_wait_done;
  unsigned long long total = 0;
  for (int r = 0; r < ranges.count; ++r) total += ranges.bytes[r];
  constexpr unsigned long long kStep = 128ull << 10;
  unsigned int acc = 0;
  for (unsigned long long o0 = static_cast<unsigned long long>(blockIdx.x) * kStep; o0 < total;
       o0 += static_cast<unsigned long long>(gridDim.x) * kStep) {
    if (static_cast<int>(static_cast<unsigned int>(*done_ptr) - static_cast<unsigned int>(target_seq)) >= 0) break;
    const unsigned long long o1 = o0 + kStep < total ? o0 + kStep : total;
    int r = 0;
    unsigned long long base = 0;
    const char* last = nullptr;
    for (unsigned long long o = o0; o < o1;) {
      while (r + 1 < ranges.count && o >= base + ranges.bytes[r]) base += ranges.bytes[r++];
      const unsigned long long in_range = ranges.bytes[r] - (o - base);
      unsigned long long take = o1 - o < in_range ? o1 - o : in_range;
      take = take < 32768ull ? take : 32768ull;
      const char* src = ranges.ptr[r] + (o - base);
      const unsigned int bytes = static_cast<unsigned int>(take & ~15ull);
      if (bytes != 0) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
        last = src + bytes - 16;
      }
      o += take;
    }
    if (last != nullptr) {
      const uint4 w = __ldcg(reinterpret_cast<const uint4*>(last));
      acc ^= w.x ^ w.y ^ w.z ^ w.w;
    }
  }
  if (acc == 0x9e3779b9u) g_moe_packed_l2_prefetch_sink = acc;  // keeps the pacing loads
#else
  static_cast<void>(ranges);
  static_cast<void>(d_seq_counter);
  static_cast<void>(d_cold_count);
  static_cast<void>(d_wait_done);
#endif
}

// The vectorized finalize reads 8 FP32 cold partial sums at a time; hidden_size % 8 == 0 keeps rows 32-byte aligned.
static_assert(offsetof(MoEPackedDecodePinned, host_cold_output) % 16 == 0,
              "MoEPacked cold partial sums must be 16-byte aligned for float4 loads");
static_assert(offsetof(MoEPackedPeerDecodePinned, host_peer_output) % 16 == 0,
              "MoEPacked peer partial sums must be 16-byte aligned for float4 loads");

// MoEPackedDoorbellWaitKernel + MoEPackedOffloadFinalizeVec8Kernel in one kernel: every block sums its resident
// routes first, then its first thread waits for the CPU experts and the block adds their partial sums. The sums
// are taken in the same order as the two kernels take them. The successor may launch at once (programmatic
// dependent launch) and prepare while the CPU experts run.
template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedOffloadWaitFinalizeVec8Kernel(
    const CudaT* __restrict__ fc2_out,
    const float* __restrict__ topk_scales,
    const int* __restrict__ d_seq_counter,
    const int* __restrict__ d_cold_count,
    MoEPackedDecodePinned* __restrict__ pinned,
    int* __restrict__ d_wait_done,
    int num_rows,
    int hidden_size,
    int k,
    CudaT* __restrict__ output) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  const int row = static_cast<int>(blockIdx.y);
  const int col8 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
  const bool active = row < num_rows && col8 < hidden_size;
  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (active) {
    const float* scales = topk_scales + static_cast<int64_t>(row) * k;
    const CudaT* row_fc2 = fc2_out + static_cast<int64_t>(row) * k * hidden_size + col8;
    for (int r = 0; r < k; ++r) {
      const float sc = __ldg(scales + r);
      if (sc != 0.0f) {
        const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(row_fc2 + static_cast<int64_t>(r) * hidden_size));
        const CudaT* vals = reinterpret_cast<const CudaT*>(&v_u4);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sum[j] += sc * gguf_cuda::CudaTypeToFloat<CudaT>(vals[j]);
        }
      }
    }
  }
  if (*d_cold_count > 0) {
    const int cold_rows = *MoEPackedColdRowsSlot(d_cold_count);
    if (threadIdx.x == 0) {
      const int target_seq = *d_seq_counter;
      const volatile int32_t* done_ptr = &pinned->doorbell_done;
      // Wrap-safe: the CPU has not finished target_seq while done - target is negative.
      while (static_cast<int>(static_cast<unsigned int>(*done_ptr) - static_cast<unsigned int>(target_seq)) < 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#endif
      }
      __threadfence_system();
      if (d_wait_done != nullptr && blockIdx.x == 0 && blockIdx.y == 0) {
        // Device memory, so the L2 prefetch can watch for the end of the wait without PCIe reads.
        *reinterpret_cast<volatile int*>(d_wait_done) = target_seq;
      }
    }
    __syncthreads();
    if (active) {
      // Only rows below the CPU's row count can have cold routes; the CPU wrote +0 for the others.
      if ((cold_rows >> row) & 1) {
        const float* cold_row = pinned->host_cold_output + static_cast<int64_t>(row) * hidden_size + col8;
        const float4 c_lo = __ldcv(reinterpret_cast<const float4*>(cold_row));
        const float4 c_hi = __ldcv(reinterpret_cast<const float4*>(cold_row + 4));
        sum[0] += c_lo.x;
        sum[1] += c_lo.y;
        sum[2] += c_lo.z;
        sum[3] += c_lo.w;
        sum[4] += c_hi.x;
        sum[5] += c_hi.y;
        sum[6] += c_hi.z;
        sum[7] += c_hi.w;
      } else {
        // The CPU wrote +0 for a row without cold routes; adding it keeps the sign of a zero sum as before.
#pragma unroll
        for (int j = 0; j < 8; ++j) sum[j] += 0.0f;
      }
    }
  }
  if (active) {
    uint4 out_u4;
    CudaT* out_vals = reinterpret_cast<CudaT*>(&out_u4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      out_vals[j] = gguf_cuda::FloatToCudaType<CudaT>(sum[j]);
    }
    *reinterpret_cast<uint4*>(output + static_cast<int64_t>(row) * hidden_size + col8) = out_u4;
  }
}

template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedOffloadFinalizeVec8Kernel(
    const CudaT* __restrict__ fc2_out,
    const float* __restrict__ topk_scales,
    const int* __restrict__ d_cold_count,
    const MoEPackedDecodePinned* __restrict__ pinned,
    int num_rows,
    int hidden_size,
    int k,
    CudaT* __restrict__ output,
    int num_peers = 0,
    const MoEPackedPeerDecodePinned* __restrict__ peer_pinned = nullptr) {
  const int row = static_cast<int>(blockIdx.y);
  const int col8 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
  if (row >= num_rows || col8 >= hidden_size) return;

  const float* scales = topk_scales + static_cast<int64_t>(row) * k;
  const CudaT* row_fc2 = fc2_out + static_cast<int64_t>(row) * k * hidden_size + col8;
  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int r = 0; r < k; ++r) {
    const float sc = __ldg(scales + r);
    if (sc != 0.0f) {
      const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(row_fc2 + static_cast<int64_t>(r) * hidden_size));
      const CudaT* vals = reinterpret_cast<const CudaT*>(&v_u4);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sum[j] += sc * gguf_cuda::CudaTypeToFloat<CudaT>(vals[j]);
      }
    }
  }
  if (peer_pinned != nullptr && num_peers > 0) {
    const int* d_peer_count = MoEPackedPeerCountSlot(d_cold_count);
    for (int p = 0; p < num_peers; ++p) {
      if (d_peer_count[p] > 0 && row < peer_pinned[p].num_rows) {
        const float* peer_row = peer_pinned[p].host_peer_output + static_cast<int64_t>(row) * hidden_size + col8;
        const float4 p_lo = __ldcv(reinterpret_cast<const float4*>(peer_row));
        const float4 p_hi = __ldcv(reinterpret_cast<const float4*>(peer_row + 4));
        sum[0] += p_lo.x;
        sum[1] += p_lo.y;
        sum[2] += p_lo.z;
        sum[3] += p_lo.w;
        sum[4] += p_hi.x;
        sum[5] += p_hi.y;
        sum[6] += p_hi.z;
        sum[7] += p_hi.w;
      }
    }
  }
  if (*d_cold_count > 0 && row < pinned->num_rows) {
    const float* cold_row = pinned->host_cold_output + static_cast<int64_t>(row) * hidden_size + col8;
    const float4 c_lo = *reinterpret_cast<const float4*>(cold_row);
    const float4 c_hi = *reinterpret_cast<const float4*>(cold_row + 4);
    sum[0] += c_lo.x;
    sum[1] += c_lo.y;
    sum[2] += c_lo.z;
    sum[3] += c_lo.w;
    sum[4] += c_hi.x;
    sum[5] += c_hi.y;
    sum[6] += c_hi.z;
    sum[7] += c_hi.w;
  }
  uint4 out_u4;
  CudaT* out_vals = reinterpret_cast<CudaT*>(&out_u4);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    out_vals[j] = gguf_cuda::FloatToCudaType<CudaT>(sum[j]);
  }
  *reinterpret_cast<uint4*>(output + static_cast<int64_t>(row) * hidden_size + col8) = out_u4;
}

template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedOffloadFinalizeKernel(
    const CudaT* __restrict__ fc2_out,
    const float* __restrict__ topk_scales,
    const int* __restrict__ d_cold_count,
    const MoEPackedDecodePinned* __restrict__ pinned,
    int num_rows,
    int hidden_size,
    int k,
    CudaT* __restrict__ output,
    int num_peers = 0,
    const MoEPackedPeerDecodePinned* __restrict__ peer_pinned = nullptr) {
  const int row = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= num_rows || col >= hidden_size) return;

  const float* scales = topk_scales + static_cast<int64_t>(row) * k;
  const CudaT* row_fc2 = fc2_out + static_cast<int64_t>(row) * k * hidden_size + col;
  float sum = 0.0f;
  for (int r = 0; r < k; ++r) {
    const float sc = __ldg(scales + r);
    if (sc != 0.0f) {
      sum += sc * gguf_cuda::CudaTypeToFloat<CudaT>(row_fc2[static_cast<int64_t>(r) * hidden_size]);
    }
  }
  if (peer_pinned != nullptr && num_peers > 0) {
    const int* d_peer_count = MoEPackedPeerCountSlot(d_cold_count);
    for (int p = 0; p < num_peers; ++p) {
      if (d_peer_count[p] > 0 && row < peer_pinned[p].num_rows) {
        sum += __ldcv(peer_pinned[p].host_peer_output + static_cast<int64_t>(row) * hidden_size + col);
      }
    }
  }
  if (*d_cold_count > 0 && row < pinned->num_rows) {
    sum += pinned->host_cold_output[static_cast<int64_t>(row) * hidden_size + col];
  }
  output[static_cast<int64_t>(row) * hidden_size + col] = gguf_cuda::FloatToCudaType<CudaT>(sum);
}

// Peer GPU (Tier-1) Wait + Input Copy + Tile Build Kernel (1 block of 512 threads, CUDA-graph-capturable).
template <int kTileRoutes, typename CudaT>
__global__ __launch_bounds__(512) void MoEPackedPeerWaitAndBuildTilesKernel(
    const MoEPackedDecodePinned* __restrict__ primary_pinned,
    MoEPackedPeerDecodePinned* __restrict__ peer_pinned,
    int peer_resident_slots,
    int hidden_size,
    int* __restrict__ d_peer_last_seq,
    int* __restrict__ d_peer_count,
    int* __restrict__ d_peer_routes,
    float* __restrict__ d_peer_scales,
    int* __restrict__ d_sorted_routes,
    MoEPackedTile* __restrict__ d_tiles,
    int* __restrict__ d_num_tiles,
    CudaT* __restrict__ d_peer_input,
    const volatile int32_t* __restrict__ cancel_flag) {
  __shared__ int s_counts[kMoEPackedMaxExperts];
  __shared__ int s_cursor[kMoEPackedMaxExperts];
  __shared__ int s_warp_routes[16];
  __shared__ int s_warp_tiles[16];
  __shared__ int s_peer_count;
  __shared__ int s_num_rows;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  s_counts[tid] = 0;
  if (tid == 0) {
    const int last_seq = *d_peer_last_seq;
    const volatile int32_t* req_ptr = &peer_pinned->peer_doorbell_seq;
    int cur_seq = last_seq;
    bool cancelled = false;
    while (static_cast<int>(static_cast<unsigned int>(cur_seq = *req_ptr) - static_cast<unsigned int>(last_seq)) <= 0) {
      // The primary failed before posting this step: do no work and keep the sequence so the next run stays in step.
      if (cancel_flag != nullptr && *cancel_flag != 0) {
        cancelled = true;
        break;
      }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
      __nanosleep(64);
#endif
    }
    __threadfence_system();
    if (!cancelled) *d_peer_last_seq = cur_seq;
    const int nr = cancelled ? 0 : peer_pinned->num_rows;
    const int pc = cancelled ? 0 : peer_pinned->peer_count;
    s_num_rows = (nr > 0 && nr <= kMoEPackedMaxDecodeRows) ? nr : 0;
    s_peer_count = (pc > 0 && pc <= kMoEPackedMaxDecodeRoutes) ? pc : 0;
    *d_peer_count = s_peer_count;
  }
  __syncthreads();

  const int pc = s_peer_count;
  const int nr = s_num_rows;
  if (pc <= 0 || nr <= 0) {
    if (tid == 0) {
      *d_num_tiles = 0;
    }
    return;
  }

  // Copy input activations from mapped host memory into peer GPU L2/VRAM.
  const int total_elems = nr * hidden_size;
  if ((total_elems & 7) == 0) {
    const int total_u4 = total_elems >> 3;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(primary_pinned->host_input);
    uint4* dst_u4 = reinterpret_cast<uint4*>(d_peer_input);
    for (int idx = tid; idx < total_u4; idx += 512) {
      dst_u4[idx] = src_u4[idx];
    }
  } else {
    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(d_peer_input);
    for (int idx = tid; idx < total_elems; idx += 512) {
      dst_u16[idx] = primary_pinned->host_input[idx];
    }
  }

  for (int i = tid; i < pc; i += 512) {
    const int r = peer_pinned->peer_routes[i];
    const int pslot = peer_pinned->peer_slots[i];
    const float sc = peer_pinned->peer_scales[i];
    d_peer_routes[i] = r;
    d_peer_scales[i] = sc;
    if (static_cast<unsigned int>(pslot) < static_cast<unsigned int>(peer_resident_slots)) {
      atomicAdd(&s_counts[pslot], 1);
    }
  }
  __syncthreads();

  const int c = (tid < peer_resident_slots) ? s_counts[tid] : 0;
  const int n_tiles = (c + kTileRoutes - 1) / kTileRoutes;

  int r_scan = c;
  int t_scan = n_tiles;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int r_up = __shfl_up_sync(0xFFFFFFFFu, r_scan, offset);
    const int t_up = __shfl_up_sync(0xFFFFFFFFu, t_scan, offset);
    if (lane >= offset) {
      r_scan += r_up;
      t_scan += t_up;
    }
  }
  if (lane == 31) {
    s_warp_routes[warp] = r_scan;
    s_warp_tiles[warp] = t_scan;
  }
  __syncthreads();

  if (warp == 0) {
    int wr = (lane < 16) ? s_warp_routes[lane] : 0;
    int wt = (lane < 16) ? s_warp_tiles[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1) {
      const int wr_up = __shfl_up_sync(0xFFFFFFFFu, wr, offset);
      const int wt_up = __shfl_up_sync(0xFFFFFFFFu, wt, offset);
      if (lane >= offset) {
        wr += wr_up;
        wt += wt_up;
      }
    }
    if (lane < 16) {
      s_warp_routes[lane] = wr;
      s_warp_tiles[lane] = wt;
    }
    if (lane == 15) {
      *d_num_tiles = wt;
    }
  }
  __syncthreads();

  const int warp_r_base = (warp > 0) ? s_warp_routes[warp - 1] : 0;
  const int warp_t_base = (warp > 0) ? s_warp_tiles[warp - 1] : 0;
  const int exc_r = warp_r_base + r_scan - c;
  const int exc_t = warp_t_base + t_scan - n_tiles;
  if (tid < peer_resident_slots) {
    s_cursor[tid] = exc_r;
  }
  __syncthreads();

  for (int i = tid; i < pc; i += 512) {
    const int r = d_peer_routes[i];
    const int pslot = peer_pinned->peer_slots[i];
    if (static_cast<unsigned int>(pslot) < static_cast<unsigned int>(peer_resident_slots)) {
      const int pos = atomicAdd(&s_cursor[pslot], 1);
      d_sorted_routes[pos] = r;
    }
  }

  if (tid < peer_resident_slots && n_tiles > 0) {
    for (int t = 0; t < n_tiles; ++t) {
      MoEPackedTile tile{};
      tile.expert = tid;
      tile.start_route = exc_r + t * kTileRoutes;
      const int rem = c - t * kTileRoutes;
      tile.count = rem < kTileRoutes ? rem : kTileRoutes;
      tile.pad = 0;
      d_tiles[exc_t + t] = tile;
    }
  }
}

template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedPeerReduceAndDoneKernel(
    const CudaT* __restrict__ d_fc2_out,
    const int* __restrict__ d_peer_last_seq,
    const int* __restrict__ d_peer_count,
    const int* __restrict__ d_peer_routes,
    const float* __restrict__ d_peer_scales,
    unsigned int* __restrict__ d_peer_arrive,
    MoEPackedPeerDecodePinned* __restrict__ peer_pinned,
    int hidden_size,
    int k) {
  __shared__ int s_routes[kMoEPackedMaxDecodeK];
  __shared__ float s_scales[kMoEPackedMaxDecodeK];
  __shared__ int s_cnt;

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int pc = *d_peer_count;

  if (pc > 0) {
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int i = tid; i < pc; i += 256) {
      const int r = d_peer_routes[i];
      if ((r / k) == row) {
        const int idx = atomicAdd(&s_cnt, 1);
        if (idx < kMoEPackedMaxDecodeK) {
          s_routes[idx] = r;
          s_scales[idx] = d_peer_scales[i];
        }
      }
    }
    __syncthreads();

    const int rc = s_cnt < kMoEPackedMaxDecodeK ? s_cnt : kMoEPackedMaxDecodeK;
    if ((hidden_size & 7) == 0) {
      for (int col8 = tid * 8; col8 < hidden_size; col8 += 256 * 8) {
        float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int m = 0; m < rc; ++m) {
          const float sc = s_scales[m];
          const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(
              d_fc2_out + static_cast<int64_t>(s_routes[m]) * hidden_size + col8));
          const CudaT* vals = reinterpret_cast<const CudaT*>(&v_u4);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            sum[j] += sc * gguf_cuda::CudaTypeToFloat<CudaT>(vals[j]);
          }
        }
        float* dst = peer_pinned->host_peer_output + static_cast<int64_t>(row) * hidden_size + col8;
        *reinterpret_cast<float4*>(dst) = make_float4(sum[0], sum[1], sum[2], sum[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(sum[4], sum[5], sum[6], sum[7]);
      }
    } else {
      for (int col = tid; col < hidden_size; col += 256) {
        float sum = 0.0f;
        for (int m = 0; m < rc; ++m) {
          sum += s_scales[m] *
                 gguf_cuda::CudaTypeToFloat<CudaT>(d_fc2_out[static_cast<int64_t>(s_routes[m]) * hidden_size + col]);
        }
        peer_pinned->host_peer_output[static_cast<int64_t>(row) * hidden_size + col] = sum;
      }
    }
    // Each writer publishes its own mapped-host stores before the barrier that precedes the arrival counter.
    __threadfence_system();
    __syncthreads();
  }

  if (tid == 0) {
    __threadfence_system();
    const unsigned int prev = atomicAdd(d_peer_arrive, 1u);
    if (prev + 1u == gridDim.x) {
      *d_peer_arrive = 0u;
      __threadfence_system();
      peer_pinned->peer_doorbell_done = *d_peer_last_seq;
      __threadfence_system();
    }
  }
}

template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedAddInplaceVec8Kernel(
    const CudaT* __restrict__ addend,
    int64_t vec8_count,
    CudaT* __restrict__ inout) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= vec8_count) return;
  const uint4 a_u4 = reinterpret_cast<const uint4*>(inout)[idx];
  const uint4 b_u4 = reinterpret_cast<const uint4*>(addend)[idx];
  const CudaT* a_v = reinterpret_cast<const CudaT*>(&a_u4);
  const CudaT* b_v = reinterpret_cast<const CudaT*>(&b_u4);
  uint4 o_u4;
  CudaT* o_v = reinterpret_cast<CudaT*>(&o_u4);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    o_v[j] = gguf_cuda::FloatToCudaType<CudaT>(
        gguf_cuda::CudaTypeToFloat<CudaT>(a_v[j]) + gguf_cuda::CudaTypeToFloat<CudaT>(b_v[j]));
  }
  reinterpret_cast<uint4*>(inout)[idx] = o_u4;
}

template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedAddInplaceScalarKernel(
    const CudaT* __restrict__ addend,
    int64_t count,
    CudaT* __restrict__ inout) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= count) return;
  inout[idx] = gguf_cuda::FloatToCudaType<CudaT>(
      gguf_cuda::CudaTypeToFloat<CudaT>(inout[idx]) + gguf_cuda::CudaTypeToFloat<CudaT>(addend[idx]));
}

// FC1 + SwiGLU and FC2 over 8-route tiles with SIMT kernels. Activation staging stays within CUDA's default
// dynamic shared-memory limit; larger shapes read activations directly.
template <typename CudaT>
Status LaunchMoEPackedSimtTiles(
    cudaStream_t stream,
    const CudaT* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank,
    const uint8_t* down_bank,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    int launch_tiles,
    const MoEPackedParams& params,
    CudaT* fc1_out,
    CudaT* fc2_out) {
  if (gguf_quant::IsTrellisMoEAnyType(params.gate_type)) {
    return LaunchMoEPackedExl3Tiles<CudaT>(stream, input, gate_bank, up_bank, down_bank, sorted_routes, tiles,
                                           d_num_tiles, launch_tiles, params, fc1_out, fc2_out);
  }
  constexpr size_t kMaxStagingBytes = 48 * 1024;
  const size_t fc1_smem = SafeInt<size_t>(8) * params.hidden_size * sizeof(CudaT);
  const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 7) / 8), static_cast<unsigned int>(launch_tiles));
  if (fc1_smem <= kMaxStagingBytes) {
    MoEPackedFc1SwiGLUSimtKernel<CudaT, true><<<fc1_grid, 256, fc1_smem, stream>>>(
        input, gate_bank, up_bank, sorted_routes, tiles, d_num_tiles, params, fc1_out);
  } else {
    MoEPackedFc1SwiGLUSimtKernel<CudaT, false><<<fc1_grid, 256, 0, stream>>>(
        input, gate_bank, up_bank, sorted_routes, tiles, d_num_tiles, params, fc1_out);
  }
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  const size_t fc2_smem = SafeInt<size_t>(8) * params.inter_size * sizeof(CudaT);
  const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 7) / 8), static_cast<unsigned int>(launch_tiles));
  if (fc2_smem <= kMaxStagingBytes) {
    MoEPackedFc2SimtKernel<CudaT, true><<<fc2_grid, 256, fc2_smem, stream>>>(
        fc1_out, down_bank, sorted_routes, tiles, d_num_tiles, params, fc2_out);
  } else {
    MoEPackedFc2SimtKernel<CudaT, false><<<fc2_grid, 256, 0, stream>>>(
        fc1_out, down_bank, sorted_routes, tiles, d_num_tiles, params, fc2_out);
  }
  return CUDA_CALL(cudaGetLastError());
}

// Decode workspace layout shared by the decode dispatch and the deferred (bridge) wait + finalize.
template <typename CudaT>
struct MoEPackedDecodeWorkspace {
  int* d_seq_counter;
  int* d_cold_count;
  float* topk_scales;
  int* topk_indices;
  int* sorted_routes;
  MoEPackedTile* tiles;
  int* d_num_tiles;
  int* uva_sorted_routes;
  MoEPackedTile* uva_tiles;
  int* d_uva_num_tiles;
  CudaT* fc1_out;
  CudaT* fc2_out;
};

template <typename CudaT>
MoEPackedDecodeWorkspace<CudaT> CarveMoEPackedDecodeWorkspace(void* d_decode_ws, int inter_size) {
  MoEPackedDecodeWorkspace<CudaT> ws{};
  uint8_t* ws_ptr = static_cast<uint8_t*>(d_decode_ws);
  ws.d_seq_counter = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(sizeof(int));
  ws.d_cold_count = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(sizeof(int));
  ws.topk_scales = reinterpret_cast<float*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(float));
  ws.topk_indices = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));
  ws.sorted_routes = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));
  ws.tiles = reinterpret_cast<MoEPackedTile*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(MoEPackedTile));
  ws.d_num_tiles = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(sizeof(int));
  ws.uva_sorted_routes = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));
  ws.uva_tiles = reinterpret_cast<MoEPackedTile*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(MoEPackedTile));
  ws.d_uva_num_tiles = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(sizeof(int));
  ws.fc1_out = reinterpret_cast<CudaT*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * inter_size * sizeof(CudaT));
  ws.fc2_out = reinterpret_cast<CudaT*>(ws_ptr);
  return ws;
}

// Waits for the CPU and peer-GPU doorbells of the last decode step and combines all partial sums into `output`.
template <typename CudaT>
Status DispatchMoEPackedWaitAndFinalizeCuda(
    cudaStream_t stream,
    int num_rows,
    int hidden_size,
    int inter_size,
    int k,
    void* d_decode_ws,
    MoEPackedDecodePinned* pinned_dev,
    int num_peers,
    MoEPackedPeerDecodePinned* peer_pinned_dev,
    int* d_wait_done,
    CudaT* output) {
  if (num_rows <= 0) return Status::OK();
  const MoEPackedDecodeWorkspace<CudaT> ws = CarveMoEPackedDecodeWorkspace<CudaT>(d_decode_ws, inter_size);
  MoEPackedDoorbellWaitKernel<<<1, 1, 0, stream>>>(
      ws.d_seq_counter, ws.d_cold_count, pinned_dev, d_wait_done, num_peers, peer_pinned_dev);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
  if ((hidden_size & 7) == 0 && (reinterpret_cast<uintptr_t>(output) & 15u) == 0) {
    const int vec_cols = hidden_size >> 3;
    const dim3 fin_grid(static_cast<unsigned int>((vec_cols + 255) / 256), static_cast<unsigned int>(num_rows));
    MoEPackedOffloadFinalizeVec8Kernel<CudaT><<<fin_grid, 256, 0, stream>>>(
        ws.fc2_out, ws.topk_scales, ws.d_cold_count, pinned_dev, num_rows, hidden_size, k, output,
        num_peers, peer_pinned_dev);
  } else {
    const dim3 fin_grid(static_cast<unsigned int>((hidden_size + 255) / 256), static_cast<unsigned int>(num_rows));
    MoEPackedOffloadFinalizeKernel<CudaT><<<fin_grid, 256, 0, stream>>>(
        ws.fc2_out, ws.topk_scales, ws.d_cold_count, pinned_dev, num_rows, hidden_size, k, output,
        num_peers, peer_pinned_dev);
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename CudaT>
Status DispatchMoEPackedOffloadDecodeCuda(
    cudaStream_t stream,
    const CudaT* input,
    const void* router_probs,
    const uint8_t* gpu_gate_bank,
    const uint8_t* gpu_up_bank,
    const uint8_t* gpu_down_bank,
    const int* d_expert_to_slot,
    int resident_slots,
    const MoEPackedParams& params,
    float tail_sub_threshold,
    int tail_sub_min_rank,
    float min_expert_weight,
    bool skip_tail_cold_only,
    void* d_decode_ws,
    MoEPackedDecodePinned* pinned_dev,
    CudaT* output,
    const uint8_t* const* d_uva_gate_ptrs,
    const uint8_t* const* d_uva_up_ptrs,
    const uint8_t* const* d_uva_down_ptrs,
    int uva_share_256,
    int active_rows,
    const int64_t* d_active_rows,
    const MoEPackedL2Prefetch* l2_prefetch,
    const int* d_peer_expert_to_slot,
    int num_peers,
    MoEPackedPeerDecodePinned* peer_pinned_dev,
    bool defer_wait_finalize) {
  if (params.num_rows == 0) return Status::OK();
  if (d_peer_expert_to_slot == nullptr || peer_pinned_dev == nullptr) {
    num_peers = 0;
  }
  const bool has_peers = num_peers > 0;
  if (!has_peers) {
    d_peer_expert_to_slot = nullptr;
    peer_pinned_dev = nullptr;
  }
  const int eff_rows = (active_rows > 0 && active_rows < params.num_rows) ? active_rows : params.num_rows;
  const int total_routes = eff_rows * params.k;
  const int max_tiles = total_routes;
  constexpr bool kIsBf16 = std::is_same<CudaT, __nv_bfloat16>::value;
  const bool is_exl3 = gguf_quant::IsTrellisMoEAnyType(params.gate_type);
  const int eff_uva_share = ((is_exl3 || (kIsBf16 && params.bf16_tc_supported)) &&
                             d_uva_gate_ptrs != nullptr && d_uva_up_ptrs != nullptr && d_uva_down_ptrs != nullptr)
                                ? uva_share_256
                                : 0;

  const MoEPackedDecodeWorkspace<CudaT> ws = CarveMoEPackedDecodeWorkspace<CudaT>(d_decode_ws, params.inter_size);
  int* d_seq_counter = ws.d_seq_counter;
  int* d_cold_count = ws.d_cold_count;
  float* topk_scales = ws.topk_scales;
  int* topk_indices = ws.topk_indices;
  int* sorted_routes = ws.sorted_routes;
  MoEPackedTile* tiles = ws.tiles;
  int* d_num_tiles = ws.d_num_tiles;
  int* uva_sorted_routes = ws.uva_sorted_routes;
  MoEPackedTile* uva_tiles = ws.uva_tiles;
  int* d_uva_num_tiles = ws.d_uva_num_tiles;
  CudaT* fc1_out = ws.fc1_out;
  CudaT* fc2_out = ws.fc2_out;

  // 1. Router (sigmoid+bias or softmax + TopK, fused into classify below when standard 512-expert softmax applies)
  static const bool fuse_route =
      onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_FUSED_ROUTE", 1) != 0;
  const bool tail_sub = tail_sub_threshold > 0.0f && params.num_rows <= kMoEPackedMaxDecodeRows &&
                        tail_sub_min_rank < params.k;
  const bool fused_topk = fuse_route && !tail_sub && !params.sigmoid_routing && !params.router_is_float &&
                          params.num_experts == 512 && params.num_rows <= kMoEPackedMaxDecodeRows;
  const dim3 route_grid(static_cast<unsigned int>((params.num_rows + 7) / 8));
  if (!fused_topk) {
    if (params.sigmoid_routing) {
      const auto route_sig = [&](const auto* logits) {
        return DispatchSigmoidBiasRouting(
            logits, params.router_bias, topk_indices, topk_scales,
            params.num_rows, params.num_experts, params.k, params.normalize_routing_weights,
            params.routed_scaling_factor, params.routing_epsilon, stream);
      };
      ORT_RETURN_IF_ERROR(CUDA_CALL(params.router_is_float ? route_sig(static_cast<const float*>(router_probs))
                                                           : route_sig(static_cast<const CudaT*>(router_probs))));
    } else if (params.router_is_float) {
      MoEPackedSoftmaxTopKGenericKernel<float><<<route_grid, 256, 0, stream>>>(
          static_cast<const float*>(router_probs), topk_scales, topk_indices,
          params.num_rows, params.num_experts, params.k, params.normalize_routing_weights);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    } else if (params.num_experts == 512) {
      MoEPackedSoftmaxTopK512Kernel<CudaT><<<route_grid, 256, 0, stream>>>(
          static_cast<const CudaT*>(router_probs), topk_scales, topk_indices,
          params.num_rows, params.k, params.normalize_routing_weights);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    } else {
      MoEPackedSoftmaxTopKGenericKernel<CudaT><<<route_grid, 256, 0, stream>>>(
          static_cast<const CudaT*>(router_probs), topk_scales, topk_indices,
          params.num_rows, params.num_experts, params.k, params.normalize_routing_weights);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    }
  }

  // 2. Optional Tail Expert Substitution (substitutes low-probability cold tail experts with resident GPU experts)
  if (tail_sub) {
    if (params.sigmoid_routing) {
      const int logits_dt = params.router_is_float
                                ? 0
                                : (std::is_same<CudaT, __nv_bfloat16>::value ? 2 : 1);
      ORT_RETURN_IF_ERROR(CUDA_CALL(onnxruntime::contrib::cuda::LaunchQMoESigmoidTailSubstitution(
          router_probs, logits_dt, params.router_bias, 0, topk_scales, topk_indices, d_expert_to_slot,
          params.num_rows, params.num_experts, params.k, tail_sub_min_rank,
          tail_sub_threshold, params.normalize_routing_weights, params.routed_scaling_factor, stream, nullptr,
          params.routing_epsilon, d_active_rows)));
    } else if (params.router_is_float) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(onnxruntime::contrib::cuda::LaunchQMoETailSubstitution(
          static_cast<const float*>(router_probs), topk_scales, topk_indices, d_expert_to_slot,
          params.num_rows, params.num_experts, params.k, tail_sub_min_rank,
          tail_sub_threshold, params.normalize_routing_weights, stream, nullptr, d_active_rows)));
    } else {
      ORT_RETURN_IF_ERROR(CUDA_CALL(onnxruntime::contrib::cuda::LaunchQMoETailSubstitution(
          static_cast<const CudaT*>(router_probs), topk_scales, topk_indices, d_expert_to_slot,
          params.num_rows, params.num_experts, params.k, tail_sub_min_rank,
          tail_sub_threshold, params.normalize_routing_weights, stream, nullptr, d_active_rows)));
    }
  }

  // 3. Classify resident vs GPU-UVA vs CPU-cold routes, ring the CPU doorbell, then build the GPU tiles
  if (fused_topk) {
    // Programmatic dependent launch behind the router (the kernel waits before reading anything); a plain launch when
    // the image lacks sm_90 code, whose kernel would not wait, or when the driver rejects the attribute.
    const auto classify = MoEPackedOffloadClassifyAndBuildTilesKernel<8, CudaT, true>;
    static onnxruntime::cuda::CudaPerDeviceFlag classify_sm90_image;
    const bool classify_pdl = classify_sm90_image.Get(
        [classify](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, classify); });
    bool launched = false;
    if (classify_pdl) {
      cudaLaunchConfig_t config = {};
      config.gridDim = dim3(1);
      config.blockDim = dim3(512);
      config.stream = stream;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      config.attrs = attr;
      config.numAttrs = 1;
      launched = cudaLaunchKernelEx(
                     &config, classify, input, topk_scales, topk_indices, d_expert_to_slot, d_peer_expert_to_slot,
                     params.num_rows, params.num_experts, params.hidden_size, params.k, resident_slots, num_peers,
                     min_expert_weight, skip_tail_cold_only, sorted_routes, tiles, d_num_tiles, d_seq_counter,
                     d_cold_count, pinned_dev, peer_pinned_dev, d_uva_gate_ptrs, d_uva_up_ptrs, d_uva_down_ptrs, eff_uva_share, uva_sorted_routes, uva_tiles,
                     d_uva_num_tiles, eff_rows, d_active_rows, static_cast<const CudaT*>(router_probs),
                     params.normalize_routing_weights) == cudaSuccess;
      if (!launched) static_cast<void>(cudaGetLastError());
    }
    if (!launched) {
      classify<<<1, 512, 0, stream>>>(
          input, topk_scales, topk_indices, d_expert_to_slot, d_peer_expert_to_slot, params.num_rows,
          params.num_experts, params.hidden_size, params.k, resident_slots, num_peers, min_expert_weight,
          skip_tail_cold_only, sorted_routes, tiles, d_num_tiles, d_seq_counter, d_cold_count, pinned_dev,
          peer_pinned_dev, d_uva_gate_ptrs, d_uva_up_ptrs, d_uva_down_ptrs, eff_uva_share,
          uva_sorted_routes, uva_tiles, d_uva_num_tiles, eff_rows, d_active_rows,
          static_cast<const CudaT*>(router_probs), params.normalize_routing_weights);
    }
  } else {
    MoEPackedOffloadClassifyAndBuildTilesKernel<8, CudaT><<<1, 512, 0, stream>>>(
        input, topk_scales, topk_indices, d_expert_to_slot, d_peer_expert_to_slot, params.num_rows,
        params.num_experts, params.hidden_size, params.k, resident_slots, num_peers, min_expert_weight,
        skip_tail_cold_only, sorted_routes, tiles, d_num_tiles, d_seq_counter, d_cold_count, pinned_dev,
        peer_pinned_dev, d_uva_gate_ptrs, d_uva_up_ptrs, d_uva_down_ptrs, eff_uva_share,
        uva_sorted_routes, uva_tiles, d_uva_num_tiles, eff_rows, d_active_rows);
  }
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  // 4. Execute GPU-resident expert tiles + PCIe UVA cold-expert tiles on Tensor Cores (overlapped with CPU doorbell)
  if (resident_slots > 0 && gpu_gate_bank != nullptr && gpu_up_bank != nullptr && gpu_down_bank != nullptr) {
    bool launched_tensor_cores = false;
    if constexpr (std::is_same<CudaT, __nv_bfloat16>::value) {
      // compute_75 PTX JIT-compiled on SM80+ has an empty MMA body; GetMoEPackedBf16KernelSupport detects it.
      if (params.bf16_tc_supported && !is_exl3) {
        const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 7) / 8),
                            static_cast<unsigned int>(max_tiles));
        if (!LaunchMoEPackedFc1Pipe(stream, input, gpu_gate_bank, gpu_up_bank, sorted_routes, tiles, d_num_tiles,
                                    params, fc1_out)) {
          LaunchMoEPackedFc1DecodeBf16TcDispatch(
              stream, fc1_grid, input, gpu_gate_bank, gpu_up_bank, sorted_routes, tiles, d_num_tiles, params, fc1_out);
        }
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

        const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 15) / 16),
                            static_cast<unsigned int>(max_tiles));
        if (!LaunchMoEPackedFc2Pipe(stream, fc1_out, gpu_down_bank, sorted_routes, tiles, d_num_tiles, params,
                                    fc2_out)) {
          LaunchMoEPackedFc2DecodeBf16TcDispatch(
              stream, fc2_grid, fc1_out, gpu_down_bank, sorted_routes, tiles, d_num_tiles, params, fc2_out);
        }
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
        launched_tensor_cores = true;
      }
    }
    if (!launched_tensor_cores) {
      ORT_RETURN_IF_ERROR(LaunchMoEPackedSimtTiles<CudaT>(
          stream, input, gpu_gate_bank, gpu_up_bank, gpu_down_bank, sorted_routes, tiles, d_num_tiles, max_tiles,
          params, fc1_out, fc2_out));
    }
  }
  if (is_exl3 && eff_uva_share > 0) {
    const int max_uva_tiles = std::min(max_tiles, ((total_routes * eff_uva_share + 255) >> 8) + 8);
    ORT_RETURN_IF_ERROR(LaunchMoEPackedExl3Tiles<CudaT>(
        stream, input, nullptr, nullptr, nullptr, uva_sorted_routes, uva_tiles, d_uva_num_tiles, max_uva_tiles,
        params, fc1_out, fc2_out, d_uva_gate_ptrs, d_uva_up_ptrs, d_uva_down_ptrs));
  } else if constexpr (std::is_same<CudaT, __nv_bfloat16>::value) {
    if (eff_uva_share > 0) {
      const int max_uva_tiles = std::min(max_tiles, ((total_routes * eff_uva_share + 255) >> 8) + 8);
      const dim3 uva_fc1_grid(static_cast<unsigned int>((params.inter_size + 7) / 8),
                              static_cast<unsigned int>(max_uva_tiles));
      LaunchMoEPackedFc1DecodeBf16TcDispatch(
          stream, uva_fc1_grid, input, nullptr, nullptr, uva_sorted_routes, uva_tiles, d_uva_num_tiles,
          params, fc1_out, d_uva_gate_ptrs, d_uva_up_ptrs);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

      const dim3 uva_fc2_grid(static_cast<unsigned int>((params.hidden_size + 15) / 16),
                              static_cast<unsigned int>(max_uva_tiles));
      LaunchMoEPackedFc2DecodeBf16TcDispatch(
          stream, uva_fc2_grid, fc1_out, nullptr, uva_sorted_routes, uva_tiles, d_uva_num_tiles,
          params, fc2_out, d_uva_down_ptrs);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    }
  }

  if (defer_wait_finalize) {
    // The shared-expert bridge runs the wait + finalize after the overlapped shared-expert work.
    return Status::OK();
  }

  // 5. Wait for CPU doorbell completion and combine resident + cold outputs. While the CPU experts run, a side
  // stream pulls the next layer's dense weights into L2; the next MoE layer joins it. The wait publishes its end in
  // the padding of the cold-count slot (workspace slots are 256-byte aligned).
  int* d_wait_done = nullptr;
  if (l2_prefetch != nullptr && l2_prefetch->ranges.count > 0) {
    d_wait_done = d_cold_count + 16;
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(l2_prefetch->fork, stream)));
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(l2_prefetch->side, l2_prefetch->fork, 0)));
    MoEPackedL2PrefetchKernel<<<kMoEPackedL2PrefetchBlocks, 32, 0, l2_prefetch->side>>>(
        l2_prefetch->ranges, d_seq_counter, d_cold_count, d_wait_done);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(l2_prefetch->join, l2_prefetch->side)));
  }
  static const bool fuse_wait =
      onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_FUSED_WAIT", 1) != 0;
  // IO-bound output may only be element-aligned.
  const bool vec8 = (params.hidden_size & 7) == 0 && (reinterpret_cast<uintptr_t>(output) & 15u) == 0;
  if (fuse_wait && vec8 && !has_peers) {
    const dim3 fin_grid(static_cast<unsigned int>(((params.hidden_size >> 3) + 255) / 256),
                        static_cast<unsigned int>(params.num_rows));
    MoEPackedOffloadWaitFinalizeVec8Kernel<CudaT><<<fin_grid, 256, 0, stream>>>(
        fc2_out, topk_scales, d_seq_counter, d_cold_count, pinned_dev, d_wait_done, params.num_rows,
        params.hidden_size, params.k, output);
    RecordMoEPackedWaitNode(stream, output, static_cast<size_t>(params.num_rows) * params.hidden_size * sizeof(CudaT));
    return CUDA_CALL(cudaGetLastError());
  }
  return DispatchMoEPackedWaitAndFinalizeCuda<CudaT>(
      stream, params.num_rows, params.hidden_size, params.inter_size, params.k, d_decode_ws, pinned_dev,
      num_peers, peer_pinned_dev, d_wait_done, output);
}

template <typename CudaT>
Status DispatchMoEPackedPeerDecodeStepCuda(
    cudaStream_t peer_stream,
    const uint8_t* peer_gate_bank,
    const uint8_t* peer_up_bank,
    const uint8_t* peer_down_bank,
    int peer_resident_slots,
    const MoEPackedParams& params,
    void* d_peer_decode_ws,
    const MoEPackedDecodePinned* primary_pinned_on_peer,
    MoEPackedPeerDecodePinned* peer_pinned_on_peer,
    const volatile int32_t* cancel_flag) {
  if (params.num_rows <= 0) return Status::OK();
  const int max_tiles = params.num_rows * params.k;

  uint8_t* ws_ptr = static_cast<uint8_t*>(d_peer_decode_ws);
  int* d_peer_last_seq = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(sizeof(int));

  int* d_peer_count = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(sizeof(int));

  unsigned int* d_peer_arrive = reinterpret_cast<unsigned int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(sizeof(unsigned int));

  int* d_num_tiles = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(sizeof(int));

  int* d_peer_routes = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));

  float* d_peer_scales = reinterpret_cast<float*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(float));

  int* d_sorted_routes = reinterpret_cast<int*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(int));

  MoEPackedTile* d_tiles = reinterpret_cast<MoEPackedTile*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * sizeof(MoEPackedTile));

  CudaT* d_peer_input = reinterpret_cast<CudaT*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRows) * kMoEPackedMaxHiddenSize * sizeof(CudaT));

  CudaT* d_fc1_out = reinterpret_cast<CudaT*>(ws_ptr);
  ws_ptr += AlignUpWorkspace(static_cast<size_t>(kMoEPackedMaxDecodeRoutes) * params.inter_size * sizeof(CudaT));

  CudaT* d_fc2_out = reinterpret_cast<CudaT*>(ws_ptr);

  MoEPackedPeerWaitAndBuildTilesKernel<8, CudaT><<<1, 512, 0, peer_stream>>>(
      primary_pinned_on_peer, peer_pinned_on_peer, peer_resident_slots, params.hidden_size,
      d_peer_last_seq, d_peer_count, d_peer_routes, d_peer_scales,
      d_sorted_routes, d_tiles, d_num_tiles, d_peer_input, cancel_flag);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  if (peer_resident_slots > 0 && peer_gate_bank != nullptr && peer_up_bank != nullptr && peer_down_bank != nullptr) {
    bool launched_tc = false;
    if constexpr (std::is_same<CudaT, __nv_bfloat16>::value) {
      if (params.bf16_tc_supported && !gguf_quant::IsTrellisMoEAnyType(params.gate_type)) {
        const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 7) / 8),
                            static_cast<unsigned int>(max_tiles));
        if (!LaunchMoEPackedFc1Pipe(peer_stream, d_peer_input, peer_gate_bank, peer_up_bank, d_sorted_routes,
                                    d_tiles, d_num_tiles, params, d_fc1_out)) {
          LaunchMoEPackedFc1DecodeBf16TcDispatch(
              peer_stream, fc1_grid, d_peer_input, peer_gate_bank, peer_up_bank,
              d_sorted_routes, d_tiles, d_num_tiles, params, d_fc1_out);
        }
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

        const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 15) / 16),
                            static_cast<unsigned int>(max_tiles));
        if (!LaunchMoEPackedFc2Pipe(peer_stream, d_fc1_out, peer_down_bank, d_sorted_routes, d_tiles, d_num_tiles,
                                    params, d_fc2_out)) {
          LaunchMoEPackedFc2DecodeBf16TcDispatch(
              peer_stream, fc2_grid, d_fc1_out, peer_down_bank,
              d_sorted_routes, d_tiles, d_num_tiles, params, d_fc2_out);
        }
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
        launched_tc = true;
      }
    }
    if (!launched_tc) {
      ORT_RETURN_IF_ERROR(LaunchMoEPackedSimtTiles<CudaT>(
          peer_stream, d_peer_input, peer_gate_bank, peer_up_bank, peer_down_bank,
          d_sorted_routes, d_tiles, d_num_tiles, max_tiles, params, d_fc1_out, d_fc2_out));
    }
  }

  const dim3 red_grid(static_cast<unsigned int>(params.num_rows));
  MoEPackedPeerReduceAndDoneKernel<CudaT><<<red_grid, 256, 0, peer_stream>>>(
      d_fc2_out, d_peer_last_seq, d_peer_count, d_peer_routes, d_peer_scales,
      d_peer_arrive, peer_pinned_on_peer, params.hidden_size, params.k);
  return CUDA_CALL(cudaGetLastError());
}

}  // namespace

namespace {

struct MoEPackedWaitNode {
  cudaStream_t stream = nullptr;
  unsigned long long capture_id = 0;
  cudaGraphNode_t node = nullptr;
  uintptr_t output_begin = 0;
  uintptr_t output_end = 0;
};

// The ops of one session run execute on one thread; a query from another thread finds no record and falls back.
thread_local MoEPackedWaitNode t_moe_packed_wait_node;

// The single node the next kernel captured on `stream` will depend on (and the capture id), or nullptr.
cudaGraphNode_t SoleCaptureDependency(cudaStream_t stream, unsigned long long& capture_id) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  const cudaGraphNode_t* deps = nullptr;
  size_t count = 0;
#if CUDART_VERSION >= 13000
  const cudaError_t err = cudaStreamGetCaptureInfo(stream, &status, &capture_id, nullptr, &deps, nullptr, &count);
#else
  const cudaError_t err = cudaStreamGetCaptureInfo(stream, &status, &capture_id, nullptr, &deps, &count);
#endif
  if (err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return nullptr;
  }
  return status == cudaStreamCaptureStatusActive && count == 1 ? deps[0] : nullptr;
}

}  // namespace

void RecordMoEPackedWaitNode(cudaStream_t stream, const void* output, size_t output_bytes) {
  MoEPackedWaitNode& record = t_moe_packed_wait_node;
  record.node = SoleCaptureDependency(stream, record.capture_id);
  record.stream = stream;
  record.output_begin = reinterpret_cast<uintptr_t>(output);
  record.output_end = record.output_begin + output_bytes;
}

bool DirectlyFollowsMoEPackedWait(cudaStream_t stream, const void* input, size_t input_bytes) {
  const MoEPackedWaitNode& record = t_moe_packed_wait_node;
  if (record.node == nullptr || record.stream != stream) return false;
  const uintptr_t begin = reinterpret_cast<uintptr_t>(input);
  if (begin < record.output_end && record.output_begin < begin + input_bytes) return false;
  unsigned long long capture_id = 0;
  return SoleCaptureDependency(stream, capture_id) == record.node && capture_id == record.capture_id;
}

Status GetMoEPackedWorkspaceBytes(const MoEPackedParams& params, size_t elem_bytes,
                                  MoEPackedWorkspaceMode mode, size_t& workspace_bytes) {
  ORT_RETURN_IF_NOT(params.num_rows >= 0 && params.num_rows <= kMoEPackedMaxOffloadChunkRows &&
                        params.k > 0 && params.k <= 32 &&
                        params.num_experts > 0 && params.num_experts <= kMoEPackedMaxExperts &&
                        params.hidden_size > 0 && params.hidden_size <= kMoEPackedMaxDimension &&
                        params.inter_size > 0 && params.inter_size <= kMoEPackedMaxDimension &&
                        elem_bytes == 2,
                    "MoEPacked workspace parameters exceed the supported range");
  if (params.num_rows == 0) {
    workspace_bytes = 0;
    return Status::OK();
  }
  const size_t total_routes = SafeInt<size_t>(params.num_rows) * params.k;
  const size_t max_tiles =
      (total_routes <= 128) ? total_routes : ((total_routes + 7) / 8 + static_cast<size_t>(params.num_experts));
  size_t bytes = 0;
  const auto add_buffer = [&bytes](size_t count, size_t element_bytes) {
    size_t buffer_bytes = 0;
    if (!IAllocator::CalcMemSizeForArrayWithAlignment(count, element_bytes, 256, &buffer_bytes) ||
        buffer_bytes > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) - bytes) {
      return false;
    }
    bytes += buffer_bytes;
    return true;
  };
  ORT_RETURN_IF_NOT(add_buffer(total_routes, sizeof(float)) &&
                        add_buffer(total_routes, sizeof(int)) &&
                        add_buffer(total_routes, sizeof(int)) &&
                        add_buffer(max_tiles, sizeof(MoEPackedTile)) &&
                        add_buffer(1, sizeof(int)) &&
                        add_buffer(SafeInt<size_t>(total_routes) * params.inter_size, elem_bytes) &&
                        add_buffer(SafeInt<size_t>(total_routes) * params.hidden_size, elem_bytes),
                    "MoEPacked workspace byte size exceeds the supported address range");
#ifdef ORT_ENABLE_BLOCKQUANT_SM120
  const bool sm120_fc1_eligible =
      params.gate_type == gguf_quant::kGgmlTypeNVFP4 && params.up_type == gguf_quant::kGgmlTypeNVFP4 &&
      (params.hidden_size & 63) == 0 && (params.gate_row_bytes & 3) == 0 && (params.up_row_bytes & 3) == 0;
  const bool sm120_fc2_eligible =
      params.down_type == gguf_quant::kGgmlTypeNVFP4 &&
      (params.inter_size & 63) == 0 && (params.down_row_bytes & 3) == 0;
  if (total_routes > 128 && IsMoEPackedMxf4Sm120Available() && (sm120_fc1_eligible || sm120_fc2_eligible)) {
    const size_t fc1_q = sm120_fc1_eligible
                             ? (AlignUpWorkspace(SafeInt<size_t>(params.num_rows) * ((params.hidden_size + 1) / 2), 1) +
                                AlignUpWorkspace(SafeInt<size_t>(params.num_rows) * ((params.hidden_size + 15) / 16), 1) +
                                AlignUpWorkspace(params.num_rows, sizeof(float)))
                             : 0;
    const size_t fc2_q = sm120_fc2_eligible
                             ? (AlignUpWorkspace(SafeInt<size_t>(total_routes) * ((params.inter_size + 1) / 2), 1) +
                                AlignUpWorkspace(SafeInt<size_t>(total_routes) * ((params.inter_size + 15) / 16), 1) +
                                AlignUpWorkspace(total_routes, sizeof(float)))
                             : 0;
    ORT_RETURN_IF_NOT(add_buffer(std::max(fc1_q, fc2_q), 1),
                      "MoEPacked SM120 NVFP4 workspace byte size exceeds the supported address range");
  }
#endif
  if (mode == MoEPackedWorkspaceMode::FullDispatch) {
    ORT_RETURN_IF_NOT(add_buffer(GetTrellisPrefillPipeWorkspaceBytes(params, static_cast<int>(total_routes)), 1),
                      "MoEPacked trellis prefill workspace byte size exceeds the supported address range");
  }
  workspace_bytes = bytes;
  return Status::OK();
}

Status GetMoEPackedBf16KernelSupport(int device_id, bool& supported, bool* sm90_wgmma_supported) {
  int previous_device = -1;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&previous_device));
  auto restore_device = gsl::finally([previous_device, device_id]() {
    if (previous_device != device_id) {
      ORT_IGNORE_RETURN_VALUE(CUDA_CALL(cudaSetDevice(previous_device)));
    }
  });
  if (previous_device != device_id) {
    CUDA_RETURN_IF_ERROR(cudaSetDevice(device_id));
  }
  cudaFuncAttributes attributes{};
  // All BF16 MMA instantiations in this translation unit use the same virtual architecture.
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, MoEPackedFc1DecodeWarpKSplitKernel<8, 1, -1>));
  // binaryVersion can be >= 80 after JIT of compute_75 PTX, whose MMA body is still unsupported.
  supported = attributes.ptxVersion >= 80;
  if (sm90_wgmma_supported != nullptr) {
    *sm90_wgmma_supported = false;
#if defined(COMPILE_HOPPER_TMA_GEMMS)
    if (supported) {
      int major = 0;
      int minor = 0;
      CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id));
      CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id));
      if (major == 9 && minor == 0) {
        const cudaError_t sm90_err = InitMoEPackedSm90WgmmaKernels();
        if (sm90_err == cudaSuccess) {
          *sm90_wgmma_supported = true;
        } else if (sm90_err == cudaErrorNoKernelImageForDevice || sm90_err == cudaErrorInvalidDeviceFunction) {
          cudaGetLastError();
        } else {
          CUDA_RETURN_IF_ERROR(sm90_err);
        }
      }
    }
#endif
  }
  return Status::OK();
}

Status LaunchMoEPackedCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* input,
    const void* router_probs,
    const uint8_t* gate_weights,
    const uint8_t* up_weights,
    const uint8_t* down_weights,
    const MoEPackedParams& params,
    void* workspace,
    void* output,
    const int64_t* d_active_rows) {
  if (is_bf16) {
    return DispatchMoEPackedCuda<__nv_bfloat16>(
        stream, static_cast<const __nv_bfloat16*>(input), router_probs,
        gate_weights, up_weights, down_weights, params, workspace, static_cast<__nv_bfloat16*>(output),
        d_active_rows);
  }
  return DispatchMoEPackedCuda<half>(
      stream, static_cast<const half*>(input), router_probs,
      gate_weights, up_weights, down_weights, params, workspace, static_cast<half*>(output),
      d_active_rows);
}

Status LaunchMoEPackedOffloadDecodeCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* input,
    const void* router_probs,
    const uint8_t* gpu_gate_bank,
    const uint8_t* gpu_up_bank,
    const uint8_t* gpu_down_bank,
    const int* d_expert_to_slot,
    int resident_slots,
    const MoEPackedParams& params,
    float tail_sub_threshold,
    int tail_sub_min_rank,
    float min_expert_weight,
    bool skip_tail_cold_only,
    void* d_decode_ws,
    MoEPackedDecodePinned* pinned_dev,
    void* output,
    const uint8_t* const* d_uva_gate_ptrs,
    const uint8_t* const* d_uva_up_ptrs,
    const uint8_t* const* d_uva_down_ptrs,
    int uva_share_256,
    int active_rows,
    const int64_t* d_active_rows,
    const MoEPackedL2Prefetch* l2_prefetch,
    const int* d_peer_expert_to_slot,
    int num_peers,
    MoEPackedPeerDecodePinned* peer_pinned_dev,
    bool defer_wait_finalize) {
  if (is_bf16) {
    return DispatchMoEPackedOffloadDecodeCuda<__nv_bfloat16>(
        stream, static_cast<const __nv_bfloat16*>(input), router_probs,
        gpu_gate_bank, gpu_up_bank, gpu_down_bank, d_expert_to_slot, resident_slots, params,
        tail_sub_threshold, tail_sub_min_rank, min_expert_weight, skip_tail_cold_only,
        d_decode_ws, pinned_dev, static_cast<__nv_bfloat16*>(output),
        d_uva_gate_ptrs, d_uva_up_ptrs, d_uva_down_ptrs, uva_share_256, active_rows, d_active_rows, l2_prefetch,
        d_peer_expert_to_slot, num_peers, peer_pinned_dev, defer_wait_finalize);
  }
  return DispatchMoEPackedOffloadDecodeCuda<half>(
      stream, static_cast<const half*>(input), router_probs,
      gpu_gate_bank, gpu_up_bank, gpu_down_bank, d_expert_to_slot, resident_slots, params,
      tail_sub_threshold, tail_sub_min_rank, min_expert_weight, skip_tail_cold_only,
      d_decode_ws, pinned_dev, static_cast<half*>(output),
      d_uva_gate_ptrs, d_uva_up_ptrs, d_uva_down_ptrs, uva_share_256, active_rows, d_active_rows, l2_prefetch,
      d_peer_expert_to_slot, num_peers, peer_pinned_dev, defer_wait_finalize);
}

Status LaunchMoEPackedDeferredFinalizeCuda(
    cudaStream_t stream,
    bool is_bf16,
    int num_rows,
    int hidden_size,
    int inter_size,
    int k,
    void* d_decode_ws,
    MoEPackedDecodePinned* pinned_dev,
    int num_peers,
    MoEPackedPeerDecodePinned* peer_pinned_dev,
    void* output) {
  if (is_bf16) {
    return DispatchMoEPackedWaitAndFinalizeCuda<__nv_bfloat16>(
        stream, num_rows, hidden_size, inter_size, k, d_decode_ws, pinned_dev,
        num_peers, peer_pinned_dev, nullptr, static_cast<__nv_bfloat16*>(output));
  }
  return DispatchMoEPackedWaitAndFinalizeCuda<half>(
      stream, num_rows, hidden_size, inter_size, k, d_decode_ws, pinned_dev,
      num_peers, peer_pinned_dev, nullptr, static_cast<half*>(output));
}

Status LaunchMoEPackedPeerDecodeStepCuda(
    cudaStream_t peer_stream,
    bool is_bf16,
    const uint8_t* peer_gate_bank,
    const uint8_t* peer_up_bank,
    const uint8_t* peer_down_bank,
    int peer_resident_slots,
    const MoEPackedParams& params,
    void* d_peer_decode_ws,
    const MoEPackedDecodePinned* primary_pinned_on_peer,
    MoEPackedPeerDecodePinned* peer_pinned_on_peer,
    const volatile int32_t* cancel_flag) {
  if (is_bf16) {
    return DispatchMoEPackedPeerDecodeStepCuda<__nv_bfloat16>(
        peer_stream, peer_gate_bank, peer_up_bank, peer_down_bank, peer_resident_slots,
        params, d_peer_decode_ws, primary_pinned_on_peer, peer_pinned_on_peer, cancel_flag);
  }
  return DispatchMoEPackedPeerDecodeStepCuda<half>(
      peer_stream, peer_gate_bank, peer_up_bank, peer_down_bank, peer_resident_slots,
      params, d_peer_decode_ws, primary_pinned_on_peer, peer_pinned_on_peer, cancel_flag);
}

Status LaunchMoEPackedAddInplaceCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* addend,
    int64_t num_elements,
    void* inout) {
  if (num_elements <= 0) return Status::OK();
  if ((num_elements & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(addend) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(inout) & 15u) == 0) {
    const int64_t vec8 = num_elements >> 3;
    const dim3 grid(static_cast<unsigned int>((vec8 + 255) / 256));
    if (is_bf16) {
      MoEPackedAddInplaceVec8Kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(addend), vec8, static_cast<__nv_bfloat16*>(inout));
    } else {
      MoEPackedAddInplaceVec8Kernel<half><<<grid, 256, 0, stream>>>(
          static_cast<const half*>(addend), vec8, static_cast<half*>(inout));
    }
  } else {
    const dim3 grid(static_cast<unsigned int>((num_elements + 255) / 256));
    if (is_bf16) {
      MoEPackedAddInplaceScalarKernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(addend), num_elements, static_cast<__nv_bfloat16*>(inout));
    } else {
      MoEPackedAddInplaceScalarKernel<half><<<grid, 256, 0, stream>>>(
          static_cast<const half*>(addend), num_elements, static_cast<half*>(inout));
    }
  }
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchMoEPackedSoftmaxTopKCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* router_probs,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales) {
  if (num_rows <= 0) return Status::OK();
  const dim3 route_grid(static_cast<unsigned int>((num_rows + 7) / 8));
  if (is_bf16) {
    if (num_experts == 512) {
      MoEPackedSoftmaxTopK512Kernel<__nv_bfloat16><<<route_grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(router_probs), topk_scales, topk_indices, num_rows, k, normalize_scales);
    } else {
      MoEPackedSoftmaxTopKGenericKernel<__nv_bfloat16><<<route_grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(router_probs), topk_scales, topk_indices, num_rows, num_experts, k,
          normalize_scales);
    }
  } else {
    if (num_experts == 512) {
      MoEPackedSoftmaxTopK512Kernel<half><<<route_grid, 256, 0, stream>>>(
          static_cast<const half*>(router_probs), topk_scales, topk_indices, num_rows, k, normalize_scales);
    } else {
      MoEPackedSoftmaxTopKGenericKernel<half><<<route_grid, 256, 0, stream>>>(
          static_cast<const half*>(router_probs), topk_scales, topk_indices, num_rows, num_experts, k,
          normalize_scales);
    }
  }
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchMoEPackedRoutingCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* router_probs,
    const MoEPackedParams& params,
    float* topk_scales,
    int* topk_indices) {
  if (params.num_rows <= 0) return Status::OK();
  if (params.sigmoid_routing) {
    if (params.router_is_float) {
      return CUDA_CALL(DispatchSigmoidBiasRouting(
          static_cast<const float*>(router_probs), params.router_bias, topk_indices, topk_scales,
          params.num_rows, params.num_experts, params.k, params.normalize_routing_weights,
          params.routed_scaling_factor, params.routing_epsilon, stream));
    }
    if (is_bf16) {
      return CUDA_CALL(DispatchSigmoidBiasRouting(
          static_cast<const __nv_bfloat16*>(router_probs), params.router_bias, topk_indices, topk_scales,
          params.num_rows, params.num_experts, params.k, params.normalize_routing_weights,
          params.routed_scaling_factor, params.routing_epsilon, stream));
    }
    return CUDA_CALL(DispatchSigmoidBiasRouting(
        static_cast<const half*>(router_probs), params.router_bias, topk_indices, topk_scales,
        params.num_rows, params.num_experts, params.k, params.normalize_routing_weights,
        params.routed_scaling_factor, params.routing_epsilon, stream));
  }
  if (params.router_is_float) {
    const dim3 route_grid(static_cast<unsigned int>((params.num_rows + 7) / 8));
    MoEPackedSoftmaxTopKGenericKernel<float><<<route_grid, 256, 0, stream>>>(
        static_cast<const float*>(router_probs), topk_scales, topk_indices,
        params.num_rows, params.num_experts, params.k, params.normalize_routing_weights);
    return CUDA_CALL(cudaGetLastError());
  }
  return LaunchMoEPackedSoftmaxTopKCuda(
      stream, is_bf16, router_probs, topk_scales, topk_indices,
      params.num_rows, params.num_experts, params.k, params.normalize_routing_weights);
}

Status LaunchMoEPackedBuildResidentTilesCuda(
    cudaStream_t stream,
    int tile_cap,
    const int* d_topk_indices,
    const int* d_expert_to_slot,
    int active_physical_slots,
    int total_routes,
    int num_experts,
    int* d_sorted_routes,
    MoEPackedTile* d_tiles,
    int* d_num_tiles,
    int* d_exp_counts) {
  ORT_RETURN_IF_NOT(active_physical_slots <= kMoEPackedMaxExperts && num_experts <= kMoEPackedMaxExperts,
                    "MoEPacked resident tile builder exceeds kMoEPackedMaxExperts");
  if (total_routes <= 0 || (active_physical_slots <= 0 && d_exp_counts == nullptr)) {
    if (d_exp_counts != nullptr && num_experts > 0) {
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaMemsetAsync(d_exp_counts, 0, static_cast<size_t>(num_experts) * sizeof(int), stream)));
    }
    return CUDA_CALL(cudaMemsetAsync(d_num_tiles, 0, sizeof(int), stream));
  }
  if (tile_cap == 64) {
    BuildMoEPackedResidentTilesKernel<64><<<1, 512, 0, stream>>>(
        d_topk_indices, d_expert_to_slot, active_physical_slots, total_routes, num_experts,
        d_sorted_routes, d_tiles, d_num_tiles, d_exp_counts);
  } else if (tile_cap == 32) {
    BuildMoEPackedResidentTilesKernel<32><<<1, 512, 0, stream>>>(
        d_topk_indices, d_expert_to_slot, active_physical_slots, total_routes, num_experts,
        d_sorted_routes, d_tiles, d_num_tiles, d_exp_counts);
  } else {
    BuildMoEPackedResidentTilesKernel<8><<<1, 512, 0, stream>>>(
        d_topk_indices, d_expert_to_slot, active_physical_slots, total_routes, num_experts,
        d_sorted_routes, d_tiles, d_num_tiles, d_exp_counts);
  }
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchMoEPackedBuildWaveTilesCuda(
    cudaStream_t stream,
    int tile_cap,
    const int* d_topk_indices,
    const MoEPackedWaveExperts& wave_experts,
    int w_cnt,
    int total_routes,
    int num_experts,
    int* d_sorted_routes,
    MoEPackedTile* d_tiles,
    int* d_num_tiles) {
  ORT_RETURN_IF_NOT(w_cnt <= 32 && num_experts <= kMoEPackedMaxExperts,
                    "MoEPacked wave tile builder exceeds 32 wave experts or kMoEPackedMaxExperts");
  if (total_routes <= 0 || w_cnt <= 0) {
    return CUDA_CALL(cudaMemsetAsync(d_num_tiles, 0, sizeof(int), stream));
  }
  if (tile_cap == 64) {
    BuildMoEPackedWaveTilesKernel<64><<<1, 512, 0, stream>>>(
        d_topk_indices, wave_experts, w_cnt, total_routes, num_experts, d_sorted_routes, d_tiles, d_num_tiles);
  } else if (tile_cap == 32) {
    BuildMoEPackedWaveTilesKernel<32><<<1, 512, 0, stream>>>(
        d_topk_indices, wave_experts, w_cnt, total_routes, num_experts, d_sorted_routes, d_tiles, d_num_tiles);
  } else {
    BuildMoEPackedWaveTilesKernel<8><<<1, 512, 0, stream>>>(
        d_topk_indices, wave_experts, w_cnt, total_routes, num_experts, d_sorted_routes, d_tiles, d_num_tiles);
  }
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchMoEPackedGroupTilesCuda(
    cudaStream_t stream,
    bool is_bf16,
    bool use_prefill_tiles,
    const void* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank,
    const uint8_t* down_bank,
    const int* d_sorted_routes,
    const MoEPackedTile* d_tiles,
    const int* d_num_tiles,
    int max_tiles,
    const MoEPackedParams& params,
    void* d_fc1_out,
    void* d_fc2_out) {
  if (max_tiles <= 0) return Status::OK();
  if (gguf_quant::IsTrellisMoEAnyType(params.gate_type)) {
    // The EXL3/CPTC kernels take tiles of any route count; prefill tiles dispatch the 64-route chunked-K path.
    // Group launches accumulate into a shared fc2_out across resident and cold-expert passes, so it is not scratch.
    if (is_bf16) {
      return LaunchMoEPackedExl3Tiles<__nv_bfloat16>(
          stream, static_cast<const __nv_bfloat16*>(input), gate_bank, up_bank, down_bank, d_sorted_routes, d_tiles,
          d_num_tiles, max_tiles, params, static_cast<__nv_bfloat16*>(d_fc1_out),
          static_cast<__nv_bfloat16*>(d_fc2_out), nullptr, nullptr, nullptr, use_prefill_tiles, use_prefill_tiles,
          false, nullptr, 0, /*fc2_out_scratch=*/false);
    }
    return LaunchMoEPackedExl3Tiles<half>(
        stream, static_cast<const half*>(input), gate_bank, up_bank, down_bank, d_sorted_routes, d_tiles,
        d_num_tiles, max_tiles, params, static_cast<half*>(d_fc1_out), static_cast<half*>(d_fc2_out),
        nullptr, nullptr, nullptr, use_prefill_tiles, use_prefill_tiles,
        false, nullptr, 0, /*fc2_out_scratch=*/false);
  }
  // 32-route prefill tiles exist only for the BF16 tensor-core kernels; SIMT kernels stage 8 routes per tile.
  ORT_RETURN_IF(use_prefill_tiles && !(is_bf16 && params.bf16_tc_supported),
                "MoEPacked 32-route prefill tiles require BF16 tensor-core support");
  if (is_bf16 && params.bf16_tc_supported) {
    const auto* in_bf16 = static_cast<const __nv_bfloat16*>(input);
    auto* fc1_bf16 = static_cast<__nv_bfloat16*>(d_fc1_out);
    auto* fc2_bf16 = static_cast<__nv_bfloat16*>(d_fc2_out);
    if (use_prefill_tiles) {
      const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 63) / 64),
                          static_cast<unsigned int>(max_tiles));
      LaunchMoEPackedFc1Bf16TcDispatch<8>(
          stream, fc1_grid, in_bf16, gate_bank, up_bank, d_sorted_routes, d_tiles, d_num_tiles, params, fc1_bf16);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

      const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 127) / 128),
                          static_cast<unsigned int>(max_tiles));
      LaunchMoEPackedFc2Bf16TcDispatch<8>(
          stream, fc2_grid, fc1_bf16, down_bank, d_sorted_routes, d_tiles, d_num_tiles, params, fc2_bf16);
    } else {
      const dim3 fc1_grid(static_cast<unsigned int>((params.inter_size + 7) / 8),
                          static_cast<unsigned int>(max_tiles));
      LaunchMoEPackedFc1DecodeBf16TcDispatch(
          stream, fc1_grid, in_bf16, gate_bank, up_bank, d_sorted_routes, d_tiles, d_num_tiles, params, fc1_bf16);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

      const dim3 fc2_grid(static_cast<unsigned int>((params.hidden_size + 15) / 16),
                          static_cast<unsigned int>(max_tiles));
      LaunchMoEPackedFc2DecodeBf16TcDispatch(
          stream, fc2_grid, fc1_bf16, down_bank, d_sorted_routes, d_tiles, d_num_tiles, params, fc2_bf16);
    }
  } else if (is_bf16) {
    return LaunchMoEPackedSimtTiles<__nv_bfloat16>(
        stream, static_cast<const __nv_bfloat16*>(input), gate_bank, up_bank, down_bank, d_sorted_routes, d_tiles,
        d_num_tiles, max_tiles, params, static_cast<__nv_bfloat16*>(d_fc1_out), static_cast<__nv_bfloat16*>(d_fc2_out));
  } else {
    return LaunchMoEPackedSimtTiles<half>(
        stream, static_cast<const half*>(input), gate_bank, up_bank, down_bank, d_sorted_routes, d_tiles,
        d_num_tiles, max_tiles, params, static_cast<half*>(d_fc1_out), static_cast<half*>(d_fc2_out));
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedScatterRoutesVec8Kernel(
    const CudaT* __restrict__ src_rows,
    const int32_t* __restrict__ dst_route_indices,
    int num_cpu_routes,
    int hidden_size,
    CudaT* __restrict__ fc2_out) {
  const int i = static_cast<int>(blockIdx.y);
  const int col8 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
  if (i >= num_cpu_routes || col8 >= hidden_size) return;
  const int dst_r = dst_route_indices[i];
  const uint4 v = *reinterpret_cast<const uint4*>(src_rows + static_cast<int64_t>(i) * hidden_size + col8);
  *reinterpret_cast<uint4*>(fc2_out + static_cast<int64_t>(dst_r) * hidden_size + col8) = v;
}

template <typename CudaT>
__global__ __launch_bounds__(256) void MoEPackedScatterRoutesKernel(
    const CudaT* __restrict__ src_rows,
    const int32_t* __restrict__ dst_route_indices,
    int num_cpu_routes,
    int hidden_size,
    CudaT* __restrict__ fc2_out) {
  const int i = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= num_cpu_routes || col >= hidden_size) return;
  const int dst_r = dst_route_indices[i];
  fc2_out[static_cast<int64_t>(dst_r) * hidden_size + col] =
      src_rows[static_cast<int64_t>(i) * hidden_size + col];
}

Status LaunchMoEPackedScatterRoutesCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* d_src_rows,
    const int32_t* d_dst_route_indices,
    int num_cpu_routes,
    int hidden_size,
    void* d_fc2_out) {
  if (num_cpu_routes <= 0) return Status::OK();
  if ((hidden_size & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(d_src_rows) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(d_fc2_out) & 15u) == 0) {
    const int vec_cols = hidden_size >> 3;
    const dim3 grid(static_cast<unsigned int>((vec_cols + 255) / 256),
                    static_cast<unsigned int>(num_cpu_routes));
    if (is_bf16) {
      MoEPackedScatterRoutesVec8Kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(d_src_rows), d_dst_route_indices, num_cpu_routes, hidden_size,
          static_cast<__nv_bfloat16*>(d_fc2_out));
    } else {
      MoEPackedScatterRoutesVec8Kernel<half><<<grid, 256, 0, stream>>>(
          static_cast<const half*>(d_src_rows), d_dst_route_indices, num_cpu_routes, hidden_size,
          static_cast<half*>(d_fc2_out));
    }
    return CUDA_CALL(cudaGetLastError());
  }
  const dim3 grid(static_cast<unsigned int>((hidden_size + 255) / 256),
                  static_cast<unsigned int>(num_cpu_routes));
  if (is_bf16) {
    MoEPackedScatterRoutesKernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_src_rows), d_dst_route_indices, num_cpu_routes, hidden_size,
        static_cast<__nv_bfloat16*>(d_fc2_out));
  } else {
    MoEPackedScatterRoutesKernel<half><<<grid, 256, 0, stream>>>(
        static_cast<const half*>(d_src_rows), d_dst_route_indices, num_cpu_routes, hidden_size,
        static_cast<half*>(d_fc2_out));
  }
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchMoEPackedFinalizeOnlyCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* d_fc2_out,
    const float* d_topk_scales,
    int num_rows,
    int hidden_size,
    int k,
    void* output) {
  if (num_rows <= 0) return Status::OK();
  // Pruned and unexecuted routes have zero scales and unwritten fc2_out rows, so they are skipped rather than
  // multiplied. IO-bound output may only be element-aligned.
  if ((hidden_size & 7) == 0 && (reinterpret_cast<uintptr_t>(output) & 15u) == 0) {
    const int vec_cols = hidden_size >> 3;
    const dim3 fin_grid(static_cast<unsigned int>((vec_cols + 255) / 256),
                        static_cast<unsigned int>(num_rows));
    if (is_bf16) {
      MoEPackedFinalizeVec8Kernel<__nv_bfloat16, true><<<fin_grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(d_fc2_out), d_topk_scales, num_rows, hidden_size, k,
          static_cast<__nv_bfloat16*>(output));
    } else {
      MoEPackedFinalizeVec8Kernel<half, true><<<fin_grid, 256, 0, stream>>>(
          static_cast<const half*>(d_fc2_out), d_topk_scales, num_rows, hidden_size, k,
          static_cast<half*>(output));
    }
  } else {
    const dim3 fin_grid(static_cast<unsigned int>((hidden_size + 255) / 256),
                        static_cast<unsigned int>(num_rows));
    if (is_bf16) {
      MoEPackedFinalizeKernel<__nv_bfloat16, true><<<fin_grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(d_fc2_out), d_topk_scales, num_rows, hidden_size, k,
          static_cast<__nv_bfloat16*>(output));
    } else {
      MoEPackedFinalizeKernel<half, true><<<fin_grid, 256, 0, stream>>>(
          static_cast<const half*>(d_fc2_out), d_topk_scales, num_rows, hidden_size, k,
          static_cast<half*>(output));
    }
  }
  return CUDA_CALL(cudaGetLastError());
}

namespace {
template <typename CudaT, typename OutT>
__global__ __launch_bounds__(256) void MoEPackedFinalizePartialsKernel(
    const CudaT* __restrict__ fc2_out,
    const float* __restrict__ topk_scales,
    int num_rows,
    int hidden_size,
    int k,
    MoEPackedPeerPartials peer_partials,
    OutT* __restrict__ output) {
  const int row = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= num_rows || col >= hidden_size) return;
  const float* scales = topk_scales + static_cast<int64_t>(row) * k;
  const CudaT* row_fc2 = fc2_out + static_cast<int64_t>(row) * k * hidden_size + col;
  float sum = 0.0f;
  for (int r = 0; r < k; ++r) {
    const float sc = scales[r];
    if (sc == 0.0f) continue;
    sum += sc * gguf_cuda::CudaTypeToFloat<CudaT>(row_fc2[static_cast<int64_t>(r) * hidden_size]);
  }
  const int64_t elem = static_cast<int64_t>(row) * hidden_size + col;
  for (int p = 0; p < peer_partials.count; ++p) {
    sum += peer_partials.ptr[p][elem];
  }
  if constexpr (std::is_same_v<OutT, float>) {
    output[elem] = sum;
  } else {
    output[elem] = gguf_cuda::FloatToCudaType<OutT>(sum);
  }
}

template <typename OutT>
Status LaunchMoEPackedFinalizePartials(
    cudaStream_t stream, bool is_bf16, const void* d_fc2_out, const float* d_topk_scales, int num_rows,
    int hidden_size, int k, const MoEPackedPeerPartials& peer_partials, void* output) {
  if (num_rows <= 0 || hidden_size <= 0) return Status::OK();
  ORT_RETURN_IF_NOT(peer_partials.count >= 0 && peer_partials.count <= kMaxMoEPackedPeerDevices,
                    "Invalid MoEPacked peer partial count ", peer_partials.count);
  const dim3 grid(static_cast<unsigned int>((hidden_size + 255) / 256), static_cast<unsigned int>(num_rows));
  if (is_bf16) {
    using Out = std::conditional_t<std::is_same_v<OutT, float>, float, __nv_bfloat16>;
    MoEPackedFinalizePartialsKernel<__nv_bfloat16, Out><<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_fc2_out), d_topk_scales, num_rows, hidden_size, k, peer_partials,
        static_cast<Out*>(output));
  } else {
    using Out = std::conditional_t<std::is_same_v<OutT, float>, float, half>;
    MoEPackedFinalizePartialsKernel<half, Out><<<grid, 256, 0, stream>>>(
        static_cast<const half*>(d_fc2_out), d_topk_scales, num_rows, hidden_size, k, peer_partials,
        static_cast<Out*>(output));
  }
  return CUDA_CALL(cudaGetLastError());
}
}  // namespace

Status LaunchMoEPackedFinalizeOnlyF32Cuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* d_fc2_out,
    const float* d_topk_scales,
    int num_rows,
    int hidden_size,
    int k,
    float* output) {
  return LaunchMoEPackedFinalizePartials<float>(
      stream, is_bf16, d_fc2_out, d_topk_scales, num_rows, hidden_size, k, MoEPackedPeerPartials{}, output);
}

Status LaunchMoEPackedFinalizeWithPeerPartialsCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* d_fc2_out,
    const float* d_topk_scales,
    int num_rows,
    int hidden_size,
    int k,
    const MoEPackedPeerPartials& peer_partials,
    void* output) {
  return LaunchMoEPackedFinalizePartials<void>(
      stream, is_bf16, d_fc2_out, d_topk_scales, num_rows, hidden_size, k, peer_partials, output);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
