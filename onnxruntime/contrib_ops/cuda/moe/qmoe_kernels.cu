
// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/moe/qmoe_kernels.h"
#include "contrib_ops/cuda/moe/qmoe_fused_route.cuh"
#include "contrib_ops/cuda/moe/qmoe_int3_tc.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <mma.h>

#include <algorithm>
#include <cfloat>
#include <type_traits>

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4310 4459)
#endif
#include "contrib_ops/cuda/llm/moe_gemm/moe_kernels.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#include "core/common/narrow.h"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cu_inc/cub.cuh"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"
#include "core/providers/cuda/cu_inc/topk_warp_sort.cuh"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

int Compute1DGridSize(int num_elements, int block_size) {
  return (num_elements + block_size - 1) / block_size;
}

constexpr float kTopKNormalizeEpsilon = onnxruntime::cuda::topk::kTopKNormalizeEpsilon;

template <typename T>
__global__ void QMoEOffloadGatherKernel(
    const T* input, const int* route_ids, T* gathered, int hidden_size, int k) {
  const size_t source_row = static_cast<size_t>(route_ids[blockIdx.x] / k);
  const size_t target_row = blockIdx.x;
  for (size_t column = threadIdx.x; column < static_cast<size_t>(hidden_size); column += blockDim.x) {
    gathered[target_row * hidden_size + column] = input[source_row * hidden_size + column];
  }
}

template <typename T>
__global__ void QMoEOffloadScatterKernel(
    const T* wave_output, const int* route_ids, T* contributions,
    int hidden_size, int tile_rows, int k) {
  const int route_id = route_ids[blockIdx.x];
  const size_t target_row = static_cast<size_t>(route_id % k) * tile_rows + route_id / k;
  const size_t source_row = blockIdx.x;
  for (size_t column = threadIdx.x; column < static_cast<size_t>(hidden_size); column += blockDim.x) {
    contributions[target_row * hidden_size + column] = wave_output[source_row * hidden_size + column];
  }
}

__global__ void QMoEOffloadMetadataKernel(float* unit_scales, int* identity_permutation, int route_count) {
  const size_t route = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (route < static_cast<size_t>(route_count)) {
    unit_scales[route] = 1.0f;
    identity_permutation[route] = static_cast<int>(route);
  }
}

__global__ void QMoEOffloadSourceRowsKernel(int* source_rows, int route_count, int k) {
  const int route = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (route < route_count) {
    source_rows[route] = route / k;
  }
}

// `compact_experts` is device routing output, so it is bounded by `source_row_count`: a route whose expert is outside
// it (for example the -1 that SoftmaxTopK leaves for a row without a finite probability) receives a zero bias row
// instead of an out-of-bounds read. The host rejects the same expert before the result is consumed.
template <typename T>
__global__ void QMoEOffloadScatterBiasKernel(
    const T* wave_bias, const int* compact_experts, const int* route_ids, T* route_bias, int hidden_size,
    int source_row_count) {
  const int source = compact_experts[blockIdx.x];
  const bool in_range = static_cast<unsigned int>(source) < static_cast<unsigned int>(source_row_count);
  const size_t source_row = static_cast<size_t>(source);
  const size_t target_row = route_ids[blockIdx.x];
  for (size_t column = threadIdx.x; column < static_cast<size_t>(hidden_size); column += blockDim.x) {
    route_bias[target_row * hidden_size + column] =
        in_range ? wave_bias[source_row * hidden_size + column] : static_cast<T>(0.0f);
  }
}

cudaError_t LaunchQMoEOffloadScatterBias(
    const half* wave_bias, const int* compact_experts, const int* route_ids, half* route_bias,
    int route_count, int hidden_size, int source_row_count, cudaStream_t stream) {
  if (route_count <= 0) return cudaSuccess;
  QMoEOffloadScatterBiasKernel<<<route_count, 256, 0, stream>>>(
      wave_bias, compact_experts, route_ids, route_bias, hidden_size, source_row_count);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEOffloadScatterBias(
    const __nv_bfloat16* wave_bias, const int* compact_experts, const int* route_ids, __nv_bfloat16* route_bias,
    int route_count, int hidden_size, int source_row_count, cudaStream_t stream) {
  if (route_count <= 0) return cudaSuccess;
  QMoEOffloadScatterBiasKernel<<<route_count, 256, 0, stream>>>(
      wave_bias, compact_experts, route_ids, route_bias, hidden_size, source_row_count);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEOffloadGather(
    const half* input, const int* route_ids, half* gathered,
    int route_count, int hidden_size, int k, cudaStream_t stream) {
  if (route_count <= 0) return cudaSuccess;
  QMoEOffloadGatherKernel<<<route_count, 256, 0, stream>>>(input, route_ids, gathered, hidden_size, k);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEOffloadGather(
    const __nv_bfloat16* input, const int* route_ids, __nv_bfloat16* gathered,
    int route_count, int hidden_size, int k, cudaStream_t stream) {
  if (route_count <= 0) return cudaSuccess;
  QMoEOffloadGatherKernel<<<route_count, 256, 0, stream>>>(input, route_ids, gathered, hidden_size, k);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEOffloadScatter(
    const half* wave_output, const int* route_ids, half* contributions,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t stream) {
  if (route_count <= 0) return cudaSuccess;
  QMoEOffloadScatterKernel<<<route_count, 256, 0, stream>>>(
      wave_output, route_ids, contributions, hidden_size, tile_rows, k);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEOffloadScatter(
    const __nv_bfloat16* wave_output, const int* route_ids, __nv_bfloat16* contributions,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t stream) {
  if (route_count <= 0) return cudaSuccess;
  QMoEOffloadScatterKernel<<<route_count, 256, 0, stream>>>(
      wave_output, route_ids, contributions, hidden_size, tile_rows, k);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEOffloadMetadata(
    float* unit_scales, int* identity_permutation, int route_count, cudaStream_t stream) {
  if (route_count <= 0) return cudaSuccess;
  const int blocks = route_count / 256 + (route_count % 256 != 0);
  QMoEOffloadMetadataKernel<<<blocks, 256, 0, stream>>>(
      unit_scales, identity_permutation, route_count);
  return cudaGetLastError();
}

__global__ void QMoEOffloadRebaseIdsKernel(const int* ids, int* rebased, int count, int base) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) rebased[i] = ids[i] - base;
}

cudaError_t LaunchQMoEOffloadRebaseIds(
    const int* ids, int* rebased, int count, int base, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  QMoEOffloadRebaseIdsKernel<<<count / 256 + (count % 256 != 0), 256, 0, stream>>>(ids, rebased, count, base);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEOffloadSourceRows(
    int* source_rows, int route_count, int k, cudaStream_t stream) {
  if (route_count <= 0) return cudaSuccess;
  const int blocks = route_count / 256 + (route_count % 256 != 0);
  QMoEOffloadSourceRowsKernel<<<blocks, 256, 0, stream>>>(source_rows, route_count, k);
  return cudaGetLastError();
}

// `expert_slot` has `num_experts` entries. `topk_indices` is device routing output and can hold an index outside
// [0, num_experts) (SoftmaxTopK leaves -1 for a row without a finite probability, e.g. all-NaN router logits). Such a
// route is classified as a miss and its raw index is forwarded through `host_indices_out`, where the host rejects it
// and fails the invocation.
__global__ void QMoEOffloadClassifyKernel(
    int* topk_indices, const int* expert_slot, int num_experts, int route_count, int row_count,
    int* hit_ids, int* hit_compact, int* hit_flag, int dummy_slot,
    float* unit_scales, int* identity_permutation, int k_for_source_rows,
    int* host_indices_out, const uint4* input_dev, uint4* host_input_out, int input_vec4_count,
    uint64_t* doorbell_seq_dev, volatile uint64_t* doorbell_req_host,
    volatile int32_t* doorbell_tile_rows_host, int tile_rows,
    bool skip_zero_cold, volatile uint64_t* doorbell_done_host,
    QMoEOffloadTelemetry* telemetry,
    float* topk_scales_for_cold_prune, float min_cold_expert_weight,
    int top_k_for_cold_prune, const float* topk_scales_for_telemetry,
    const int* peer_expert_slot, volatile uint64_t* peer_doorbell_req_host,
    int num_peers, const int64_t* d_active_rows) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int eff_k = (top_k_for_cold_prune > 0) ? top_k_for_cold_prune
                                               : ((k_for_source_rows > 0) ? k_for_source_rows : 10);
  const int total_tile_rows = (tile_rows > 0) ? tile_rows : ((eff_k > 0) ? (route_count / eff_k) : 0);
  int eff_tile_rows = total_tile_rows;
  if (d_active_rows != nullptr && total_tile_rows > 0) {
    const int64_t raw_cap = *d_active_rows;
    if (raw_cap > 0 && raw_cap < total_tile_rows) {
      eff_tile_rows = static_cast<int>(raw_cap);
    }
  }
  const int active_route_count = (total_tile_rows > 0 && eff_tile_rows < total_tile_rows && eff_k > 0)
                                     ? min(route_count, eff_tile_rows * eff_k)
                                     : route_count;
  int exp = 0;
  int slot = -1;
  int peer_slot = -1;
  bool skipped_tail = false;
  if (row < row_count) {
    if (unit_scales != nullptr) unit_scales[row] = 1.0f;
    if (identity_permutation != nullptr) identity_permutation[row] = row;
    const int route = row < route_count ? row : 0;
    if (row < route_count && row >= active_route_count) {
      if (topk_scales_for_cold_prune != nullptr) {
        topk_scales_for_cold_prune[route] = 0.0f;
      }
      topk_indices[route] = -2;
      exp = -2;
      skipped_tail = true;
    } else {
      exp = topk_indices[route];
      skipped_tail = (exp == -2);
    }
    const bool valid_expert = !skipped_tail && static_cast<unsigned int>(exp) < static_cast<unsigned int>(num_experts);
    slot = (row < route_count && valid_expert) ? expert_slot[exp] : -1;
    peer_slot = (row < route_count && slot < 0 && peer_expert_slot != nullptr && valid_expert)
                    ? peer_expert_slot[exp]
                    : -1;
    const int rank_in_tok = (eff_k > 1) ? (route % eff_k) : 0;
    if (!skipped_tail && row < route_count && slot < 0 && peer_slot < 0 && min_cold_expert_weight > 0.0f &&
        topk_scales_for_cold_prune != nullptr && rank_in_tok > 0 &&
        topk_scales_for_cold_prune[route] < min_cold_expert_weight) {
      topk_scales_for_cold_prune[route] = 0.0f;
      topk_indices[route] = -2;
      exp = -2;
      skipped_tail = true;
    }
    hit_ids[row] = (k_for_source_rows > 0 && row < route_count) ? (route / k_for_source_rows) : route;
    hit_compact[row] = slot < 0 ? dummy_slot : slot;
    if (row < route_count) {
      hit_flag[row] = (slot >= 0) || skipped_tail;
      if (telemetry != nullptr && row < active_route_count && row < 256) {
        telemetry->last_indices[row] = exp;
        telemetry->last_weights[row] = (topk_scales_for_telemetry != nullptr) ? topk_scales_for_telemetry[row] : 0.0f;
      }
    }
  }
  const bool has_doorbell = (doorbell_seq_dev != nullptr && doorbell_req_host != nullptr && gridDim.x == 1);
  const int eff_peers = (peer_doorbell_req_host != nullptr) ? ((num_peers > 0) ? num_peers : 1) : 0;
  const bool has_peer = has_doorbell && (eff_peers > 0);
  const int is_peer = (row < route_count) ? (slot < 0 && peer_slot >= 0 && !skipped_tail) : 0;
  const int is_cold = (row < route_count) ? (slot < 0 && peer_slot < 0 && !skipped_tail) : 0;
  const int peer_count = has_peer ? __syncthreads_count(is_peer) : 0;
  const int cold_count = has_doorbell ? __syncthreads_count(is_cold) : 0;
  const bool zero_cold_bypass = has_doorbell && skip_zero_cold && cold_count == 0 && doorbell_done_host != nullptr;
  // Peers classify routes from `host_indices_out`, so refresh it whenever they are signaled, even on a zero-work step.
  if (!zero_cold_bypass || has_peer) {
    if (row < route_count && host_indices_out != nullptr) {
      host_indices_out[row] = exp;
    }
    if (input_dev != nullptr && host_input_out != nullptr && (!has_doorbell || cold_count > 0 || peer_count > 0)) {
      const int eff_input_vec4_count =
          (total_tile_rows > 0 && eff_tile_rows < total_tile_rows)
              ? ((input_vec4_count / total_tile_rows) * eff_tile_rows)
              : input_vec4_count;
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < eff_input_vec4_count; i += gridDim.x * blockDim.x) {
        host_input_out[i] = input_dev[i];
      }
    }
  }
  if (has_doorbell) {
    if (zero_cold_bypass) {
      if (has_peer) {
        __threadfence_system();
        __syncthreads();
      }
      if (threadIdx.x == 0) {
        const uint64_t next_seq = *doorbell_seq_dev + 1;
        *doorbell_seq_dev = next_seq;
        if (telemetry != nullptr) {
          ++telemetry->layer_calls;
          telemetry->last_route_count = active_route_count;
          telemetry->last_cold_count = 0;
          ++telemetry->zero_cold_short_circuits;
        }
        if (has_peer) {
          for (int p = 0; p < eff_peers; ++p) {
            peer_doorbell_req_host[p] = next_seq;
          }
        }
        *doorbell_done_host = next_seq;
        // Single system fence orders done before request with zero preceding 4 KB PCIe payload writes.
        __threadfence_system();
        *doorbell_req_host = next_seq;
      }
    } else {
      __threadfence_system();
      __syncthreads();
      if (threadIdx.x == 0) {
        if (doorbell_tile_rows_host != nullptr) {
          *doorbell_tile_rows_host = tile_rows;
        }
        __threadfence_system();
        const uint64_t next_seq = *doorbell_seq_dev + 1;
        *doorbell_seq_dev = next_seq;
        if (telemetry != nullptr) {
          ++telemetry->layer_calls;
          telemetry->cold_routes += cold_count;
          telemetry->last_route_count = active_route_count;
          telemetry->last_cold_count = cold_count;
        }
        if (has_peer) {
          for (int p = 0; p < eff_peers; ++p) {
            peer_doorbell_req_host[p] = next_seq;
          }
        }
        *doorbell_req_host = next_seq;
        __threadfence_system();
      }
    }
  }
}

template <typename T>
__global__ void QMoEOffloadMergeKernel(
    const T* wave_output, const T* cpu_rows, const int* hit_flag, T* contributions,
    int hidden_size, int tile_rows, int k,
    const uint64_t* doorbell_seq_dev, const volatile uint64_t* doorbell_done_host,
    const volatile uint64_t* peer_doorbell_done_host, int num_peers) {
  const int route = blockIdx.x;
  const int eff_peers = (peer_doorbell_done_host != nullptr) ? ((num_peers > 0) ? num_peers : 1) : 0;
  const size_t target_row = static_cast<size_t>(route % k) * tile_rows + route / k;
  const int is_hit = hit_flag[route];
  T* dst = contributions + target_row * hidden_size;
  if (is_hit) {
    const T* source = wave_output + static_cast<size_t>(route) * hidden_size;
    if ((hidden_size & 7) == 0) {
      const uint4* src4 = reinterpret_cast<const uint4*>(source);
      uint4* dst4 = reinterpret_cast<uint4*>(dst);
      const size_t vec_count = static_cast<size_t>(hidden_size) >> 3;
      for (size_t i = threadIdx.x; i < vec_count; i += blockDim.x) {
        dst4[i] = src4[i];
      }
    } else {
      for (size_t column = threadIdx.x; column < static_cast<size_t>(hidden_size); column += blockDim.x) {
        dst[column] = source[column];
      }
    }
    if (route == 0 && doorbell_seq_dev != nullptr && threadIdx.x == 0) {
      const uint64_t expected = *doorbell_seq_dev;
      if (doorbell_done_host != nullptr) {
        while (*doorbell_done_host < expected) {
#if __CUDA_ARCH__ >= 700
          __nanosleep(100);
#endif
        }
      }
      for (int p = 0; p < eff_peers; ++p) {
        while (peer_doorbell_done_host[p] < expected) {
#if __CUDA_ARCH__ >= 700
          __nanosleep(100);
#endif
        }
      }
      __threadfence_system();
    }
  } else {
    if (doorbell_seq_dev != nullptr) {
      if (threadIdx.x == 0) {
        const uint64_t expected = *doorbell_seq_dev;
        if (doorbell_done_host != nullptr) {
          while (*doorbell_done_host < expected) {
#if __CUDA_ARCH__ >= 700
            __nanosleep(100);
#endif
          }
        }
        for (int p = 0; p < eff_peers; ++p) {
          while (peer_doorbell_done_host[p] < expected) {
#if __CUDA_ARCH__ >= 700
            __nanosleep(100);
#endif
          }
        }
        __threadfence_system();
      }
      __syncthreads();
    }
    const T* source = cpu_rows + target_row * hidden_size;
    if ((hidden_size & 7) == 0) {
      const uint4* src4 = reinterpret_cast<const uint4*>(source);
      uint4* dst4 = reinterpret_cast<uint4*>(dst);
      const size_t vec_count = static_cast<size_t>(hidden_size) >> 3;
      for (size_t i = threadIdx.x; i < vec_count; i += blockDim.x) {
        dst4[i] = src4[i];
      }
    } else {
      for (size_t column = threadIdx.x; column < static_cast<size_t>(hidden_size); column += blockDim.x) {
        dst[column] = source[column];
      }
    }
  }
}

cudaError_t LaunchQMoEOffloadClassify(
    int* topk_indices, const int* expert_slot, int num_experts, int route_count, int row_count,
    int* hit_ids, int* hit_compact, int* hit_flag, cudaStream_t stream, int dummy_slot,
    float* unit_scales, int* identity_permutation, int k_for_source_rows,
    int* host_indices_out, const void* input_dev, void* host_input_out, int input_vec4_count,
    uint64_t* doorbell_seq_dev, volatile uint64_t* doorbell_req_host,
    volatile int32_t* doorbell_tile_rows_host, int tile_rows,
    bool skip_zero_cold, volatile uint64_t* doorbell_done_host,
    QMoEOffloadTelemetry* telemetry,
    float* topk_scales_for_cold_prune, float min_cold_expert_weight,
    int top_k_for_cold_prune, const float* topk_scales_for_telemetry,
    const int* peer_expert_slot, volatile uint64_t* peer_doorbell_req_host,
    int num_peers, const int64_t* d_active_rows) {
  if (row_count <= 0) return cudaSuccess;
  if (doorbell_seq_dev != nullptr && doorbell_req_host != nullptr && row_count <= 256) {
    QMoEOffloadClassifyKernel<<<1, 256, 0, stream>>>(
        topk_indices, expert_slot, num_experts, route_count, row_count, hit_ids, hit_compact, hit_flag, dummy_slot,
        unit_scales, identity_permutation, k_for_source_rows,
        host_indices_out, reinterpret_cast<const uint4*>(input_dev),
        reinterpret_cast<uint4*>(host_input_out), input_vec4_count,
        doorbell_seq_dev, doorbell_req_host, doorbell_tile_rows_host, tile_rows,
        skip_zero_cold, doorbell_done_host, telemetry,
        topk_scales_for_cold_prune, min_cold_expert_weight, top_k_for_cold_prune, topk_scales_for_telemetry,
        peer_expert_slot, peer_doorbell_req_host, num_peers, d_active_rows);
    return cudaGetLastError();
  }
  const int blocks = row_count / 128 + (row_count % 128 != 0);
  QMoEOffloadClassifyKernel<<<blocks, 128, 0, stream>>>(
      topk_indices, expert_slot, num_experts, route_count, row_count, hit_ids, hit_compact, hit_flag, dummy_slot,
      unit_scales, identity_permutation, k_for_source_rows,
      host_indices_out, reinterpret_cast<const uint4*>(input_dev),
      reinterpret_cast<uint4*>(host_input_out), input_vec4_count,
      nullptr, nullptr, nullptr, tile_rows, false, nullptr, telemetry,
      topk_scales_for_cold_prune, min_cold_expert_weight, top_k_for_cold_prune, topk_scales_for_telemetry,
      nullptr, nullptr, 0, d_active_rows);
  return cudaGetLastError();
}

template <typename T>
__global__ void QMoETailSubstitutionKernel(
    const T* logits, float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_experts, int k, int min_rank, float threshold, bool normalize_scales,
    QMoEOffloadTelemetry* telemetry, const int64_t* d_active_rows) {
  const int row = blockIdx.x;
  if (d_active_rows != nullptr) {
    const int64_t cap = *d_active_rows;
    if (cap > 0 && cap < static_cast<int64_t>(gridDim.x) && row >= static_cast<int>(cap)) return;
  }
  const int lane = threadIdx.x;
  const T* row_logits = logits + static_cast<size_t>(row) * num_experts;
  int* row_indices = topk_indices + row * k;
  float* row_scales = topk_scales + row * k;
  float row_max = -FLT_MAX;
  for (int expert = lane; expert < num_experts; expert += 32) {
    row_max = fmaxf(row_max, static_cast<float>(row_logits[expert]));
  }
  for (int offset = 16; offset > 0; offset /= 2) {
    row_max = fmaxf(row_max, __shfl_down_sync(0xffffffffu, row_max, offset));
  }
  row_max = __shfl_sync(0xffffffffu, row_max, 0);
  float row_sum = 0.0f;
  for (int expert = lane; expert < num_experts; expert += 32) {
    row_sum += expf(static_cast<float>(row_logits[expert]) - row_max);
  }
  for (int offset = 16; offset > 0; offset /= 2) {
    row_sum += __shfl_down_sync(0xffffffffu, row_sum, offset);
  }
  row_sum = __shfl_sync(0xffffffffu, row_sum, 0);
  if (!isfinite(row_max) || !isfinite(row_sum) || row_sum <= 0.0f) return;

  extern __shared__ uint32_t selected[];
  const int mask_words = num_experts / 32 + (num_experts % 32 != 0);
  for (int word = lane; word < mask_words; word += 32) selected[word] = 0;
  __syncwarp();
  int cold_before = 0;
  for (int rank = lane; rank < k; rank += 32) {
    const int expert = row_indices[rank];
    if (expert < 0) continue;  // Pruned by SoftmaxTopK.
    atomicOr(selected + expert / 32, uint32_t{1} << (expert % 32));
    cold_before += expert_slot[expert] < 0;
  }
  __syncwarp();
  for (int offset = 16; offset > 0; offset /= 2) {
    cold_before += __shfl_down_sync(0xffffffffu, cold_before, offset);
  }
  cold_before = __shfl_sync(0xffffffffu, cold_before, 0);

  int substitutions = 0;
  uint32_t sub_rank_mask = 0u;
  float sub_orig_scale_mass = 0.0f;
  for (int rank = min_rank; rank < k; ++rank) {
    const int expert = row_indices[rank];
    if (expert < 0 || expert_slot[expert] >= 0) continue;
    float best_logit = -FLT_MAX;
    int best_expert = num_experts;
    for (int candidate = lane; candidate < num_experts; candidate += 32) {
      if (expert_slot[candidate] < 0 ||
          (selected[candidate / 32] & (uint32_t{1} << (candidate % 32))) != 0) continue;
      const float value = static_cast<float>(row_logits[candidate]);
      if (value > best_logit || (value == best_logit && candidate < best_expert)) {
        best_logit = value;
        best_expert = candidate;
      }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      const float other_logit = __shfl_down_sync(0xffffffffu, best_logit, offset);
      const int other_expert = __shfl_down_sync(0xffffffffu, best_expert, offset);
      if (lane + offset < 32 &&
          (other_logit > best_logit || (other_logit == best_logit && other_expert < best_expert))) {
        best_logit = other_logit;
        best_expert = other_expert;
      }
    }
    best_logit = __shfl_sync(0xffffffffu, best_logit, 0);
    best_expert = __shfl_sync(0xffffffffu, best_expert, 0);
    const float expert_logit = static_cast<float>(row_logits[expert]);
    const float original_probability = expf(expert_logit - row_max) / row_sum;
    const float replacement_probability = expf(best_logit - row_max) / row_sum;
    // The retained scale already reflects SoftmaxTopK's pruning and normalization mode, so compare against it rather
    // than renormalizing over the experts that happen to survive.
    const float orig_scale = row_scales[rank];
    const float repl_scale = orig_scale * expf(best_logit - expert_logit);
    const float prob_gap = original_probability - replacement_probability;
    const float scale_gap = orig_scale - repl_scale;
    const float effective_gap =
        (normalize_scales && min_rank > 0 && prob_gap > 0.0f)
            ? sqrtf(prob_gap * fmaxf(0.0f, scale_gap))
            : prob_gap;
    const bool scale_within_bound =
        !normalize_scales || min_rank == 0 || orig_scale <= fmaxf(threshold * 25.0f, 0.050f);
    if (best_expert < num_experts && effective_gap <= threshold && scale_within_bound) {
      if (lane == 0) {
        row_indices[rank] = best_expert;
        if (!normalize_scales) {
          row_scales[rank] = repl_scale;
        }
        selected[expert / 32] &= ~(uint32_t{1} << (expert % 32));
        selected[best_expert / 32] |= uint32_t{1} << (best_expert % 32);
      }
      sub_rank_mask |= (uint32_t{1} << rank);
      sub_orig_scale_mass += orig_scale;
      ++substitutions;
      __syncwarp();
    }
  }
  if (substitutions == 0) return;

  if (normalize_scales) {
    float sub_max = -FLT_MAX;
    for (int rank = lane; rank < k; rank += 32) {
      if ((sub_rank_mask & (uint32_t{1} << rank)) != 0u) {
        sub_max = fmaxf(sub_max, static_cast<float>(row_logits[row_indices[rank]]));
      }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      sub_max = fmaxf(sub_max, __shfl_down_sync(0xffffffffu, sub_max, offset));
    }
    sub_max = __shfl_sync(0xffffffffu, sub_max, 0);
    float sub_sum = 0.0f;
    for (int rank = lane; rank < k; rank += 32) {
      if ((sub_rank_mask & (uint32_t{1} << rank)) != 0u) {
        sub_sum += expf(static_cast<float>(row_logits[row_indices[rank]]) - sub_max);
      }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      sub_sum += __shfl_down_sync(0xffffffffu, sub_sum, offset);
    }
    sub_sum = __shfl_sync(0xffffffffu, sub_sum, 0);
    const float mass = (substitutions == k) ? 1.0f : sub_orig_scale_mass;
    const float sub_denom = fmaxf(sub_sum, kTopKNormalizeEpsilon);
    for (int rank = lane; rank < k; rank += 32) {
      if ((sub_rank_mask & (uint32_t{1} << rank)) != 0u) {
        row_scales[rank] = mass * expf(static_cast<float>(row_logits[row_indices[rank]]) - sub_max) / sub_denom;
      }
    }
  }
  if (lane == 0 && telemetry != nullptr) {
    telemetry->substituted_routes_count[row] += substitutions;
    telemetry->zero_cold_conversions_count[row] += cold_before == substitutions;
  }
}

template <typename T>
cudaError_t LaunchQMoETailSubstitutionImpl(
    const T* logits, float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_rows, int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, cudaStream_t stream, QMoEOffloadTelemetry* telemetry,
    const int64_t* d_active_rows) {
  if (num_rows <= 0 || num_rows > kQMoETailSubstitutionMaxRows || k <= 0 || k > 32 || k > num_experts || min_rank < 0 || min_rank >= k ||
      threshold <= 0.0f || logits == nullptr || topk_scales == nullptr ||
      topk_indices == nullptr || expert_slot == nullptr) return cudaErrorInvalidValue;
  const size_t mask_bytes = static_cast<size_t>(num_experts / 32 + (num_experts % 32 != 0)) * sizeof(uint32_t);
  QMoETailSubstitutionKernel<<<num_rows, 32, mask_bytes, stream>>>(
      logits, topk_scales, topk_indices, expert_slot, num_experts, k, min_rank, threshold,
      normalize_scales, telemetry, d_active_rows);
  return cudaGetLastError();
}

cudaError_t LaunchQMoETailSubstitution(
    const float* logits, float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_rows, int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, cudaStream_t stream, QMoEOffloadTelemetry* telemetry,
    const int64_t* d_active_rows) {
  return LaunchQMoETailSubstitutionImpl(logits, topk_scales, topk_indices, expert_slot, num_rows,
                                        num_experts, k, min_rank, threshold, normalize_scales, stream, telemetry,
                                        d_active_rows);
}

cudaError_t LaunchQMoETailSubstitution(
    const half* logits, float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_rows, int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, cudaStream_t stream, QMoEOffloadTelemetry* telemetry,
    const int64_t* d_active_rows) {
  return LaunchQMoETailSubstitutionImpl(logits, topk_scales, topk_indices, expert_slot, num_rows,
                                        num_experts, k, min_rank, threshold, normalize_scales, stream, telemetry,
                                        d_active_rows);
}

cudaError_t LaunchQMoETailSubstitution(
    const __nv_bfloat16* logits, float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_rows, int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, cudaStream_t stream, QMoEOffloadTelemetry* telemetry,
    const int64_t* d_active_rows) {
  return LaunchQMoETailSubstitutionImpl(logits, topk_scales, topk_indices, expert_slot, num_rows,
                                        num_experts, k, min_rank, threshold, normalize_scales, stream, telemetry,
                                        d_active_rows);
}

cudaError_t LaunchQMoEOffloadMerge(
    const half* wave_output, const half* cpu_rows, const int* hit_flag, half* contributions,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t stream,
    const uint64_t* doorbell_seq_dev, const volatile uint64_t* doorbell_done_host,
    const volatile uint64_t* peer_doorbell_done_host, int num_peers) {
  if (route_count <= 0) return cudaSuccess;
  QMoEOffloadMergeKernel<<<route_count, 256, 0, stream>>>(
      wave_output, cpu_rows, hit_flag, contributions, hidden_size, tile_rows, k,
      doorbell_seq_dev, doorbell_done_host, peer_doorbell_done_host, num_peers);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEOffloadMerge(
    const __nv_bfloat16* wave_output, const __nv_bfloat16* cpu_rows, const int* hit_flag, __nv_bfloat16* contributions,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t stream,
    const uint64_t* doorbell_seq_dev, const volatile uint64_t* doorbell_done_host,
    const volatile uint64_t* peer_doorbell_done_host, int num_peers) {
  if (route_count <= 0) return cudaSuccess;
  QMoEOffloadMergeKernel<<<route_count, 256, 0, stream>>>(
      wave_output, cpu_rows, hit_flag, contributions, hidden_size, tile_rows, k,
      doorbell_seq_dev, doorbell_done_host, peer_doorbell_done_host, num_peers);
  return cudaGetLastError();
}

__global__ void QMoEOffloadMergeFinalizeCombineKernel(
    const __nv_bfloat16* wave_output, const __nv_bfloat16* cpu_rows, const int* hit_flag,
    const float* scales, __nv_bfloat16* routed_out, __nv_bfloat16* shared_out,
    int hidden_size, int tile_rows, int k,
    const uint64_t* doorbell_seq_dev, const volatile uint64_t* doorbell_done_host, int trigger,
    const volatile uint64_t* peer_doorbell_done_host, int num_peers) {
  const int original_row = blockIdx.x;
  if (original_row >= tile_rows) return;
  __shared__ int s_hit[16];
  __shared__ float s_scale[16];
  if (threadIdx.x < k && threadIdx.x < 16) {
    const int route = original_row * k + threadIdx.x;
    s_hit[threadIdx.x] = hit_flag[route];
    s_scale[threadIdx.x] = scales[route];
  }
  __syncthreads();
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if (trigger == 1) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif
  const int num_vec4 = hidden_size >> 3;
  const uint4* wave_v = reinterpret_cast<const uint4*>(wave_output);
  const uint4* cpu_v = reinterpret_cast<const uint4*>(cpu_rows);
  uint4* routed_v = reinterpret_cast<uint4*>(routed_out);
  uint4* shared_v = reinterpret_cast<uint4*>(shared_out);

  uint4 preloaded_wave[16];
  uint4 preloaded_shared = make_uint4(0, 0, 0, 0);
  const bool single_pass = (num_vec4 <= static_cast<int>(blockDim.x));
  if (single_pass && static_cast<int>(threadIdx.x) < num_vec4) {
    if (shared_v != nullptr) {
      preloaded_shared = shared_v[static_cast<size_t>(original_row) * num_vec4 + threadIdx.x];
    }
    for (int k_idx = 0; k_idx < k && k_idx < 16; ++k_idx) {
      if (s_hit[k_idx] && s_scale[k_idx] != 0.0f) {
        const int route = original_row * k + k_idx;
        preloaded_wave[k_idx] = wave_v[static_cast<size_t>(route) * num_vec4 + threadIdx.x];
      }
    }
  }
  if (threadIdx.x == 0 && doorbell_seq_dev != nullptr) {
    const uint64_t expected = *doorbell_seq_dev;
    if (doorbell_done_host != nullptr) {
      while (*doorbell_done_host < expected) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(100);
#endif
      }
    }
    if (peer_doorbell_done_host != nullptr) {
      const int eff_peers = (num_peers > 0) ? num_peers : 1;
      for (int p = 0; p < eff_peers; ++p) {
        while (peer_doorbell_done_host[p] < expected) {
#if __CUDA_ARCH__ >= 700
          __nanosleep(100);
#endif
        }
      }
    }
    __threadfence_system();
  }
  __syncthreads();

  for (int elem_idx = threadIdx.x; elem_idx < num_vec4; elem_idx += blockDim.x) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k_idx = 0; k_idx < k; ++k_idx) {
      const float scale = s_scale[k_idx];
      if (scale == 0.0f) continue;
      const int route = original_row * k + k_idx;
      const size_t target_row = static_cast<size_t>(k_idx) * tile_rows + original_row;
      const uint4 raw = s_hit[k_idx]
                            ? (single_pass ? preloaded_wave[k_idx] : wave_v[static_cast<size_t>(route) * num_vec4 + elem_idx])
                            : cpu_v[target_row * num_vec4 + elem_idx];
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f2 = __bfloat1622float2(b2[i]);
        acc[2 * i + 0] = acc[2 * i + 0] + scale * f2.x;
        acc[2 * i + 1] = acc[2 * i + 1] + scale * f2.y;
      }
    }
    uint4 routed_u4;
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&routed_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r2[i] = __floats2bfloat162_rn(acc[2 * i + 0], acc[2 * i + 1]);
    }
    if (shared_v != nullptr) {
      const uint4 shared_u4 = single_pass
                                  ? preloaded_shared
                                  : shared_v[static_cast<size_t>(original_row) * num_vec4 + elem_idx];
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&shared_u4);
      uint4 comb_u4;
      __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(&comb_u4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 rf = __bfloat1622float2(r2[i]);
        const float2 sf = __bfloat1622float2(s2[i]);
        c2[i] = __floats2bfloat162_rn(rf.x + sf.x, rf.y + sf.y);
      }
      shared_v[static_cast<size_t>(original_row) * num_vec4 + elem_idx] = comb_u4;
    } else if (routed_v != nullptr) {
      routed_v[static_cast<size_t>(original_row) * num_vec4 + elem_idx] = routed_u4;
    }
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if (trigger == 2 || trigger == 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif
}

__global__ void QMoESharedExpertCombineKernel(
    __nv_bfloat16* shared_out, const __nv_bfloat16* routed_out, int vec4_count, int trigger) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if (trigger == 1) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif
  uint4* shared_v = reinterpret_cast<uint4*>(shared_out);
  const uint4* routed_v = reinterpret_cast<const uint4*>(routed_out);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < vec4_count; idx += gridDim.x * blockDim.x) {
    const uint4 r4 = routed_v[idx];
    const uint4 s4 = shared_v[idx];
    uint4 d4;
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r4);
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&s4);
    __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&d4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 rf = __bfloat1622float2(r2[i]);
      const float2 sf = __bfloat1622float2(s2[i]);
      d2[i] = __floats2bfloat162_rn(rf.x + sf.x, rf.y + sf.y);
    }
    shared_v[idx] = d4;
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if (trigger == 2) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif
}

cudaError_t LaunchQMoEOffloadMergeFinalizeCombine(
    const __nv_bfloat16* wave_output, const __nv_bfloat16* cpu_rows, const int* hit_flag,
    const float* scales, __nv_bfloat16* routed_out, __nv_bfloat16* shared_out,
    int hidden_size, int tile_rows, int k, cudaStream_t stream,
    const uint64_t* doorbell_seq_dev, const volatile uint64_t* doorbell_done_host,
    int trigger, const volatile uint64_t* peer_doorbell_done_host, int num_peers) {
  if (tile_rows <= 0 || hidden_size <= 0) return cudaSuccess;
  const int num_vec4 = hidden_size >> 3;
  const int threads = (num_vec4 == 320) ? 320 : 256;
  QMoEOffloadMergeFinalizeCombineKernel<<<tile_rows, threads, 0, stream>>>(
      wave_output, cpu_rows, hit_flag, scales, routed_out, shared_out,
      hidden_size, tile_rows, k, doorbell_seq_dev, doorbell_done_host, trigger, peer_doorbell_done_host, num_peers);
  return cudaGetLastError();
}

__global__ void QMoEPeerWaitAndClassifyKernel(
    const int* __restrict__ host_indices_mapped,
    const uint4* __restrict__ host_input_mapped,
    int input_vec4_count,
    const volatile uint64_t* __restrict__ peer_req_mapped,
    uint64_t* __restrict__ d_peer_last_seq,
    const int* __restrict__ d_peer_expert_slot,
    int num_experts,
    int route_count,
    int k,
    int* __restrict__ d_peer_orig_indices,
    int* __restrict__ d_peer_hit_ids,
    int* __restrict__ d_peer_hit_compact,
    int* __restrict__ d_peer_is_hit,
    uint4* __restrict__ d_peer_input,
    const volatile int32_t* __restrict__ cancel_flag) {
  __shared__ int s_cancelled;
  __shared__ int s_max_hit_tok;
  if (threadIdx.x == 0) {
    const uint64_t last_seq = *d_peer_last_seq;
    uint64_t cur_req = last_seq;
    int cancelled = 0;
    while (static_cast<int64_t>((cur_req = *peer_req_mapped) - last_seq) <= 0) {
      // The primary failed before posting this step: classify no routes and keep the sequence in step.
      if (cancel_flag != nullptr && *cancel_flag != 0) {
        cancelled = 1;
        break;
      }
#if __CUDA_ARCH__ >= 700
      __nanosleep(64);
#endif
    }
    __threadfence_system();
    if (!cancelled) *d_peer_last_seq = cur_req;
    s_cancelled = cancelled;
    s_max_hit_tok = 0;
  }
  __syncthreads();

  const int row = static_cast<int>(threadIdx.x);
  int is_hit = 0;
  for (int r = row; r < route_count; r += static_cast<int>(blockDim.x)) {
    const int exp = s_cancelled ? -1 : host_indices_mapped[r];
    const bool valid = static_cast<unsigned int>(exp) < static_cast<unsigned int>(num_experts);
    const int pslot = valid ? d_peer_expert_slot[exp] : -1;
    d_peer_orig_indices[r] = exp;
    d_peer_hit_ids[r] = (k > 0) ? (r / k) : r;
    d_peer_hit_compact[r] = pslot;
    d_peer_is_hit[r] = (pslot >= 0) ? 1 : 0;
    if (pslot >= 0) {
      is_hit = 1;
      if (k > 0) atomicMax(&s_max_hit_tok, (r / k) + 1);
    }
  }
  const int any_hit = __syncthreads_count(is_hit);
  if (any_hit > 0 && host_input_mapped != nullptr && d_peer_input != nullptr) {
    const int total_tok = (k > 0) ? (route_count / k) : 0;
    const int vec4_per_tok = (total_tok > 0) ? (input_vec4_count / total_tok) : 0;
    const int eff_peer_vec4 = (k > 0 && s_max_hit_tok > 0 && vec4_per_tok > 0)
                                  ? min(input_vec4_count, s_max_hit_tok * vec4_per_tok)
                                  : input_vec4_count;
    for (int i = row; i < eff_peer_vec4; i += static_cast<int>(blockDim.x)) {
      d_peer_input[i] = host_input_mapped[i];
    }
  }
}

template <typename T>
__global__ void QMoEPeerScatterAndDoneKernel(
    const T* __restrict__ d_peer_wave_output,
    T* __restrict__ host_result_mapped,
    const int* __restrict__ d_peer_is_hit,
    const uint64_t* __restrict__ d_peer_last_seq,
    unsigned int* __restrict__ d_peer_arrive,
    volatile uint64_t* __restrict__ peer_done_mapped,
    int route_count,
    int hidden_size,
    int tile_rows,
    int k) {
  const int route = static_cast<int>(blockIdx.x);
  if (route < route_count && d_peer_is_hit[route] != 0) {
    const size_t target_row = static_cast<size_t>(route % k) * tile_rows + static_cast<size_t>(route / k);
    const T* src = d_peer_wave_output + static_cast<size_t>(route) * hidden_size;
    T* dst = host_result_mapped + target_row * hidden_size;
    if ((hidden_size & 7) == 0) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src);
      uint4* d4 = reinterpret_cast<uint4*>(dst);
      const size_t vec_cnt = static_cast<size_t>(hidden_size) >> 3;
      for (size_t i = threadIdx.x; i < vec_cnt; i += blockDim.x) {
        d4[i] = s4[i];
      }
    } else {
      for (int c = static_cast<int>(threadIdx.x); c < hidden_size; c += static_cast<int>(blockDim.x)) {
        dst[c] = src[c];
      }
    }
  }
  // A system fence orders only the calling thread's stores, so every writer fences before the block barrier.
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const unsigned int prev = atomicAdd(d_peer_arrive, 1u);
    if (prev + 1u == gridDim.x) {
      *d_peer_arrive = 0u;
      __threadfence_system();
      *peer_done_mapped = *d_peer_last_seq;
      __threadfence_system();
    }
  }
}

__device__ __forceinline__ float QMoEToFloat(half v) { return __half2float(v); }
__device__ __forceinline__ float QMoEToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ half QMoEFromFloat(float v, half*) { return __float2half_rn(v); }
__device__ __forceinline__ __nv_bfloat16 QMoEFromFloat(float v, __nv_bfloat16*) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float QMoEFromFloat(float v, float*) { return v; }

// Weighted sum over the k routes of each row, accumulated in FP32. `peer_partials` are FP32 partial sums from peer GPUs
// that are added before the single cast to OutT, so splitting routes across devices does not add rounding steps.
template <typename T, typename OutT>
__global__ void QMoEPrefillFinalizeSparseRoutesKernel(
    const T* __restrict__ contributions,
    const T* __restrict__ route_bias,
    const float* __restrict__ scales,
    OutT* __restrict__ output,
    int tile_rows,
    int hidden_size,
    int k,
    QMoEPeerPartials peer_partials) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= tile_rows) return;
  __shared__ float s_scales[32];
  if (static_cast<int>(threadIdx.x) < k && threadIdx.x < 32) {
    s_scales[threadIdx.x] = scales[static_cast<size_t>(row) * k + threadIdx.x];
  }
  __syncthreads();

  bool peers_aligned = true;
  for (int p = 0; p < peer_partials.count; ++p) {
    peers_aligned = peers_aligned && (reinterpret_cast<uintptr_t>(peer_partials.ptr[p]) & 15u) == 0;
  }
  if ((hidden_size & 7) == 0 && (reinterpret_cast<uintptr_t>(output) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(contributions) & 15u) == 0 && peers_aligned &&
      (route_bias == nullptr || (reinterpret_cast<uintptr_t>(route_bias) & 15u) == 0)) {
    const int num_vec4 = hidden_size >> 3;
    const uint4* c_v = reinterpret_cast<const uint4*>(contributions);
    const uint4* b_v = reinterpret_cast<const uint4*>(route_bias);
    for (int v_idx = static_cast<int>(threadIdx.x); v_idx < num_vec4; v_idx += static_cast<int>(blockDim.x)) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int ki = 0; ki < k; ++ki) {
        const float sc = (ki < 32) ? s_scales[ki] : scales[static_cast<size_t>(row) * k + ki];
        if (sc == 0.0f) continue;
        const size_t t_row = static_cast<size_t>(ki) * tile_rows + row;
        const uint4 raw = c_v[t_row * num_vec4 + v_idx];
        const T* vals = reinterpret_cast<const T*>(&raw);
        if (b_v != nullptr) {
          const uint4 braw = b_v[t_row * num_vec4 + v_idx];
          const T* bvals = reinterpret_cast<const T*>(&braw);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[j] += sc * (QMoEToFloat(vals[j]) + QMoEToFloat(bvals[j]));
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[j] += sc * QMoEToFloat(vals[j]);
          }
        }
      }
      const size_t elem = static_cast<size_t>(row) * hidden_size + static_cast<size_t>(v_idx) * 8;
      for (int p = 0; p < peer_partials.count; ++p) {
        const float4* pv = reinterpret_cast<const float4*>(peer_partials.ptr[p] + elem);
        const float4 lo = pv[0];
        const float4 hi = pv[1];
        acc[0] += lo.x;
        acc[1] += lo.y;
        acc[2] += lo.z;
        acc[3] += lo.w;
        acc[4] += hi.x;
        acc[5] += hi.y;
        acc[6] += hi.z;
        acc[7] += hi.w;
      }
      OutT* dst = output + elem;
      if constexpr (std::is_same_v<OutT, float>) {
        reinterpret_cast<float4*>(dst)[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        reinterpret_cast<float4*>(dst)[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
      } else {
        uint4 out_u4;
        OutT* ovals = reinterpret_cast<OutT*>(&out_u4);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          ovals[j] = QMoEFromFloat(acc[j], static_cast<OutT*>(nullptr));
        }
        *reinterpret_cast<uint4*>(dst) = out_u4;
      }
    }
  } else {
    for (int col = static_cast<int>(threadIdx.x); col < hidden_size; col += static_cast<int>(blockDim.x)) {
      float acc = 0.0f;
      for (int ki = 0; ki < k; ++ki) {
        const float sc = (ki < 32) ? s_scales[ki] : scales[static_cast<size_t>(row) * k + ki];
        if (sc == 0.0f) continue;
        const size_t t_row = static_cast<size_t>(ki) * tile_rows + row;
        float v = QMoEToFloat(contributions[t_row * hidden_size + col]);
        if (route_bias != nullptr) v += QMoEToFloat(route_bias[t_row * hidden_size + col]);
        acc += sc * v;
      }
      const size_t elem = static_cast<size_t>(row) * hidden_size + col;
      for (int p = 0; p < peer_partials.count; ++p) {
        acc += peer_partials.ptr[p][elem];
      }
      output[elem] = QMoEFromFloat(acc, static_cast<OutT*>(nullptr));
    }
  }
}

cudaError_t LaunchQMoEPeerWaitAndClassify(
    const int* host_indices_mapped, const void* host_input_mapped, int input_vec4_count,
    const volatile uint64_t* peer_req_mapped, uint64_t* d_peer_last_seq,
    const int* d_peer_expert_slot, int num_experts, int route_count, int k,
    int* d_peer_orig_indices, int* d_peer_hit_ids, int* d_peer_hit_compact, int* d_peer_is_hit,
    void* d_peer_input, cudaStream_t peer_stream, const volatile int32_t* cancel_flag) {
  QMoEPeerWaitAndClassifyKernel<<<1, 256, 0, peer_stream>>>(
      host_indices_mapped, reinterpret_cast<const uint4*>(host_input_mapped), input_vec4_count,
      peer_req_mapped, d_peer_last_seq, d_peer_expert_slot, num_experts, route_count, k,
      d_peer_orig_indices, d_peer_hit_ids, d_peer_hit_compact, d_peer_is_hit,
      reinterpret_cast<uint4*>(d_peer_input), cancel_flag);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEPeerScatterAndDone(
    const half* d_peer_wave_output, half* host_result_mapped,
    const int* d_peer_is_hit, const uint64_t* d_peer_last_seq,
    unsigned int* d_peer_arrive, volatile uint64_t* peer_done_mapped,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t peer_stream) {
  const unsigned int blocks = static_cast<unsigned int>(route_count > 0 ? route_count : 1);
  QMoEPeerScatterAndDoneKernel<half><<<blocks, 256, 0, peer_stream>>>(
      d_peer_wave_output, host_result_mapped, d_peer_is_hit, d_peer_last_seq,
      d_peer_arrive, peer_done_mapped, route_count, hidden_size, tile_rows, k);
  return cudaGetLastError();
}

cudaError_t LaunchQMoEPeerScatterAndDone(
    const __nv_bfloat16* d_peer_wave_output, __nv_bfloat16* host_result_mapped,
    const int* d_peer_is_hit, const uint64_t* d_peer_last_seq,
    unsigned int* d_peer_arrive, volatile uint64_t* peer_done_mapped,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t peer_stream) {
  const unsigned int blocks = static_cast<unsigned int>(route_count > 0 ? route_count : 1);
  QMoEPeerScatterAndDoneKernel<__nv_bfloat16><<<blocks, 256, 0, peer_stream>>>(
      d_peer_wave_output, host_result_mapped, d_peer_is_hit, d_peer_last_seq,
      d_peer_arrive, peer_done_mapped, route_count, hidden_size, tile_rows, k);
  return cudaGetLastError();
}

namespace {
template <typename T, typename OutT>
cudaError_t LaunchQMoEPrefillFinalizeSparseRoutesImpl(
    const T* contributions, const T* route_bias, const float* scales, OutT* output, int tile_rows, int hidden_size,
    int k, cudaStream_t stream, const QMoEPeerPartials* peer_partials) {
  if (tile_rows <= 0 || hidden_size <= 0) return cudaSuccess;
  QMoEPeerPartials partials{};
  if (peer_partials != nullptr) {
    if (peer_partials->count < 0 || peer_partials->count > kQMoEMaxPeerPartials) return cudaErrorInvalidValue;
    partials = *peer_partials;
  }
  QMoEPrefillFinalizeSparseRoutesKernel<T, OutT><<<tile_rows, 256, 0, stream>>>(
      contributions, route_bias, scales, output, tile_rows, hidden_size, k, partials);
  return cudaGetLastError();
}
}  // namespace

cudaError_t LaunchQMoEPrefillFinalizeSparseRoutes(
    const half* contributions, const half* route_bias, const float* scales,
    half* output, int tile_rows, int hidden_size, int k, cudaStream_t stream,
    const QMoEPeerPartials* peer_partials) {
  return LaunchQMoEPrefillFinalizeSparseRoutesImpl(
      contributions, route_bias, scales, output, tile_rows, hidden_size, k, stream, peer_partials);
}

cudaError_t LaunchQMoEPrefillFinalizeSparseRoutes(
    const __nv_bfloat16* contributions, const __nv_bfloat16* route_bias, const float* scales,
    __nv_bfloat16* output, int tile_rows, int hidden_size, int k, cudaStream_t stream,
    const QMoEPeerPartials* peer_partials) {
  return LaunchQMoEPrefillFinalizeSparseRoutesImpl(
      contributions, route_bias, scales, output, tile_rows, hidden_size, k, stream, peer_partials);
}

cudaError_t LaunchQMoEPrefillFinalizeSparseRoutesF32(
    const half* contributions, const half* route_bias, const float* scales,
    float* output, int tile_rows, int hidden_size, int k, cudaStream_t stream) {
  return LaunchQMoEPrefillFinalizeSparseRoutesImpl(
      contributions, route_bias, scales, output, tile_rows, hidden_size, k, stream, nullptr);
}

cudaError_t LaunchQMoEPrefillFinalizeSparseRoutesF32(
    const __nv_bfloat16* contributions, const __nv_bfloat16* route_bias, const float* scales,
    float* output, int tile_rows, int hidden_size, int k, cudaStream_t stream) {
  return LaunchQMoEPrefillFinalizeSparseRoutesImpl(
      contributions, route_bias, scales, output, tile_rows, hidden_size, k, stream, nullptr);
}

cudaError_t LaunchQMoESharedExpertCombine(
    __nv_bfloat16* shared_out, const __nv_bfloat16* routed_out,
    int count, int trigger, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  const int vec4_count = count >> 3;
  const int blocks = std::min(16, (vec4_count + 255) / 256);
  QMoESharedExpertCombineKernel<<<blocks, 256, 0, stream>>>(shared_out, routed_out, vec4_count, trigger);
  return cudaGetLastError();
}

// Shared with the fused routing prologue in the LLM MoE runner (moe_kernels.cu); see
// core/providers/cuda/cu_inc/topk_warp_sort.cuh for why these live in a header.
using onnxruntime::cuda::topk::SafeInvSum;
using onnxruntime::cuda::topk::SoftmaxScale;
using onnxruntime::cuda::topk::TopKNormalizeDenom;
using onnxruntime::cuda::topk::WarpReduceMax;
using onnxruntime::cuda::topk::WarpReduceSum;

template <typename BlockReduce>
__device__ __forceinline__ float BlockReduceMax(float value, typename BlockReduce::TempStorage& temp_storage) {
#if CUDART_VERSION >= 12090
  return BlockReduce(temp_storage).Reduce(value, ::cuda::maximum());
#else
  return BlockReduce(temp_storage).Reduce(value, cub::Max());
#endif
}

template <typename BlockReduce>
__device__ __forceinline__ float BlockReduceSum(float value, typename BlockReduce::TempStorage& temp_storage) {
#if CUDART_VERSION >= 12090
  return BlockReduce(temp_storage).Reduce(value, ::cuda::std::plus());
#else
  return BlockReduce(temp_storage).Reduce(value, cub::Sum());
#endif
}

template <typename T>
__global__ void SoftmaxTopKKernel(const T* logits, float* topk_scales, int* topk_indices,
                                  int num_rows, int num_experts, int k, bool normalize_scales) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= num_rows) return;

  const T* row_logits = logits + row * num_experts;
  float* row_scales = topk_scales + row * k;
  int* row_indices = topk_indices + row * k;

  // 1. Find max for numerical stability
  float max_val = onnxruntime::cuda::topk::kNegativeInfinity;
  for (int i = 0; i < num_experts; ++i) {
    float val = static_cast<float>(row_logits[i]);
    if (val > max_val) max_val = val;
  }

  // 2. Compute exp sum
  float sum_exp = 0.0f;
  for (int i = 0; i < num_experts; ++i) {
    sum_exp += expf(static_cast<float>(row_logits[i]) - max_val);
  }
  const float inv_sum = SafeInvSum(sum_exp);

  // 3. Compute Softmax and find TopK
  // For small k, we can do a simple selection.
  // Note: This is efficient only for small k and small num_experts.

  // We can compute softmax values on the fly or store them.
  // Given we need topK, let's just compute all softmax values then pick top K.
  // (Optimization: use a heap or similar if K is small and N is large)

  for (int i = 0; i < k; ++i) {
    row_scales[i] = -FLT_MAX;
    row_indices[i] = -1;
  }

  for (int i = 0; i < num_experts; ++i) {
    float prob = SoftmaxScale(static_cast<float>(row_logits[i]), max_val, inv_sum);

    // Insert into top-k logic
    // Simple insertion sort for very small k (e.g. k=2)
    for (int j = 0; j < k; ++j) {
      if (prob > row_scales[j]) {
        // Shift current values down
        for (int m = k - 1; m > j; --m) {
          row_scales[m] = row_scales[m - 1];
          row_indices[m] = row_indices[m - 1];
        }
        row_scales[j] = prob;
        row_indices[j] = i;
        break;
      }
    }
  }

  // 4. Normalize if requested
  if (normalize_scales) {
    float scale_sum = 0.0f;
    for (int i = 0; i < k; ++i) {
      scale_sum += row_scales[i];
    }
    if (scale_sum > kTopKNormalizeEpsilon) {
      for (int i = 0; i < k; ++i) {
        row_scales[i] /= scale_sum;
      }
    }
  }
}

// Block-per-row softmax + top-k using a CUB block sort. Each block sorts one
// row's logits (descending) and reads the first k. A full sort of 256 logits is
// ~2.5x faster than k rounds of block-argmax on this size (benchmarked), and is
// the layout onnxruntime-genai's top-k benchmarks also recommend (CUB block
// merge) for sort sizes up to ~1024. The capacity (kBlockSize*kItemsPerThread)
// must be >= num_experts; padding lanes carry (-inf, INT_MAX) so valid -inf
// expert scores sort ahead of padding. Tie-breaking matches the scalar kernel
// (lower expert index first) via the same packed stable sort key used by the
// warp merge path.

template <typename T, int kBlockSize, int kItemsPerThread>
__global__ void SoftmaxTopKMergeKernel(const T* logits, float* topk_scales, int* topk_indices,
                                       int num_rows, int num_experts, int k, bool normalize_scales) {
  const int row = blockIdx.x;
  if (row >= num_rows) return;

  const T* row_logits = logits + static_cast<size_t>(row) * num_experts;
  const int tid = threadIdx.x;

  using BlockMergeSort = cub::BlockMergeSort<uint64_t, kBlockSize, kItemsPerThread, cub::NullType>;
  using BlockReduce = cub::BlockReduce<float, kBlockSize>;
  __shared__ union {
    typename BlockMergeSort::TempStorage merge;
    typename BlockReduce::TempStorage reduce;
  } temp;
  __shared__ float s_topk[64];  // k <= 64
  __shared__ float s_max;
  __shared__ float s_sum;

  // Load this thread's packed (logit, expert index) keys in a blocked
  // arrangement: thread t owns indices [t*ipt, t*ipt+ipt).
  uint64_t keys[kItemsPerThread];
  float local_max = onnxruntime::cuda::topk::kNegativeInfinity;
#pragma unroll
  for (int j = 0; j < kItemsPerThread; ++j) {
    const int idx = tid * kItemsPerThread + j;
    const float logit = (idx < num_experts) ? static_cast<float>(row_logits[idx])
                                            : onnxruntime::cuda::topk::kNegativeInfinity;
    const int index = (idx < num_experts) ? idx : INT_MAX;
    keys[j] = onnxruntime::cuda::topk::PackStableSortKey(logit, index);
    local_max = fmaxf(local_max, logit);
  }

  // Softmax denominator over all experts (needed when normalize_scales is false;
  // when true it cancels in the top-k normalization but is still correct).
  const float block_max = BlockReduceMax<BlockReduce>(local_max, temp.reduce);
  if (tid == 0) s_max = block_max;
  // Single barrier: publishes s_max to all threads and also separates the two
  // BlockReduce uses that share temp.reduce.
  __syncthreads();
  const float max_val = s_max;

  float local_sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kItemsPerThread; ++j) {
    const int idx = tid * kItemsPerThread + j;
    if (idx < num_experts) {
      local_sum += expf(onnxruntime::cuda::topk::UnpackStableSortScore(keys[j]) - max_val);
    }
  }
  const float block_sum = BlockReduceSum<BlockReduce>(local_sum, temp.reduce);
  if (tid == 0) s_sum = block_sum;
  // Single barrier: publishes s_sum and separates temp.reduce from temp.merge.
  __syncthreads();
  const float inv_sum = SafeInvSum(s_sum);

  // Sort packed (logit, index) keys descending. Result stays in a blocked
  // layout, so sorted rank r lives in thread (r / ipt), item (r % ipt). Sort()
  // leaves the sorted keys in each thread's registers and temp.merge is not
  // reused afterwards, so no barrier is needed here; the shared s_topk writes
  // below are published by the barrier that follows them.
  BlockMergeSort(temp.merge).Sort(keys, onnxruntime::cuda::topk::Greater<uint64_t>());

#pragma unroll
  for (int j = 0; j < kItemsPerThread; ++j) {
    const int rank = tid * kItemsPerThread + j;
    if (rank < k) {
      const uint64_t key = keys[j];
      topk_indices[static_cast<size_t>(row) * k + rank] =
          onnxruntime::cuda::topk::UnpackStableSortIndex(key);
      s_topk[rank] = SoftmaxScale(onnxruntime::cuda::topk::UnpackStableSortScore(key), max_val, inv_sum);
    }
  }
  __syncthreads();

  if (tid == 0) {
    if (normalize_scales) {
      float scale_sum = 0.0f;
      for (int i = 0; i < k; ++i) scale_sum += s_topk[i];
      const float denom = TopKNormalizeDenom(normalize_scales, scale_sum);
      for (int i = 0; i < k; ++i) topk_scales[static_cast<size_t>(row) * k + i] = s_topk[i] / denom;
    } else {
      for (int i = 0; i < k; ++i) topk_scales[static_cast<size_t>(row) * k + i] = s_topk[i];
    }
  }
}

// Warp-bitonic softmax + top-k for num_experts <= 32. Each warp handles one
// row, with lane `l` owning expert `l`. The whole softmax reduction and the
// sort are done with warp shuffles (no shared memory). This is the fastest path
// for tiny expert counts per the onnxruntime-genai top-k benchmark. Tie-breaking
// (equal scores prefer the lower expert index) matches SoftmaxTopKMergeKernel.
template <typename T, int kWarpsPerBlock>
__global__ void SoftmaxTopKWarpBitonicKernel(const T* logits, float* topk_scales, int* topk_indices,
                                             int num_rows, int num_experts, int k, bool normalize_scales) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x * kWarpsPerBlock + threadIdx.y;
  if (row >= num_rows) return;

  const T* row_logits = logits + static_cast<size_t>(row) * num_experts;
  const float logit = (lane < num_experts) ? static_cast<float>(row_logits[lane])
                                           : onnxruntime::cuda::topk::kNegativeInfinity;

  const float max_val = WarpReduceMax(logit);

  // Warp-wide exp sum (softmax denominator over all experts).
  const float sum_exp = WarpReduceSum((lane < num_experts) ? expf(logit - max_val) : 0.0f);
  const float inv_sum = SafeInvSum(sum_exp);

  // Sort (logit, expert index) descending; sorting by logit is equivalent to
  // sorting by softmax probability since the mapping is monotonic.
  float score = logit;
  int index = (lane < num_experts) ? lane : INT_MAX;
  onnxruntime::cuda::topk::WarpBitonicSortDescending(score, index);

  // Lane r now holds the rank-r element. Compute the top-k probabilities.
  float prob = (lane < k) ? SoftmaxScale(score, max_val, inv_sum) : 0.0f;

  if (normalize_scales) {
    prob /= TopKNormalizeDenom(normalize_scales, WarpReduceSum(prob));
  }

  if (lane < k) {
    topk_scales[static_cast<size_t>(row) * k + lane] = prob;
    topk_indices[static_cast<size_t>(row) * k + lane] = index;
  }
}

// Warp-per-row softmax + top-k for expert counts in (64, kWarpSize * kItemsPerLane].
// Lane `l` owns experts l, l + 32, l + 64, ... (strided so the logit loads stay
// coalesced), and the whole row - softmax reduction and top-k selection alike - is
// resolved with warp shuffles in registers: no shared memory, no __syncthreads and
// no block-wide merge sort.
//
// This exists because the MoE decode shapes have very few rows, so the grid is a
// handful of blocks and the kernel is bound by its dependency chain rather than by
// throughput. SoftmaxTopKMergeKernel fully sorts all `num_experts` logits through
// cub::BlockMergeSort, whose per-round MergePath searches and barriers dominate that
// chain, while the top-k butterfly here costs a fixed ~5 shuffle rounds. Requires
// k <= kItemsPerLane; tie-breaking matches SoftmaxTopKMergeKernel via the same
// packed stable sort key.
template <typename T, int kItemsPerLane, int kRowsPerBlock>
__global__ void SoftmaxTopKWarpTopKKernel(const T* logits, float* topk_scales, int* topk_indices,
                                          int num_rows, int num_experts, int k, bool normalize_scales) {
  constexpr int kWarpSize = onnxruntime::cuda::topk::kWarpSize;
  const int row = blockIdx.x * kRowsPerBlock + static_cast<int>(threadIdx.y);
  if (row >= num_rows) return;

  const int lane = threadIdx.x;
  const T* row_logits = logits + static_cast<size_t>(row) * num_experts;

  // Padding lanes carry (-inf, INT_MAX) so that valid -inf expert scores sort ahead.
  uint64_t keys[kItemsPerLane];
  float local_max = onnxruntime::cuda::topk::kNegativeInfinity;
#pragma unroll
  for (int j = 0; j < kItemsPerLane; ++j) {
    const int idx = j * kWarpSize + lane;
    const float logit = (idx < num_experts) ? static_cast<float>(row_logits[idx])
                                            : onnxruntime::cuda::topk::kNegativeInfinity;
    keys[j] = onnxruntime::cuda::topk::PackStableSortKey(logit, (idx < num_experts) ? idx : INT_MAX);
    local_max = fmaxf(local_max, logit);
  }

  // Softmax denominator over all experts (needed when normalize_scales is false;
  // when true it cancels in the top-k normalization but is still correct).
  const float max_val = WarpReduceMax(local_max);
  float local_sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kItemsPerLane; ++j) {
    if (j * kWarpSize + lane < num_experts) {
      local_sum += expf(onnxruntime::cuda::topk::UnpackStableSortScore(keys[j]) - max_val);
    }
  }
  const float inv_sum = SafeInvSum(WarpReduceSum(local_sum));

  // Every lane ends up holding the row's top kItemsPerLane keys, sorted descending.
  onnxruntime::cuda::topk::WarpBitonicTopN<kItemsPerLane>(keys);

  float probs[kItemsPerLane];
  float scale_sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kItemsPerLane; ++j) {
    probs[j] = SoftmaxScale(onnxruntime::cuda::topk::UnpackStableSortScore(keys[j]), max_val, inv_sum);
    if (j < k) scale_sum += probs[j];
  }
  const float denom = TopKNormalizeDenom(normalize_scales, scale_sum);

  // The results are replicated across the warp, so lane j simply writes rank j.
#pragma unroll
  for (int j = 0; j < kItemsPerLane; ++j) {
    if (lane == j && j < k) {
      topk_scales[static_cast<size_t>(row) * k + j] = normalize_scales ? (probs[j] / denom) : probs[j];
      topk_indices[static_cast<size_t>(row) * k + j] = onnxruntime::cuda::topk::UnpackStableSortIndex(keys[j]);
    }
  }
}

// Warp CUB merge sort softmax + top-k for num_experts <= kBufferSize (64). One
// warp (32 threads) per block sorts a row's logits held in shared memory. This
// is the genai-recommended path for sort sizes in (32, 64]. Tie-breaking
// matches SoftmaxTopKMergeKernel via a packed stable sort key.
template <typename T, int kBufferSize>
__global__ void SoftmaxTopKWarpMergeKernel(const T* logits, float* topk_scales, int* topk_indices,
                                           int num_rows, int num_experts, int k, bool normalize_scales) {
  constexpr int kWarpSize = onnxruntime::cuda::topk::kWarpSize;
  using WarpMergeSorter = onnxruntime::cuda::topk::WarpMergeSorter<kBufferSize>;

  const int row = blockIdx.x;
  if (row >= num_rows) return;
  const int lane = threadIdx.x;

  __shared__ float s_scores[kBufferSize];
  __shared__ int s_indices[kBufferSize];
  __shared__ typename WarpMergeSorter::TempStorage temp_storage;

  const T* row_logits = logits + static_cast<size_t>(row) * num_experts;

  // Load logits into shared memory and compute the warp-wide max.
  float local_max = onnxruntime::cuda::topk::kNegativeInfinity;
  for (int i = lane; i < kBufferSize; i += kWarpSize) {
    const float v = (i < num_experts) ? static_cast<float>(row_logits[i])
                                      : onnxruntime::cuda::topk::kNegativeInfinity;
    s_scores[i] = v;
    s_indices[i] = (i < num_experts) ? i : INT_MAX;
    local_max = fmaxf(local_max, v);
  }
  const float max_val = WarpReduceMax(local_max);

  // Warp-wide exp sum over all experts.
  float local_sum = 0.0f;
  for (int i = lane; i < num_experts; i += kWarpSize) {
    local_sum += expf(s_scores[i] - max_val);
  }
  const float inv_sum = SafeInvSum(WarpReduceSum(local_sum));

  // Each lane reads back only the slots it wrote above, so the sort needs no barrier before it.
  WarpMergeSorter::Sort(s_scores, s_indices, temp_storage, num_experts);
  // Sort's blocked write-back must be visible to the strided reads below.
  __syncwarp();

  // s_scores[r]/s_indices[r] now hold the rank-r logit/expert index.
  float scale_sum = 0.0f;
  if (normalize_scales) {
    for (int i = lane; i < k; i += kWarpSize) {
      scale_sum += SoftmaxScale(s_scores[i], max_val, inv_sum);
    }
    scale_sum = WarpReduceSum(scale_sum);
  }
  const float denom = TopKNormalizeDenom(normalize_scales, scale_sum);

  for (int i = lane; i < k; i += kWarpSize) {
    const float prob = SoftmaxScale(s_scores[i], max_val, inv_sum);
    topk_scales[static_cast<size_t>(row) * k + i] = normalize_scales ? (prob / denom) : prob;
    topk_indices[static_cast<size_t>(row) * k + i] = s_indices[i];
  }
}

template <typename KernelPtr>
bool IsFusedRouteKernelSm90Available(KernelPtr kernel) {
  static thread_local int cached_device = -1;
  static thread_local KernelPtr cached_kernel = nullptr;
  static thread_local bool available = false;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (device != cached_device || kernel != cached_kernel) {
    int driver_version = 0;
    int sm_major = 0;
    cudaFuncAttributes attributes{};
    if (cudaDriverGetVersion(&driver_version) != cudaSuccess ||
        cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    available = driver_version >= 12000 && sm_major >= 9 &&
                attributes.ptxVersion >= 90 && attributes.binaryVersion >= 90;
    cached_device = device;
    cached_kernel = kernel;
  }
  return available;
}

// The 256-expert envelope supports 1..8 rows and k in {1, 2, 4, 6, 8} (num_rows * k <= 64).
static bool CanUseFusedRouteMaps256(int64_t num_rows, int64_t num_experts, int64_t k) {
  const bool supported_k = k == 1 || k == 2 || k == 4 || k == 6 || k == 8;
  return num_experts == kFusedRoute256Experts && num_rows >= 1 && num_rows <= kFusedRoute256MaxRows && supported_k &&
         k <= kFusedRoute256MaxK && num_rows * k <= 64;
}

bool CanUseFusedRouteMaps(int64_t num_rows, int64_t num_experts, int64_t k) {
  // k is limited to the values the single-CTA radix-rank map builder supports (1, 2, 4, 6, 8, 10): the fused path then
  // replaces exactly the launches it is bit-identical to; other k keep the generic route.
  const bool supported_k = k == 1 || k == 2 || k == 4 || k == 6 || k == 8 || k == 10;
  return (num_rows >= 1 && num_rows <= kFusedRouteMaxRows && num_experts == kFusedRouteExperts && supported_k) ||
         CanUseFusedRouteMaps256(num_rows, num_experts, k);
}

template <typename KernelPtr, typename T>
bool LaunchFusedRouteKernel(KernelPtr kernel, int threads, const T* logits, float* topk_scales, int* topk_indices,
                            int* permuted_row_to_unpermuted_row, int* unpermuted_row_to_permuted_row,
                            int* permuted_expert, int64_t* expert_first_token_offset, int num_rows, int k,
                            bool normalize_scales, bool pdl, cudaStream_t stream, const int64_t* d_active_rows) {
  if (!IsFusedRouteKernelSm90Available(kernel)) {
    return false;
  }
  if (pdl) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1);
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attribute[1]{};
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attribute;
    config.numAttrs = 1;
    const cudaError_t status = cudaLaunchKernelEx(
        &config, kernel, logits, topk_scales, topk_indices, permuted_row_to_unpermuted_row,
        unpermuted_row_to_permuted_row, permuted_expert, expert_first_token_offset, num_rows, k, normalize_scales,
        d_active_rows);
    if (status == cudaSuccess) {
      return true;
    }
    if (status != cudaErrorInvalidValue && status != cudaErrorNotSupported) {
      ORT_ENFORCE(status == cudaSuccess, "fused QMoE routing launch failed: ", cudaGetErrorString(status));
    }
    (void)cudaGetLastError();
  }
  kernel<<<1, threads, 0, stream>>>(
      logits, topk_scales, topk_indices, permuted_row_to_unpermuted_row,
      unpermuted_row_to_permuted_row, permuted_expert, expert_first_token_offset, num_rows, k, normalize_scales,
      d_active_rows);
  CUDA_CALL_THROW(cudaGetLastError());
  return true;
}

template <typename T>
bool LaunchFusedRouteMapsT(const T* logits, float* topk_scales, int* topk_indices,
                           int* permuted_row_to_unpermuted_row, int* unpermuted_row_to_permuted_row,
                           int* permuted_expert, int64_t* expert_first_token_offset, int num_rows,
                           int num_experts, int k, bool normalize_scales, bool pdl, cudaStream_t stream,
                           const int64_t* d_active_rows) {
  if (reinterpret_cast<uintptr_t>(logits) % 8 != 0) {
    return false;
  }
  if (CanUseFusedRouteMaps256(num_rows, num_experts, k)) {
    if (k == 8) {
      return LaunchFusedRouteKernel(FusedSoftmaxTopKMaps256Kernel<T, 8>, kFusedRoute256Threads, logits, topk_scales,
                                    topk_indices, permuted_row_to_unpermuted_row, unpermuted_row_to_permuted_row,
                                    permuted_expert, expert_first_token_offset, num_rows, k, normalize_scales, pdl,
                                    stream, d_active_rows);
    }
    return LaunchFusedRouteKernel(FusedSoftmaxTopKMaps256Kernel<T, 0>, kFusedRoute256Threads, logits, topk_scales,
                                  topk_indices, permuted_row_to_unpermuted_row, unpermuted_row_to_permuted_row,
                                  permuted_expert, expert_first_token_offset, num_rows, k, normalize_scales, pdl,
                                  stream, d_active_rows);
  }
  if (!CanUseFusedRouteMaps(num_rows, num_experts, k)) {
    return false;
  }
  if (k == 10) {
    return LaunchFusedRouteKernel(FusedSoftmaxTopKMapsKernel<T, 10>, kFusedRouteThreads, logits, topk_scales,
                                  topk_indices, permuted_row_to_unpermuted_row, unpermuted_row_to_permuted_row,
                                  permuted_expert, expert_first_token_offset, num_rows, k, normalize_scales, pdl,
                                  stream, d_active_rows);
  }
  return LaunchFusedRouteKernel(FusedSoftmaxTopKMapsKernel<T, 0>, kFusedRouteThreads, logits, topk_scales,
                                topk_indices, permuted_row_to_unpermuted_row, unpermuted_row_to_permuted_row,
                                permuted_expert, expert_first_token_offset, num_rows, k, normalize_scales, pdl,
                                stream, d_active_rows);
}

bool LaunchFusedRouteMaps(const half* logits, float* topk_scales, int* topk_indices, int* r2u, int* u2r, int* expert,
                          int64_t* offsets, int num_rows, int num_experts, int k, bool normalize_scales, bool pdl,
                          cudaStream_t stream, const int64_t* d_active_rows) {
  return LaunchFusedRouteMapsT<half>(logits, topk_scales, topk_indices, r2u, u2r, expert, offsets, num_rows,
                                     num_experts, k, normalize_scales, pdl, stream, d_active_rows);
}

bool LaunchFusedRouteMaps(const __nv_bfloat16* logits, float* topk_scales, int* topk_indices, int* r2u, int* u2r,
                          int* expert, int64_t* offsets, int num_rows, int num_experts, int k, bool normalize_scales,
                          bool pdl, cudaStream_t stream, const int64_t* d_active_rows) {
  return LaunchFusedRouteMapsT<__nv_bfloat16>(logits, topk_scales, topk_indices, r2u, u2r, expert, offsets, num_rows,
                                              num_experts, k, normalize_scales, pdl, stream, d_active_rows);
}

template <typename T>
bool LaunchFusedInt3RouteGroupsT(const T* logits, float* topk_scales, int* topk_indices, int2* route_groups,
                                 int num_rows, int num_experts, int k, bool normalize_scales, cudaStream_t stream) {
  if (num_rows < 1 || num_rows > kFusedRouteMaxRows || num_experts != kFusedRouteExperts ||
      k < 1 || k > kFusedRouteMaxK || reinterpret_cast<uintptr_t>(logits) % 8 != 0) {
    return false;
  }
  if (k == 10) {
    FusedInt3SoftmaxTopKGroupsKernel<T, 10><<<1, kFusedRouteThreads, 0, stream>>>(
        logits, topk_scales, topk_indices, route_groups, num_rows, k, normalize_scales);
  } else {
    FusedInt3SoftmaxTopKGroupsKernel<T, 0><<<1, kFusedRouteThreads, 0, stream>>>(
        logits, topk_scales, topk_indices, route_groups, num_rows, k, normalize_scales);
  }
  CUDA_CALL_THROW(cudaGetLastError());
  return true;
}

bool LaunchFusedInt3RouteGroups(const half* logits, float* topk_scales, int* topk_indices, int2* route_groups,
                                int num_rows, int num_experts, int k, bool normalize_scales, cudaStream_t stream) {
  return LaunchFusedInt3RouteGroupsT<half>(logits, topk_scales, topk_indices, route_groups,
                                           num_rows, num_experts, k, normalize_scales, stream);
}

bool LaunchFusedInt3RouteGroups(const __nv_bfloat16* logits, float* topk_scales, int* topk_indices, int2* route_groups,
                                int num_rows, int num_experts, int k, bool normalize_scales, cudaStream_t stream) {
  return LaunchFusedInt3RouteGroupsT<__nv_bfloat16>(logits, topk_scales, topk_indices, route_groups,
                                                    num_rows, num_experts, k, normalize_scales, stream);
}

__global__ void __launch_bounds__(256) BuildInt3RouteGroupsPairedFirstKernel(
    const int* __restrict__ topk_indices, int2* __restrict__ route_groups, int num_pairs) {
  __shared__ int s_key[256];
  __shared__ int s_sorted_expert[256];
  __shared__ int s_sorted_route[256];
  __shared__ int s_warp_paired[8];
  __shared__ int s_warp_single[8];

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < num_pairs) {
    const int exp = __ldg(&topk_indices[tid]);
    s_key[tid] = (exp << 8) | tid;
  }
  __syncthreads();

  if (tid < num_pairs) {
    const int my_key = s_key[tid];
    int rank = 0;
    for (int q = 0; q < num_pairs; ++q) {
      rank += (s_key[q] < my_key) ? 1 : 0;
    }
    s_sorted_expert[rank] = my_key >> 8;
    s_sorted_route[rank] = my_key & 0xFF;
  }
  __syncthreads();

  bool is_paired = false;
  bool is_single = false;
  int2 grp = make_int2(-1, -1);
  if (tid < num_pairs) {
    const int e = s_sorted_expert[tid];
    int pos_in_run = 0;
    for (int d = 1; d <= tid && s_sorted_expert[tid - d] == e; ++d) {
      ++pos_in_run;
    }
    if ((pos_in_run & 1) == 0) {
      const int r0 = s_sorted_route[tid];
      const int r1 = (tid + 1 < num_pairs && s_sorted_expert[tid + 1] == e) ? s_sorted_route[tid + 1] : -1;
      grp = make_int2(r0, r1);
      if (r1 >= 0) {
        is_paired = true;
      } else {
        is_single = true;
      }
    }
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t paired_mask = __ballot_sync(0xFFFFFFFFu, is_paired);
  const uint32_t single_mask = __ballot_sync(0xFFFFFFFFu, is_single);
  if (lane == 0) {
    s_warp_paired[warp] = __popc(paired_mask);
    s_warp_single[warp] = __popc(single_mask);
  }
  __syncthreads();

  int total_paired = 0;
  int total_single = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    total_paired += s_warp_paired[w];
    total_single += s_warp_single[w];
  }
  const int total_groups = total_paired + total_single;

  if (is_paired) {
    int idx = __popc(paired_mask & ((1u << lane) - 1u));
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) idx += s_warp_paired[w];
    }
    route_groups[idx] = grp;
  } else if (is_single) {
    int idx = total_paired + __popc(single_mask & ((1u << lane) - 1u));
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) idx += s_warp_single[w];
    }
    route_groups[idx] = grp;
  }
  if (tid >= total_groups && tid < num_pairs) {
    route_groups[tid] = make_int2(-1, -1);
  }
}

void LaunchBuildInt3RouteGroups(const int* topk_indices, int2* route_groups, int num_pairs, cudaStream_t stream) {
  ORT_ENFORCE(num_pairs > 0 && num_pairs <= 256,
              "BuildInt3RouteGroups requires 0 < num_pairs <= 256, got ", num_pairs);
  BuildInt3RouteGroupsPairedFirstKernel<<<1, 256, 0, stream>>>(topk_indices, route_groups, num_pairs);
  CUDA_CALL_THROW(cudaGetLastError());
}

template <typename T>
void DispatchSoftmaxTopK(const T* logits, float* topk_scales, int* topk_indices,
                         int num_rows, int num_experts, int k, bool normalize_scales,
                         cudaStream_t stream) {
  ORT_ENFORCE(k > 0 && k <= num_experts,
              "SoftmaxTopK requires 0 < k <= num_experts, got k=", k,
              " and num_experts=", num_experts);

  // Block-per-row CUB merge sort is the fastest path for the common decode case
  // (one block fully sorts a row). Pick the smallest capacity that covers
  // num_experts. k must fit in s_topk (<= 64).
  const dim3 grid(static_cast<unsigned>(num_rows));
  if (k <= 64 && num_experts <= 1024) {
    // Tiny expert counts: a single warp sorts a row entirely in registers via
    // an in-register bitonic sort (no shared memory). Multiple warps per block
    // process multiple rows for better occupancy.
    if (num_experts <= onnxruntime::cuda::topk::kWarpBitonicMaxSize) {
      constexpr int kWarpsPerBlock = 8;
      const dim3 block(static_cast<unsigned>(onnxruntime::cuda::topk::kWarpSize), kWarpsPerBlock);
      const dim3 bitonic_grid(static_cast<unsigned>((num_rows + kWarpsPerBlock - 1) / kWarpsPerBlock));
      SoftmaxTopKWarpBitonicKernel<T, kWarpsPerBlock><<<bitonic_grid, block, 0, stream>>>(
          logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales);
      return;
    } else if (num_experts <= onnxruntime::cuda::topk::kWarpMergeMaxSize) {
      // Single warp per row sorts up to 64 logits in shared memory (CUB warp
      // merge sort), the genai-recommended path for sort sizes in (32, 64].
      SoftmaxTopKWarpMergeKernel<T, 64><<<grid, onnxruntime::cuda::topk::kWarpSize, 0, stream>>>(
          logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales);
      return;
    } else if (num_experts <= 256 && k <= 8) {
      // Warp-per-row register top-k. Pick the smallest per-lane capacity that both
      // covers num_experts across the warp and can hold the requested k.
      constexpr int kRowsPerBlock = 4;
      const dim3 warp_block(static_cast<unsigned>(onnxruntime::cuda::topk::kWarpSize), kRowsPerBlock);
      const dim3 warp_grid(static_cast<unsigned>((num_rows + kRowsPerBlock - 1) / kRowsPerBlock));
      const int items_per_lane =
          std::max(k, (num_experts + onnxruntime::cuda::topk::kWarpSize - 1) / onnxruntime::cuda::topk::kWarpSize);
      if (items_per_lane <= 4) {
        SoftmaxTopKWarpTopKKernel<T, 4, kRowsPerBlock><<<warp_grid, warp_block, 0, stream>>>(
            logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales);
      } else {
        SoftmaxTopKWarpTopKKernel<T, 8, kRowsPerBlock><<<warp_grid, warp_block, 0, stream>>>(
            logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales);
      }
      return;
    } else if (num_experts <= 128) {
      SoftmaxTopKMergeKernel<T, 128, 1><<<grid, 128, 0, stream>>>(
          logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales);
      return;
    } else if (num_experts <= 256) {
      SoftmaxTopKMergeKernel<T, 128, 2><<<grid, 128, 0, stream>>>(
          logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales);
      return;
    } else if (num_experts <= 512) {
      SoftmaxTopKMergeKernel<T, 128, 4><<<grid, 128, 0, stream>>>(
          logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales);
      return;
    } else /*if (num_experts <= 1024)*/ {
      SoftmaxTopKMergeKernel<T, 256, 4><<<grid, 256, 0, stream>>>(
          logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales);
      return;
    }
  } else {
    // Fall back to the simple one-thread-per-row kernel.
    const int block = 256;
    const int grid_1d = Compute1DGridSize(num_rows, block);
    SoftmaxTopKKernel<T><<<grid_1d, block, 0, stream>>>(
        logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales);
  }
}

__global__ void PruneTopKTailKernel(float* topk_scales, int* topk_indices,
                                    int num_rows, int k, float min_expert_weight,
                                    bool renormalize_after_prune) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= num_rows) return;
  float* row_scales = topk_scales + static_cast<size_t>(row) * k;
  int* row_indices = topk_indices + static_cast<size_t>(row) * k;
  float kept_sum = row_scales[0];
  bool any_pruned = false;
  for (int r = 1; r < k; ++r) {
    if (row_scales[r] < min_expert_weight) {
      row_scales[r] = 0.0f;
      row_indices[r] = -2;
      any_pruned = true;
    } else {
      kept_sum += row_scales[r];
    }
  }
  if (renormalize_after_prune && any_pruned && kept_sum > kTopKNormalizeEpsilon) {
    const float inv_kept = 1.0f / kept_sum;
    for (int r = 0; r < k; ++r) {
      if (row_indices[r] >= 0) {
        row_scales[r] *= inv_kept;
      }
    }
  }
}

void LaunchSoftmaxTopK(
    const float* logits,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales,
    cudaStream_t stream,
    float min_expert_weight,
    bool renormalize_after_prune) {
  DispatchSoftmaxTopK<float>(logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales, stream);
  if (min_expert_weight > 0.0f && num_rows > 0 && k > 1) {
    PruneTopKTailKernel<<<Compute1DGridSize(num_rows, 256), 256, 0, stream>>>(
        topk_scales, topk_indices, num_rows, k, min_expert_weight, renormalize_after_prune);
  }
}

void LaunchSoftmaxTopK(
    const half* logits,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales,
    cudaStream_t stream,
    float min_expert_weight,
    bool renormalize_after_prune) {
  DispatchSoftmaxTopK<half>(logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales, stream);
  if (min_expert_weight > 0.0f && num_rows > 0 && k > 1) {
    PruneTopKTailKernel<<<Compute1DGridSize(num_rows, 256), 256, 0, stream>>>(
        topk_scales, topk_indices, num_rows, k, min_expert_weight, renormalize_after_prune);
  }
}

void LaunchSoftmaxTopK(
    const __nv_bfloat16* logits,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales,
    cudaStream_t stream,
    float min_expert_weight,
    bool renormalize_after_prune) {
  DispatchSoftmaxTopK<__nv_bfloat16>(logits, topk_scales, topk_indices, num_rows, num_experts, k, normalize_scales, stream);
  if (min_expert_weight > 0.0f && num_rows > 0 && k > 1) {
    PruneTopKTailKernel<<<Compute1DGridSize(num_rows, 256), 256, 0, stream>>>(
        topk_scales, topk_indices, num_rows, k, min_expert_weight, renormalize_after_prune);
  }
}

namespace {
__device__ __forceinline__ float LoadRouterVal(const void* ptr, int dtype, int64_t idx) {
  if (dtype == 0) return __ldg(static_cast<const float*>(ptr) + idx);
  if (dtype == 1) return __half2float(__ldg(static_cast<const half*>(ptr) + idx));
  return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(ptr) + idx));
}

__device__ __forceinline__ uint32_t OrderedScoreKey(float f) {
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Loads slot i = expert lane + 32 * i of one row; a null pointer yields zeros (absent router bias).
template <int kPerLane>
__device__ __forceinline__ void LoadRouterSlots(const void* ptr, int dtype, int64_t row_offset, int lane,
                                                int num_experts, float (&out)[kPerLane]) {
  if (ptr == nullptr) {
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) out[i] = 0.0f;
  } else if (dtype == 0) {
    const float* p = static_cast<const float*>(ptr) + row_offset;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int e = lane + (i << 5);
      out[i] = e < num_experts ? __ldg(p + e) : 0.0f;
    }
  } else if (dtype == 1) {
    const half* p = static_cast<const half*>(ptr) + row_offset;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int e = lane + (i << 5);
      out[i] = e < num_experts ? __half2float(__ldg(p + e)) : 0.0f;
    }
  } else {
    const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(ptr) + row_offset;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int e = lane + (i << 5);
      out[i] = e < num_experts ? __bfloat162float(__ldg(p + e)) : 0.0f;
    }
  }
}

// One warp per row; expert e lives in lane e % 32, slot e / 32. Scores become order-preserving uint32 keys (every
// finite or -inf score maps above 0, so 0 marks a taken or absent slot). Each step reduces the lanes' best keys with
// warp reduce instructions and picks the smallest expert id among equal keys, matching a stable descending top-k.
template <int kPerLane>
__global__ __launch_bounds__(32) void SigmoidBiasTopKKernel(
    const void* __restrict__ logits,
    int logits_dtype,
    const void* __restrict__ router_bias,
    int bias_dtype,
    float* __restrict__ topk_scales,
    int* __restrict__ topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales,
    float routed_scaling_factor,
    float min_expert_weight,
    bool renormalize_after_prune) {
  __shared__ float probs[kPerLane * 32];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= num_rows) return;
  const int lane = static_cast<int>(threadIdx.x);

  // Branch on dtype once per tensor so that all of a lane's loads issue back to back.
  float lg[kPerLane];
  float bias[kPerLane];
  LoadRouterSlots<kPerLane>(logits, logits_dtype, static_cast<int64_t>(row) * num_experts, lane, num_experts, lg);
  LoadRouterSlots<kPerLane>(router_bias, bias_dtype, 0, lane, num_experts, bias);
  uint32_t key[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int e = lane + (i << 5);
    key[i] = 0u;
    if (e < num_experts) {
      const float p = 1.0f / (1.0f + expf(-lg[i]));
      const float raw_s = p + bias[i];
      probs[e] = p;
      key[i] = OrderedScoreKey(isnan(raw_s) ? -INFINITY : raw_s);
    }
  }
  __syncwarp();

  // Lane-local argmax as a pairwise tree; the right operand wins only on a strictly larger key, so ties keep
  // the smaller slot (smaller expert id).
  const auto lane_best = [&](uint32_t& best_key, int& best_slot) {
    uint32_t k_tree[kPerLane];
    int s_tree[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      k_tree[i] = key[i];
      s_tree[i] = i;
    }
#pragma unroll
    for (int width = 1; width < kPerLane; width <<= 1) {
#pragma unroll
      for (int i = 0; i + width < kPerLane; i += 2 * width) {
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
  int sel_e = -1;
  for (int step = 0; step < k; ++step) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t max_key = __reduce_max_sync(0xffffffffu, lane_key);
    const uint32_t candidate = lane_key == max_key ? static_cast<uint32_t>(lane + (lane_slot << 5)) : 0xffffffffu;
    const uint32_t win_e = __reduce_min_sync(0xffffffffu, candidate);
#else
    uint32_t max_key = lane_key;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) max_key = max(max_key, __shfl_xor_sync(0xffffffffu, max_key, off));
    uint32_t win_e = lane_key == max_key ? static_cast<uint32_t>(lane + (lane_slot << 5)) : 0xffffffffu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) win_e = min(win_e, __shfl_xor_sync(0xffffffffu, win_e, off));
#endif
    if (lane == step) sel_e = static_cast<int>(win_e);
    if (lane == static_cast<int>(win_e & 31u)) {
      const int slot = static_cast<int>(win_e >> 5);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        if (i == slot) key[i] = 0u;
      }
      lane_best(lane_key, lane_slot);
    }
  }

  float sel_p = (lane < k) ? probs[sel_e] : 0.0f;
  float scale = sel_p;
  if (normalize_scales) {
    float sum_p = (lane < k) ? sel_p : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_p += __shfl_xor_sync(0xffffffffu, sum_p, off);
    }
    scale = sel_p / (sum_p + 1e-20f);
  }
  scale *= routed_scaling_factor;
  if (min_expert_weight > 0.0f && k > 1) {
    const bool pruned = (lane >= 1 && lane < k && scale < min_expert_weight);
    if (pruned) {
      scale = 0.0f;
      sel_e = -2;
    }
    if (renormalize_after_prune) {
      const unsigned any_pruned = __ballot_sync(0xffffffffu, pruned);
      if (any_pruned != 0u) {
        float kept_sum = (lane < k && !pruned) ? scale : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          kept_sum += __shfl_xor_sync(0xffffffffu, kept_sum, off);
        }
        if (kept_sum > kTopKNormalizeEpsilon && lane < k && !pruned) {
          scale *= (routed_scaling_factor / kept_sum);
        }
      }
    }
  }
  if (lane < k) {
    topk_indices[static_cast<int64_t>(row) * k + lane] = sel_e;
    topk_scales[static_cast<int64_t>(row) * k + lane] = scale;
  }
}
}  // namespace

void LaunchSigmoidBiasTopK(
    const void* logits,
    int logits_dtype,
    const void* router_bias,
    int bias_dtype,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales,
    float routed_scaling_factor,
    cudaStream_t stream,
    float min_expert_weight,
    bool renormalize_after_prune) {
  if (num_rows <= 0 || k <= 0 || k > num_experts || num_experts > 512 || k > 32) return;
  const unsigned int grid = static_cast<unsigned int>(num_rows);
#define ORT_SIGMOID_BIAS_TOPK(PER_LANE)                                                                \
  SigmoidBiasTopKKernel<PER_LANE><<<grid, 32, 0, stream>>>(                                            \
      logits, logits_dtype, router_bias, bias_dtype, topk_scales, topk_indices, num_rows, num_experts, \
      k, normalize_scales, routed_scaling_factor, min_expert_weight, renormalize_after_prune)
  if (num_experts <= 32) {
    ORT_SIGMOID_BIAS_TOPK(1);
  } else if (num_experts <= 64) {
    ORT_SIGMOID_BIAS_TOPK(2);
  } else if (num_experts <= 128) {
    ORT_SIGMOID_BIAS_TOPK(4);
  } else if (num_experts <= 256) {
    ORT_SIGMOID_BIAS_TOPK(8);
  } else {
    ORT_SIGMOID_BIAS_TOPK(16);
  }
#undef ORT_SIGMOID_BIAS_TOPK
}

namespace {
__global__ void QMoESigmoidTailSubstitutionKernel(
    const void* __restrict__ logits, int logits_dtype,
    const void* __restrict__ router_bias, int bias_dtype,
    float* __restrict__ topk_scales, int* __restrict__ topk_indices,
    const int* __restrict__ expert_slot,
    int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, float routed_scaling_factor,
    float routing_epsilon,
    QMoEOffloadTelemetry* telemetry,
    const int64_t* __restrict__ d_active_rows) {
  const int row = static_cast<int>(blockIdx.x);
  if (d_active_rows != nullptr) {
    const int64_t cap = *d_active_rows;
    if (cap > 0 && cap < static_cast<int64_t>(gridDim.x) && row >= static_cast<int>(cap)) return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  const int64_t row_base = static_cast<int64_t>(row) * num_experts;
  int* row_indices = topk_indices + row * k;
  float* row_scales = topk_scales + row * k;

  extern __shared__ uint32_t selected[];
  const int mask_words = num_experts / 32 + (num_experts % 32 != 0);
  for (int word = lane; word < mask_words; word += 32) selected[word] = 0;
  __syncwarp();

  int cold_before = 0;
  float raw_p_sum = 0.0f;
  for (int rank = lane; rank < k; rank += 32) {
    const int expert = row_indices[rank];
    if (expert >= 0 && expert < num_experts) {
      atomicOr(selected + expert / 32, uint32_t{1} << (expert % 32));
      cold_before += expert_slot[expert] < 0;
      const float lg = LoadRouterVal(logits, logits_dtype, row_base + expert);
      raw_p_sum += 1.0f / (1.0f + expf(-lg));
    }
  }
  __syncwarp();
  for (int offset = 16; offset > 0; offset /= 2) {
    cold_before += __shfl_down_sync(0xffffffffu, cold_before, offset);
    raw_p_sum += __shfl_down_sync(0xffffffffu, raw_p_sum, offset);
  }
  cold_before = __shfl_sync(0xffffffffu, cold_before, 0);
  raw_p_sum = __shfl_sync(0xffffffffu, raw_p_sum, 0);
  if (cold_before == 0) return;

  int substitutions = 0;
  for (int rank = min_rank; rank < k; ++rank) {
    const int expert = row_indices[rank];
    if (expert < 0 || expert >= num_experts || expert_slot[expert] >= 0) continue;
    const float orig_lg = LoadRouterVal(logits, logits_dtype, row_base + expert);
    const float orig_p = 1.0f / (1.0f + expf(-orig_lg));
    const float orig_b = (router_bias != nullptr) ? LoadRouterVal(router_bias, bias_dtype, expert) : 0.0f;
    const float orig_sel = orig_p + orig_b;

    float best_sel = -FLT_MAX;
    float best_p = 0.0f;
    int best_expert = num_experts;
    for (int candidate = lane; candidate < num_experts; candidate += 32) {
      if (expert_slot[candidate] < 0 ||
          (selected[candidate / 32] & (uint32_t{1} << (candidate % 32))) != 0) continue;
      const float c_lg = LoadRouterVal(logits, logits_dtype, row_base + candidate);
      const float c_p = 1.0f / (1.0f + expf(-c_lg));
      const float c_b = (router_bias != nullptr) ? LoadRouterVal(router_bias, bias_dtype, candidate) : 0.0f;
      const float c_sel = c_p + c_b;
      if (c_sel > best_sel || (c_sel == best_sel && candidate < best_expert)) {
        best_sel = c_sel;
        best_p = c_p;
        best_expert = candidate;
      }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      const float o_sel = __shfl_down_sync(0xffffffffu, best_sel, offset);
      const float o_p = __shfl_down_sync(0xffffffffu, best_p, offset);
      const int o_exp = __shfl_down_sync(0xffffffffu, best_expert, offset);
      if (lane + offset < 32 && (o_sel > best_sel || (o_sel == best_sel && o_exp < best_expert))) {
        best_sel = o_sel;
        best_p = o_p;
        best_expert = o_exp;
      }
    }
    best_sel = __shfl_sync(0xffffffffu, best_sel, 0);
    best_p = __shfl_sync(0xffffffffu, best_p, 0);
    best_expert = __shfl_sync(0xffffffffu, best_expert, 0);

    const float init_denom = (routing_epsilon > 0.0f) ? (raw_p_sum + routing_epsilon) : (raw_p_sum + 1e-20f);
    const float orig_norm_share = (init_denom == 0.0f) ? 0.0f : (orig_p / init_denom);
    const float sel_gap = fmaxf(0.0f, orig_sel - best_sel);
    const float p_gap = (init_denom == 0.0f) ? 0.0f : (fmaxf(0.0f, orig_p - best_p) / init_denom);
    const float eff_gap = fminf(sel_gap, p_gap);
    const bool share_ok = !normalize_scales || min_rank == 0 || orig_norm_share <= fmaxf(threshold * 4.0f, 0.16f);
    if (best_expert < num_experts && eff_gap <= threshold && share_ok) {
      if (lane == 0) {
        row_indices[rank] = best_expert;
        selected[expert / 32] &= ~(uint32_t{1} << (expert % 32));
        selected[best_expert / 32] |= uint32_t{1} << (best_expert % 32);
      }
      raw_p_sum += (best_p - orig_p);
      ++substitutions;
      __syncwarp();
    }
  }
  if (substitutions == 0) return;

  float final_p = 0.0f;
  if (lane < k) {
    const int e = row_indices[lane];
    if (e >= 0 && e < num_experts) {
      const float lg = LoadRouterVal(logits, logits_dtype, row_base + e);
      final_p = 1.0f / (1.0f + expf(-lg));
    }
  }
  float final_sum = final_p;
  for (int offset = 16; offset > 0; offset /= 2) {
    final_sum += __shfl_xor_sync(0xffffffffu, final_sum, offset);
  }
  if (lane < k) {
    float sc = final_p;
    if (normalize_scales) {
      if (routing_epsilon > 0.0f) {
        const float denom = final_sum + routing_epsilon;
        sc = (denom == 0.0f) ? 0.0f : (final_p / denom);
      } else {
        sc = (final_sum == 0.0f) ? 0.0f : (final_p / (final_sum + 1e-20f));
      }
    }
    row_scales[lane] = sc * routed_scaling_factor;
  }
  if (lane == 0 && telemetry != nullptr) {
    telemetry->substituted_routes_count[row] += substitutions;
    telemetry->zero_cold_conversions_count[row] += cold_before == substitutions;
  }
}
}  // namespace

cudaError_t LaunchQMoESigmoidTailSubstitution(
    const void* logits, int logits_dtype, const void* router_bias, int bias_dtype,
    float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_rows, int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, float routed_scaling_factor,
    cudaStream_t stream, QMoEOffloadTelemetry* telemetry,
    float routing_epsilon, const int64_t* d_active_rows) {
  if (num_rows <= 0 || num_rows > kQMoETailSubstitutionMaxRows || k <= 0 || k > 32 ||
      k > num_experts || num_experts > 512 || min_rank < 0 || min_rank >= k ||
      threshold <= 0.0f || logits == nullptr || topk_scales == nullptr ||
      topk_indices == nullptr || expert_slot == nullptr) {
    return cudaErrorInvalidValue;
  }
  const size_t mask_bytes = static_cast<size_t>(num_experts / 32 + (num_experts % 32 != 0)) * sizeof(uint32_t);
  QMoESigmoidTailSubstitutionKernel<<<static_cast<unsigned int>(num_rows), 32, mask_bytes, stream>>>(
      logits, logits_dtype, router_bias, bias_dtype, topk_scales, topk_indices, expert_slot,
      num_experts, k, min_rank, threshold, normalize_scales, routed_scaling_factor, routing_epsilon, telemetry,
      d_active_rows);
  return cudaGetLastError();
}

__global__ void QMoERemapExpertIndicesInPlaceKernel(
    int* __restrict__ indices, const int* __restrict__ slot_table, int64_t count) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) {
    const int e = indices[idx];
    if (e >= 0) {
      indices[idx] = slot_table[e];
    }
  }
}

cudaError_t LaunchQMoERemapExpertIndicesInPlace(
    int* expert_indices, const int* slot_table_dev, int64_t count, cudaStream_t stream) {
  if (count <= 0 || !expert_indices || !slot_table_dev) return cudaSuccess;
  constexpr int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((count + kThreads - 1) / kThreads);
  QMoERemapExpertIndicesInPlaceKernel<<<blocks, kThreads, 0, stream>>>(expert_indices, slot_table_dev, count);
  return cudaGetLastError();
}

template <typename T>
__global__ void QMoEPrePackZPKernel(const uint8_t* zp, const T* scales, T* out, int num_elements, float offset) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float s = static_cast<float>(scales[idx]);
    float z = static_cast<float>(zp[idx]);
    // Compute bias = (offset - zp) * scale
    // If offset = 0, bias = -zp * scale
    // If offset = 128 (e.g. for uint8 -> int8 shift), bias = (128 - zp) * scale
    out[idx] = static_cast<T>((offset - z) * s);
  }
}

void LaunchQMoEPrePackZP(
    const uint8_t* zp,
    const float* scales,
    float* output,
    int num_elements,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEPrePackZPKernel<float><<<grid, block, 0, stream>>>(zp, scales, output, num_elements, 0.0f);
}

void LaunchQMoEPrePackZP(
    const uint8_t* zp,
    const half* scales,
    half* output,
    int num_elements,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEPrePackZPKernel<half><<<grid, block, 0, stream>>>(zp, scales, output, num_elements, 0.0f);
}

void LaunchQMoEPrePackZP(
    const uint8_t* zp,
    const __nv_bfloat16* scales,
    __nv_bfloat16* output,
    int num_elements,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEPrePackZPKernel<__nv_bfloat16><<<grid, block, 0, stream>>>(zp, scales, output, num_elements, 0.0f);
}

template <typename T>
__global__ void QMoEPrePackPacked4BitZPKernel(const uint8_t* packed_zp, const T* scales, T* out, int num_elements, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float s = static_cast<float>(scales[idx]);

    // 4-bit unpacking with stride N
    // row = idx / N; col = idx % N;
    // byte_row = row >> 1; nibble = row & 1;
    // byte_idx = byte_row * N + col;

    int row = idx / N;
    int col = idx % N;
    int byte_idx = (row >> 1) * N + col;

    uint8_t packed_byte = packed_zp[byte_idx];
    uint8_t val = (packed_byte >> ((row & 1) << 2)) & 0x0F;
    float z = static_cast<float>(val);

    // Bias calculation for Cutlass dequantizer: (8.0 - ZP) * Scale
    // Cutlass dequantizer uses formula: (q - 8) * scale + bias
    // We want: (q - zp) * scale
    // (q - 8) * scale + bias = q*scale - 8*scale + bias
    // q*scale - zp*scale = q*scale - zp*scale
    // So: -8*scale + bias = -zp*scale => bias = (8 - zp) * scale
    out[idx] = static_cast<T>((8.0f - z) * s);
  }
}

void LaunchQMoEPrePackPacked4BitZPKernel(
    const uint8_t* packed_zp,
    const float* scales,
    float* output,
    int num_elements,
    int N,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEPrePackPacked4BitZPKernel<float><<<grid, block, 0, stream>>>(packed_zp, scales, output, num_elements, N);
}

void LaunchQMoEPrePackPacked4BitZPKernel(
    const uint8_t* packed_zp,
    const half* scales,
    half* output,
    int num_elements,
    int N,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEPrePackPacked4BitZPKernel<half><<<grid, block, 0, stream>>>(packed_zp, scales, output, num_elements, N);
}

void LaunchQMoEPrePackPacked4BitZPKernel(
    const uint8_t* packed_zp,
    const __nv_bfloat16* scales,
    __nv_bfloat16* output,
    int num_elements,
    int N,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEPrePackPacked4BitZPKernel<__nv_bfloat16><<<grid, block, 0, stream>>>(packed_zp, scales, output, num_elements, N);
}

void LaunchQMoEPrePackOffsetBias(
    const uint8_t* zp,
    const float* scales,
    float* output,
    int num_elements,
    float offset,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEPrePackZPKernel<float><<<grid, block, 0, stream>>>(zp, scales, output, num_elements, offset);
}

void LaunchQMoEPrePackOffsetBias(
    const uint8_t* zp,
    const half* scales,
    half* output,
    int num_elements,
    float offset,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEPrePackZPKernel<half><<<grid, block, 0, stream>>>(zp, scales, output, num_elements, offset);
}

void LaunchQMoEPrePackOffsetBias(
    const uint8_t* zp,
    const __nv_bfloat16* scales,
    __nv_bfloat16* output,
    int num_elements,
    float offset,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEPrePackZPKernel<__nv_bfloat16><<<grid, block, 0, stream>>>(zp, scales, output, num_elements, offset);
}

// Batched 4-bit packed ZP scaled bias kernel.
// Grid: (ceil(n/16), ceil(k_blocks/16), experts)
// Each thread computes one output element: output[e][out_row][out_col]
// where out_row in [0, k_blocks), out_col in [0, n).
// ZP layout: [experts, n, packed_k_blocks] with packed_k_blocks = (k_blocks+1)/2
// Scale/Output layout: [experts, k_blocks, n]
template <typename T>
__global__ void QMoEScaledZP4BitBatchedKernel(
    const uint8_t* packed_zp,
    const T* transposed_scale,
    T* scaled_zero_point,
    int n, int k_blocks,
    float default_zero_point) {
  int out_col = blockIdx.x * blockDim.x + threadIdx.x;
  int out_row = blockIdx.y * blockDim.y + threadIdx.y;
  int expert = blockIdx.z;

  if (out_col < n && out_row < k_blocks) {
    int packed_k_blocks = (k_blocks + 1) / 2;
    int64_t expert_zp_offset = static_cast<int64_t>(expert) * n * packed_k_blocks;
    int64_t expert_scale_offset = static_cast<int64_t>(expert) * k_blocks * n;

    // ZP is [n, packed_k_blocks] per expert; in_row = out_col, in_col = out_row
    int in_row = out_col;
    int in_col = out_row;
    int64_t packed_zp_offset = expert_zp_offset + static_cast<int64_t>(in_row) * packed_k_blocks + in_col / 2;
    uint8_t packed_byte = packed_zp[packed_zp_offset];
    float zero_point_val = static_cast<float>((in_col & 0x01) ? (packed_byte >> 4) : (packed_byte & 0x0f));

    int64_t output_offset = expert_scale_offset + static_cast<int64_t>(out_row) * n + out_col;
    T scale_val = transposed_scale[output_offset];
    float result = static_cast<float>(scale_val) * (-zero_point_val + default_zero_point);
    scaled_zero_point[output_offset] = static_cast<T>(result);
  }
}

void LaunchQMoEScaledZP4BitBatched(
    const uint8_t* packed_zp,
    const half* transposed_scale,
    half* scaled_zero_point,
    int experts, int n, int k_blocks,
    float default_zero_point,
    cudaStream_t stream) {
  constexpr int BLOCK_SIZE = 16;
  dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
  dim3 gridDim(
      (n + BLOCK_SIZE - 1) / BLOCK_SIZE,
      (k_blocks + BLOCK_SIZE - 1) / BLOCK_SIZE,
      experts);
  QMoEScaledZP4BitBatchedKernel<half><<<gridDim, blockDim, 0, stream>>>(
      packed_zp, transposed_scale, scaled_zero_point, n, k_blocks, default_zero_point);
}

void LaunchQMoEScaledZP4BitBatched(
    const uint8_t* packed_zp,
    const __nv_bfloat16* transposed_scale,
    __nv_bfloat16* scaled_zero_point,
    int experts, int n, int k_blocks,
    float default_zero_point,
    cudaStream_t stream) {
  constexpr int BLOCK_SIZE = 16;
  dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
  dim3 gridDim(
      (n + BLOCK_SIZE - 1) / BLOCK_SIZE,
      (k_blocks + BLOCK_SIZE - 1) / BLOCK_SIZE,
      experts);
  QMoEScaledZP4BitBatchedKernel<__nv_bfloat16><<<gridDim, blockDim, 0, stream>>>(
      packed_zp, transposed_scale, scaled_zero_point, n, k_blocks, default_zero_point);
}

__global__ void QMoEShiftWeightsKernel(const uint8_t* input, uint8_t* output, int num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = input[idx] ^ 0x80;
  }
}

void LaunchQMoEShiftWeights(
    const uint8_t* input,
    uint8_t* output,
    int num_elements,
    cudaStream_t stream) {
  int block = 256;
  int grid = Compute1DGridSize(num_elements, block);
  QMoEShiftWeightsKernel<<<grid, block, 0, stream>>>(input, output, num_elements);
}

// ====================== Sparse Mixer Kernel ===============================
// Ported from old/moe_kernel.cu

static constexpr int WARP_SIZE = 32;

template <typename T, int TPB, int NUM_EXPERTS>
__launch_bounds__(TPB) __global__
    void sparse_mixer_top2(const T* inputs, float* output, int* indices, int* source_rows, const float jitter_eps) {
  static constexpr int K = 2;

  using cub_kvp = cub::KeyValuePair<int, T>;
  using KVBlockReduce = cub::BlockReduce<cub_kvp, TPB>;

  __shared__ float result_kvp_value[K];
  __shared__ typename KVBlockReduce::TempStorage kvTmpStorage;

  cub_kvp thread_kvp;
  // cub::ArgMax arg_max; // Use default ArgMax

  // Manually define ArgMax functor if not available or to ensure behavior
  struct ArgMax {
    __device__ __forceinline__ cub_kvp operator()(const cub_kvp& a, const cub_kvp& b) const {
      return (b.value > a.value) ? b : a;
    }
  } arg_max;

  int num_rows = gridDim.x;
  const int block_row = blockIdx.x;

  const int thread_row_offset = blockIdx.x * NUM_EXPERTS;

  float factor[K];
  bool logits_mask[K];

#pragma unroll
  for (int k_idx = 0; k_idx < K; ++k_idx) {
    thread_kvp.key = 0;
    thread_kvp.value = T(-FLT_MAX);

    cub_kvp inp_kvp;
#pragma unroll
    for (int expert = threadIdx.x; expert < NUM_EXPERTS; expert += TPB) {
      const int idx = thread_row_offset + expert;
      inp_kvp.key = expert;
      inp_kvp.value = inputs[idx];

      for (int prior_k = 0; prior_k < k_idx; ++prior_k) {
        const int prior_winning_expert = indices[K * block_row + prior_k];

        if (prior_winning_expert == expert) {
          inp_kvp = thread_kvp;
        }
      }

      thread_kvp = arg_max(inp_kvp, thread_kvp);
    }

    const cub_kvp result_kvp = KVBlockReduce(kvTmpStorage).Reduce(thread_kvp, arg_max);
    if (threadIdx.x == 0) {
      const int idx = K * block_row + k_idx;
      result_kvp_value[k_idx] = (float)result_kvp.value;
      indices[idx] = result_kvp.key;
      source_rows[idx] = k_idx * num_rows + block_row;
    }
    __syncthreads();

#pragma unroll
    for (int expert = threadIdx.x; expert < NUM_EXPERTS; expert += TPB) {
      const int idx = thread_row_offset + expert;
      factor[k_idx] = max(abs((float)inputs[idx]), result_kvp_value[k_idx]);
      logits_mask[k_idx] = (result_kvp_value[k_idx] - (float)inputs[idx]) > (2 * jitter_eps * factor[k_idx]);
      if (k_idx == 1 && expert == indices[K * block_row]) {
        logits_mask[1] = true;
      }
    }
  }

#pragma unroll
  for (int k_idx = 0; k_idx < K; ++k_idx) {
    float row_sum(0);

#pragma unroll
    for (int ii = threadIdx.x; ii < NUM_EXPERTS; ii += TPB) {
      const int idx = thread_row_offset + ii;
      row_sum += logits_mask[k_idx] ? 0 : exp((static_cast<float>(inputs[idx]) - result_kvp_value[k_idx]));
    }

#pragma unroll
    for (int mask = NUM_EXPERTS / 2; mask > 0; mask /= 2) {
      row_sum += __shfl_xor_sync(0xFFFFFFFF, row_sum, mask, NUM_EXPERTS);
    }

    const float normalizing_factor = 1.f / row_sum;

    const int idx = K * block_row + k_idx;
    if (threadIdx.x == indices[idx]) {
      const int input_idx = thread_row_offset + threadIdx.x;
      output[idx] = logits_mask[k_idx] ? 0
                                       : exp((static_cast<float>(inputs[input_idx]) - result_kvp_value[k_idx])) *
                                             normalizing_factor;
    }
  }
}

template <typename T>
void LaunchSparseMixerTop2Impl(
    const T* input,
    float* output,
    int* indices,
    int* source_rows,
    int num_rows,
    int num_experts,
    cudaStream_t stream) {
  static constexpr int WARPS_PER_TB = 4;
  static constexpr int TPB = WARP_SIZE * WARPS_PER_TB;
  static constexpr float jitter_eps = 0.01f;

  switch (num_experts) {
    case 8: {
      sparse_mixer_top2<T, TPB, 8><<<num_rows, TPB, 0, stream>>>(input, output, indices, source_rows, jitter_eps);
      break;
    }
    case 16: {
      sparse_mixer_top2<T, TPB, 16><<<num_rows, TPB, 0, stream>>>(input, output, indices, source_rows, jitter_eps);
      break;
    }
    // Replicate logic for other sizes if needed, or fallback/throw
    default: {
      ORT_THROW("Sparse mixer only supports 8 or 16 experts, got ", num_experts);
    }
  }
}

void LaunchSparseMixerTop2(
    const float* input,
    float* output,
    int* indices,
    int* source_rows,
    int num_rows,
    int num_experts,
    cudaStream_t stream) {
  LaunchSparseMixerTop2Impl<float>(input, output, indices, source_rows, num_rows, num_experts, stream);
}

void LaunchSparseMixerTop2(
    const half* input,
    float* output,
    int* indices,
    int* source_rows,
    int num_rows,
    int num_experts,
    cudaStream_t stream) {
  LaunchSparseMixerTop2Impl<half>(input, output, indices, source_rows, num_rows, num_experts, stream);
}

void LaunchSparseMixerTop2(
    const __nv_bfloat16* input,
    float* output,
    int* indices,
    int* source_rows,
    int num_rows,
    int num_experts,
    cudaStream_t stream) {
  LaunchSparseMixerTop2Impl<__nv_bfloat16>(input, output, indices, source_rows, num_rows, num_experts, stream);
}

template <typename T>
__global__ void QMoETranspose2DKernel(const T* input, T* output, int num_elements_per_batch, int rows, int cols) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int batch = blockIdx.z;

  if (col < cols && row < rows) {
    int in_idx = batch * num_elements_per_batch + row * cols + col;
    int out_idx = batch * num_elements_per_batch + col * rows + row;
    output[out_idx] = input[in_idx];
  }
}

void LaunchQMoETranspose2D(
    const float* input,
    float* output,
    int batch_size,
    int rows,
    int cols,
    cudaStream_t stream) {
  dim3 block(32, 32);
  dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y, batch_size);
  QMoETranspose2DKernel<float><<<grid, block, 0, stream>>>(input, output, rows * cols, rows, cols);
}

void LaunchQMoETranspose2D(
    const half* input,
    half* output,
    int batch_size,
    int rows,
    int cols,
    cudaStream_t stream) {
  dim3 block(32, 32);
  dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y, batch_size);
  QMoETranspose2DKernel<half><<<grid, block, 0, stream>>>(input, output, rows * cols, rows, cols);
}

void LaunchQMoETranspose2D(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    int batch_size,
    int rows,
    int cols,
    cudaStream_t stream) {
  dim3 block(32, 32);
  dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y, batch_size);
  QMoETranspose2DKernel<__nv_bfloat16><<<grid, block, 0, stream>>>(input, output, rows * cols, rows, cols);
}

void LaunchQMoETranspose2D(
    const uint8_t* input,
    uint8_t* output,
    int batch_size,
    int rows,
    int cols,
    cudaStream_t stream) {
  dim3 block(32, 32);
  dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y, batch_size);
  QMoETranspose2DKernel<uint8_t><<<grid, block, 0, stream>>>(input, output, rows * cols, rows, cols);
}

__device__ __forceinline__ int64_t QMoEBlockScaleInterleaveOffset(
    int batch, int row, int col, int rows_padded, int cols_padded) {
  int64_t num_k_tiles = (cols_padded + 3) / 4;
  int64_t m_tile_idx = row / 128;
  int64_t k_tile_idx = col / 4;
  int64_t tile_offset = ((m_tile_idx * num_k_tiles) + k_tile_idx) * 512;
  int64_t intra_tile_offset = (row % 32) * 16 + ((row % 128) / 32) * 4 + (col % 4);
  int64_t batch_stride = ((rows_padded + 127) / 128) * num_k_tiles * 512;
  return static_cast<int64_t>(batch) * batch_stride + tile_offset + intra_tile_offset;
}

__global__ void QMoEBlockScaleInterleaveKernel(
    const uint8_t* input,
    uint8_t* output,
    int batch_size,
    int rows,
    int cols,
    int rows_padded,
    int cols_padded) {
  for (int row = blockIdx.x; row < rows_padded; row += gridDim.x) {
    for (int batch = 0; batch < batch_size; ++batch) {
      for (int col = threadIdx.x; col < cols_padded; col += blockDim.x) {
        uint8_t scale = 0;
        if (row < rows && col < cols) {
          scale = input[static_cast<int64_t>(batch) * rows * cols + row * cols + col];
        }
        output[QMoEBlockScaleInterleaveOffset(batch, row, col, rows_padded, cols_padded)] = scale;
      }
    }
  }
}

void LaunchQMoEBlockScaleInterleave(
    const uint8_t* input,
    uint8_t* output,
    int batch_size,
    int rows,
    int cols,
    int rows_padded,
    int cols_padded,
    int multi_processor_count,
    cudaStream_t stream) {
  dim3 block(std::min(cols_padded, 1024));
  int num_blocks_per_sm = std::max(1, 4096 / static_cast<int>(block.x));
  dim3 grid(std::min(rows_padded, multi_processor_count * num_blocks_per_sm));
  QMoEBlockScaleInterleaveKernel<<<grid, block, 0, stream>>>(
      input, output, batch_size, rows, cols, rows_padded, cols_padded);
}

// E2M1 has only 8 magnitudes (0, 0.5, 1, 1.5, 2, 3, 4, 6), so the obvious implementation is a
// table lookup -- but a runtime-indexed local table compiles to a constant-bank load that the
// hardware replays once per distinct address in a warp, and neighbouring weights rarely share a
// code. Assembling the float bits directly keeps it branch-free and in registers:
//   e != 0: value = 2^(e-1) * (1 + m/2)  -> biased exponent 126 + e, mantissa MSB m
//   e == 0: value = m ? 0.5 : 0          -> biased exponent 126 with zero mantissa, or all zero
__device__ __forceinline__ float DecodeFp4E2M1(uint8_t code) {
  const uint32_t e = (code >> 1) & 0x3u;
  const uint32_t m = code & 0x1u;
  const uint32_t sign = static_cast<uint32_t>(code & 0x8u) << 28;
  const uint32_t normal = ((126u + e) << 23) | (m << 22);
  const uint32_t subnormal = m ? (126u << 23) : 0u;
  return __uint_as_float(sign | (e ? normal : subnormal));
}

__device__ __forceinline__ float DecodeUE8M0(uint8_t code) {
  // MX spec: code 0 is 2^-127 and 255 is NaN.
  return code == 255 ? __uint_as_float(0x7fc00000u) : exp2f(static_cast<int>(code) - 127);
}

template <bool NativeDecode = false>
__device__ __forceinline__ float DecodeFloat8E4M3FN(uint8_t code) {
#if defined(ORT_CUDA_TYPE_HELPER_HAS_FP8) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (NativeDecode) {
    return e4m3_to_float(code);
  }
#endif
  // ONNX float8e4m3fn has no infinities. The only NaN payloads are 0x7F/0xFF;
  // finite values, including the max finite code 0x7E, use the normal E4M3 formula.
  const int sign = code & 0x80;
  const int exponent = (code >> 3) & 0x0F;
  const int mantissa = code & 0x07;

  if ((code & 0x7F) == 0) {
    return sign ? -0.0f : 0.0f;
  }
  if (exponent == 0x0F && mantissa == 0x07) {
    return __int_as_float(0x7fffffff);
  }

  float value = 0.0f;
  if (exponent == 0) {
    value = ldexpf(static_cast<float>(mantissa), -9);
  } else {
    value = ldexpf(1.0f + static_cast<float>(mantissa) * 0.125f, exponent - 7);
  }
  return sign ? -value : value;
}

// Tile shape for QMoEDequantizeFp4WeightsVecKernel. kTileN = 64 rows is exactly 32 packed bytes,
// so a block consumes every sector of the packed weights it touches; kTileK / kVecK = 8 threads
// per row make each store 128 contiguous bytes. Block is (8, 64) = 512 threads.
constexpr int kQMoEDequantizeFp4VecK = 8;
constexpr int kQMoEDequantizeFp4TileN = 64;
constexpr int kQMoEDequantizeFp4TileK = 64;

// Coalescing-optimized FP4 / NVFP4 weight dequantization.
//
// The scalar kernels below map one thread to one output element with the k index varying
// fastest. The packed weights are stored [E, K, N/2] (n-packed) while the output is [E, N, K],
// so that mapping makes consecutive lanes read packed bytes ``packed_n`` apart -- a separate
// 32-byte sector per lane for half a byte of payload, plus a 64-bit div/mod per element. On the
// 40-layer NVFP4 MoE prefill it ran at ~5% of HBM peak (3.8 ms per launch, 307 ms per forward).
//
// This kernel tiles the output: a block covers ``kTileN`` consecutive rows x ``kTileK``
// consecutive k, with threadIdx.x selecting the k group and threadIdx.y the row. Each thread
// emits ``kVecK`` = 8 values (one 16-byte uint4).
//
// The mapping matters more than the vector width. Nsight Compute on an earlier revision that gave
// each thread 16 (then 32) consecutive k of a *single* row reported ~95% of ``Max Bandwidth`` at
// only ~26% DRAM throughput: the kernel was bound by memory *requests*, not by DRAM. With one row
// per lane a warp's 32 stores land ``k * sizeof(T)`` bytes apart, so every lane needs its own
// 32-byte sector and widening the per-lane store leaves requests-per-byte unchanged (measured: no
// improvement from 16 -> 32 values per thread).
//
// Here threadIdx.x spans kTileK / kVecK = 8 lanes of the same row, so each group of 8 lanes issues
// one 128-byte contiguous store and a warp covers 4 rows in 4 requests instead of 32. The packed
// reads stay efficient because kTileN = 64 rows is exactly 32 packed bytes, so the block consumes
// every sector it touches:
//   * stores: 128 contiguous bytes per 8 lanes, 100% of each sector used;
//   * reads: one 32-byte sector per (expert, k) fully consumed by the block's 64 rows;
//   * the block-scale byte and the per-expert global scale are read once per kVecK values;
//   * the index decomposition is pure grid arithmetic, so there is no integer division.
//
// ``kE4M3Scale`` selects the NVFP4 scale codec (Float8E4M3FN, block 16) over the MXFP4 one
// (Float8E8M0, block 32); ``kBlockSize`` is the matching scale block size. kVecK divides both, so
// each thread's values always share one block scale.
template <typename T, int kBlockSize, bool kE4M3Scale>
__global__ void QMoEDequantizeFp4WeightsVecKernel(
    const uint8_t* __restrict__ packed_weights,
    const uint8_t* __restrict__ block_scales,
    const float* __restrict__ global_scales,
    T* __restrict__ output,
    int n,
    int k) {
  constexpr int kVecK = kQMoEDequantizeFp4VecK;
  const int row = static_cast<int>(blockIdx.x) * kQMoEDequantizeFp4TileN + static_cast<int>(threadIdx.y);
  if (row >= n) {
    return;
  }
  const int k_base = static_cast<int>(blockIdx.y) * kQMoEDequantizeFp4TileK +
                     static_cast<int>(threadIdx.x) * kVecK;
  const int expert = static_cast<int>(blockIdx.z);

  const int packed_n = n >> 1;
  const int shift = (row & 1) ? 4 : 0;
  const int64_t weight_base = (static_cast<int64_t>(expert) * k + k_base) * packed_n + (row >> 1);

  const int scale_k = k / kBlockSize;
  const uint8_t scale_code = block_scales[(static_cast<int64_t>(expert) * n + row) * scale_k + k_base / kBlockSize];
  const float scale = (kE4M3Scale ? DecodeFloat8E4M3FN(scale_code) : DecodeUE8M0(scale_code)) * global_scales[expert];

  // uint4 storage keeps the staging buffer 16-byte aligned for the vector store below.
  uint4 staged[kVecK * sizeof(T) / sizeof(uint4)];
  T* values = reinterpret_cast<T*>(staged);
#pragma unroll
  for (int j = 0; j < kVecK; ++j) {
    const uint8_t packed = packed_weights[weight_base + static_cast<int64_t>(j) * packed_n];
    values[j] = static_cast<T>(DecodeFp4E2M1(static_cast<uint8_t>((packed >> shift) & 0x0F)) * scale);
  }

  uint4* dst = reinterpret_cast<uint4*>(output + (static_cast<int64_t>(expert) * n + row) * k + k_base);
#pragma unroll
  for (int v = 0; v < static_cast<int>(kVecK * sizeof(T) / sizeof(uint4)); ++v) {
    dst[v] = staged[v];
  }
}

// The vectorized kernel needs an even n (nibble packing), a k that is a whole number of tiles, and
// a scale block that is a multiple of the per-thread vector so every thread's values share one
// block scale. The expert and k-tile counts also have to fit gridDim.z / gridDim.y (65535). Every
// shape produced by the QMoE quantizers satisfies this; the scalar kernels stay as the fallback
// for anything else.
template <int kBlockSize>
inline bool QMoEDequantizeFp4VecApplies(int num_experts, int n, int k) {
  return (n % 2) == 0 && (k % kQMoEDequantizeFp4TileK) == 0 && (k % kBlockSize) == 0 &&
         (kBlockSize % kQMoEDequantizeFp4VecK) == 0 &&
         (k / kQMoEDequantizeFp4TileK) <= 65535 && num_experts <= 65535;
}

template <typename T>
__global__ void QMoEDequantizeFp4WeightsKernel(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    T* output,
    int num_experts,
    int n,
    int k) {
  int64_t total = static_cast<int64_t>(num_experts) * n * k;
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }

  int64_t expert_stride = static_cast<int64_t>(n) * k;
  int expert = static_cast<int>(index / expert_stride);
  int64_t offset = index - static_cast<int64_t>(expert) * expert_stride;
  int row = static_cast<int>(offset / k);
  int col = static_cast<int>(offset - static_cast<int64_t>(row) * k);

  int packed_n = n / 2;
  uint8_t packed = packed_weights[(static_cast<int64_t>(expert) * k + col) * packed_n + row / 2];
  uint8_t fp4_code = (row & 1) == 0 ? (packed & 0x0F) : (packed >> 4);

  int scale_k = k / 32;
  uint8_t scale_code = block_scales[(static_cast<int64_t>(expert) * n + row) * scale_k + col / 32];
  float value = DecodeFp4E2M1(fp4_code) * DecodeUE8M0(scale_code) * global_scales[expert];
  output[index] = static_cast<T>(value);
}

template <typename T>
void LaunchQMoEDequantizeFp4WeightsImpl(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    T* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream) {
  constexpr int block = 256;
  if (QMoEDequantizeFp4VecApplies<32>(num_experts, n, k)) {
    const dim3 tile_block(kQMoEDequantizeFp4TileK / kQMoEDequantizeFp4VecK, kQMoEDequantizeFp4TileN);
    const dim3 tile_grid((n + kQMoEDequantizeFp4TileN - 1) / kQMoEDequantizeFp4TileN,
                         k / kQMoEDequantizeFp4TileK, num_experts);
    QMoEDequantizeFp4WeightsVecKernel<T, 32, false><<<tile_grid, tile_block, 0, stream>>>(
        packed_weights, block_scales, global_scales, output, n, k);
    CUDA_CALL_THROW(cudaGetLastError());
    return;
  }
  int64_t total = static_cast<int64_t>(num_experts) * n * k;
  int grid = onnxruntime::narrow<int>((total + block - 1) / block);
  QMoEDequantizeFp4WeightsKernel<<<grid, block, 0, stream>>>(
      packed_weights, block_scales, global_scales, output, num_experts, n, k);
  CUDA_CALL_THROW(cudaGetLastError());
}

void LaunchQMoEDequantizeFp4Weights(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    half* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream) {
  LaunchQMoEDequantizeFp4WeightsImpl(packed_weights, block_scales, global_scales, output, num_experts, n, k, stream);
}

void LaunchQMoEDequantizeFp4Weights(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    __nv_bfloat16* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream) {
  LaunchQMoEDequantizeFp4WeightsImpl(packed_weights, block_scales, global_scales, output, num_experts, n, k, stream);
}

// ---------------------------------------------------------------------------
// MXFP4 -> FP8 (e4m3) weight conversion for the QMoE DeepGEMM path.
//
// The FP8 GEMM scales B by one fp32 factor per [128 N, 128 K] block. Factoring the arbitrary
// per-expert global scale out of the FP8 value and rounding the remaining block scale to a
// *power of two* makes the conversion bit-exact: an E2M1 code carries at most two significant
// bits, e4m3 carries four, and a power-of-two scale only shifts exponents. The conventional
// amax/448 scale would give every weight a full mantissa before rounding it to three bits
// (measured 4.76% max relative error).
//
// Losslessness still needs the quantized magnitudes to stay inside e4m3's range, i.e. the
// per-block spread of the MXFP4 group exponents must be at most 14. It is 6 for this model, but
// the second pass verifies the round trip element-by-element rather than assuming it.
// ---------------------------------------------------------------------------
constexpr int kQMoEFp8BlockN = 128;
constexpr int kQMoEFp8BlockK = 128;
constexpr int kQMoEFp8ScaleThreads = 256;
constexpr int kQMoEFp8VecK = 16;
constexpr int kQMoEFp8TileN = 64;
constexpr int kQMoEFp8TileK = 128;
constexpr float kQMoEFp8Max = 448.0f;

// One CUDA block per [128 N, 128 K] weight block, emitting sfb[expert][n / 128][k / 128].
__global__ void QMoEFp4ToFp8BlockScaleKernel(
    const uint8_t* __restrict__ packed_weights,
    const uint8_t* __restrict__ block_scales,
    const float* __restrict__ global_scales,
    float* __restrict__ output_scales,
    int n,
    int k) {
  using BlockReduce = cub::BlockReduce<float, kQMoEFp8ScaleThreads>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int n_block = static_cast<int>(blockIdx.x);
  const int k_block = static_cast<int>(blockIdx.y);
  const int expert = static_cast<int>(blockIdx.z);
  const int packed_n = n >> 1;
  const int scale_k = k >> 5;  // MXFP4 group size is 32
  constexpr int kHalfRows = kQMoEFp8BlockN / 2;

  float local_max = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < kQMoEFp8BlockK * kHalfRows; i += kQMoEFp8ScaleThreads) {
    const int col = k_block * kQMoEFp8BlockK + i / kHalfRows;
    const int half = i % kHalfRows;
    const uint8_t packed = packed_weights[(static_cast<int64_t>(expert) * k + col) * packed_n +
                                          n_block * kHalfRows + half];
    const int row = n_block * kQMoEFp8BlockN + 2 * half;
    const int64_t scale_base = (static_cast<int64_t>(expert) * n + row) * scale_k + (col >> 5);
    const float even = DecodeFp4E2M1(static_cast<uint8_t>(packed & 0x0F)) * DecodeUE8M0(block_scales[scale_base]);
    const float odd = DecodeFp4E2M1(static_cast<uint8_t>(packed >> 4)) * DecodeUE8M0(block_scales[scale_base + scale_k]);
    local_max = fmaxf(local_max, fmaxf(fabsf(even), fabsf(odd)));
  }
  const float amax = BlockReduceMax<BlockReduce>(local_max, temp_storage);

  if (threadIdx.x == 0) {
    // Preserve the arbitrary fp32 global scale and round only the MXFP4 exponent component.
    // frexpf gives amax/448 = m * 2^e with m in [0.5, 1).
    float scale = 1.0f;
    const float global_scale = fabsf(global_scales[expert]);
    if (amax > 0.0f && global_scale > 0.0f) {
      int exponent = 0;
      const float mantissa = frexpf(amax * (1.0f / kQMoEFp8Max), &exponent);
      exponent -= mantissa == 0.5f;
      scale = ldexpf(global_scale, exponent);
    }
    output_scales[(static_cast<int64_t>(expert) * (n / kQMoEFp8BlockN) + n_block) * (k / kQMoEFp8BlockK) + k_block] =
        scale;
  }
}

// Second pass: quantize with the power-of-two block scale from above. Tiling matches
// QMoEDequantizeFp4WeightsVecKernel (8 lanes of one row, 16 bytes each = one 128-byte store).
__global__ void QMoEFp4ToFp8WeightsKernel(
    const uint8_t* __restrict__ packed_weights,
    const uint8_t* __restrict__ block_scales,
    const float* __restrict__ global_scales,
    const float* __restrict__ output_scales,
    uint8_t* __restrict__ output,
    int* __restrict__ inexact,
    int n,
    int k) {
  const int row = static_cast<int>(blockIdx.x) * kQMoEFp8TileN + static_cast<int>(threadIdx.y);
  if (row >= n) {
    return;
  }
  const int k_base = static_cast<int>(blockIdx.y) * kQMoEFp8TileK + static_cast<int>(threadIdx.x) * kQMoEFp8VecK;
  const int expert = static_cast<int>(blockIdx.z);

  const int packed_n = n >> 1;
  const int shift = (row & 1) ? 4 : 0;
  const int64_t weight_base = (static_cast<int64_t>(expert) * k + k_base) * packed_n + (row >> 1);

  const int scale_k = k >> 5;
  const float group_scale =
      DecodeUE8M0(block_scales[(static_cast<int64_t>(expert) * n + row) * scale_k + (k_base >> 5)]);
  const float block_scale =
      output_scales[(static_cast<int64_t>(expert) * (n / kQMoEFp8BlockN) + row / kQMoEFp8BlockN) *
                        (k / kQMoEFp8BlockK) +
                    k_base / kQMoEFp8BlockK];
  const float scaled_global = global_scales[expert] / block_scale;

  union {
    uint4 vec;
    uint8_t bytes[kQMoEFp8VecK];
  } staged;
  bool exact = true;
#pragma unroll
  for (int j = 0; j < kQMoEFp8VecK; ++j) {
    const uint8_t packed = packed_weights[weight_base + static_cast<int64_t>(j) * packed_n];
    const float fp4_value = DecodeFp4E2M1(static_cast<uint8_t>((packed >> shift) & 0x0F));
    const float value = fp4_value * group_scale * global_scales[expert];
    const __nv_fp8_e4m3 quantized(fp4_value * group_scale * scaled_global);
    staged.bytes[j] = quantized.__x;
    exact = exact && (static_cast<float>(quantized) * block_scale == value);
  }
  *reinterpret_cast<uint4*>(output + (static_cast<int64_t>(expert) * n + row) * k + k_base) = staged.vec;
  if (!exact) {
    *inexact = 1;
  }
}

void LaunchQMoEQuantizeFp4WeightsToFp8(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    uint8_t* output,
    float* output_scales,
    int* inexact_flag,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream) {
  ORT_ENFORCE(n % kQMoEFp8BlockN == 0 && k % kQMoEFp8BlockK == 0 && (n % kQMoEFp8TileN) == 0,
              "QMoE MXFP4->FP8 conversion requires n a multiple of ", kQMoEFp8BlockN,
              " and k a multiple of ", kQMoEFp8BlockK, ", got n=", n, " k=", k);
  static_assert(kQMoEFp8VecK * sizeof(uint8_t) == sizeof(uint4), "vector store must be 16 bytes");
  // 32 is the MXFP4 group size; a thread's kQMoEFp8VecK values must share one group scale.
  static_assert(32 % kQMoEFp8VecK == 0);
  static_assert(kQMoEFp8TileK % kQMoEFp8VecK == 0);

  const dim3 scale_grid(n / kQMoEFp8BlockN, k / kQMoEFp8BlockK, num_experts);
  QMoEFp4ToFp8BlockScaleKernel<<<scale_grid, kQMoEFp8ScaleThreads, 0, stream>>>(
      packed_weights, block_scales, global_scales, output_scales, n, k);
  CUDA_CALL_THROW(cudaGetLastError());

  const dim3 grid(n / kQMoEFp8TileN, k / kQMoEFp8TileK, num_experts);
  const dim3 block(kQMoEFp8TileK / kQMoEFp8VecK, kQMoEFp8TileN);
  QMoEFp4ToFp8WeightsKernel<<<grid, block, 0, stream>>>(
      packed_weights, block_scales, global_scales, output_scales, output, inexact_flag, n, k);
  CUDA_CALL_THROW(cudaGetLastError());
}

template <typename T>
__global__ void QMoECombineFp4ScalesForGemvKernel(
    const uint8_t* block_scales,
    const float* global_scales,
    T* output,
    int experts,
    int n,
    int k_blocks) {
  int64_t total = static_cast<int64_t>(experts) * n * k_blocks;
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }

  int64_t expert_stride = static_cast<int64_t>(n) * k_blocks;
  int expert = static_cast<int>(index / expert_stride);
  int64_t offset = index - static_cast<int64_t>(expert) * expert_stride;
  int row = static_cast<int>(offset / k_blocks);
  int k_block = static_cast<int>(offset - static_cast<int64_t>(row) * k_blocks);

  int64_t output_index = (static_cast<int64_t>(expert) * k_blocks + k_block) * n + row;
  float scale = DecodeUE8M0(block_scales[index]) * global_scales[expert];
  output[output_index] = static_cast<T>(scale);
}

template <typename T>
void LaunchQMoECombineFp4ScalesForGemvImpl(
    const uint8_t* block_scales,
    const float* global_scales,
    T* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(experts) * n * k_blocks;
  constexpr int block = 256;
  int grid = onnxruntime::narrow<int>((total + block - 1) / block);
  QMoECombineFp4ScalesForGemvKernel<<<grid, block, 0, stream>>>(
      block_scales, global_scales, output, experts, n, k_blocks);
  CUDA_CALL_THROW(cudaGetLastError());
}

void LaunchQMoECombineFp4ScalesForGemv(
    const uint8_t* block_scales,
    const float* global_scales,
    half* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream) {
  LaunchQMoECombineFp4ScalesForGemvImpl(block_scales, global_scales, output, experts, n, k_blocks, stream);
}

void LaunchQMoECombineFp4ScalesForGemv(
    const uint8_t* block_scales,
    const float* global_scales,
    __nv_bfloat16* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream) {
  LaunchQMoECombineFp4ScalesForGemvImpl(block_scales, global_scales, output, experts, n, k_blocks, stream);
}

__global__ void QMoEPackFp4ScalesForTmaWsKernel(
    const uint8_t* input,
    uint8_t* output,
    int n,
    int k_blocks,
    int k_blocks_padded,
    int packed_scales_per_k_tile,
    int64_t total) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }

  int inner = static_cast<int>(index % packed_scales_per_k_tile);
  int row = static_cast<int>((index / packed_scales_per_k_tile) % n);
  int64_t packed_k_tile = (index / packed_scales_per_k_tile) / n;
  int packed_k_tiles = k_blocks_padded / packed_scales_per_k_tile;
  int expert = static_cast<int>(packed_k_tile / packed_k_tiles);
  int tile = static_cast<int>(packed_k_tile - static_cast<int64_t>(expert) * packed_k_tiles);
  int k_block = tile * packed_scales_per_k_tile + inner;

  // Tail k-blocks added by padding k_blocks up to a multiple of packed_scales_per_k_tile are
  // zero-filled. They are only read by the GEMM's last partial CTA-K-tile, where the matching
  // A/B K elements are TMA-zeroed, so their scale value does not affect the result.
  output[index] = (k_block < k_blocks)
                      ? input[(static_cast<int64_t>(expert) * n + row) * k_blocks + k_block]
                      : static_cast<uint8_t>(0);
}

void LaunchQMoEPackFp4ScalesForTmaWs(
    const uint8_t* input,
    uint8_t* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream) {
  constexpr int kPackedScalesPerKTile = 8;
  // Pad k_blocks up to a multiple of the packed K-tile so the GEMM's last (possibly partial)
  // CTA-K-tile can read a full packed scale group. The caller must allocate the output buffer
  // for the padded k-block count (experts * n * k_blocks_padded bytes).
  const int k_blocks_padded =
      ((k_blocks + kPackedScalesPerKTile - 1) / kPackedScalesPerKTile) * kPackedScalesPerKTile;
  int64_t total = static_cast<int64_t>(experts) * n * k_blocks_padded;
  if (total <= 0) {
    return;
  }
  constexpr int block = 256;
  int grid = onnxruntime::narrow<int>((total + block - 1) / block);
  QMoEPackFp4ScalesForTmaWsKernel<<<grid, block, 0, stream>>>(
      input, output, n, k_blocks, k_blocks_padded, kPackedScalesPerKTile, total);
  CUDA_CALL_THROW(cudaGetLastError());
}

__global__ void QMoEMarkActiveExpertsKernel(
    const int* expert_indices, int* expert_to_compact, int64_t num_routes) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < num_routes) {
    atomicExch(expert_to_compact + expert_indices[index], 0);
  }
}

__global__ void QMoECompactExpertMapKernel(
    int* expert_to_compact, int* compact_to_expert, int num_experts, int expert_capacity, int pass_offset) {
  // Expert counts are small; a serial prefix preserves ascending expert order deterministically.
  int active_index = 0;
  int slot = 0;
  for (int expert = 0; expert < num_experts; ++expert) {
    if (expert_to_compact[expert] == 0) {
      if (active_index >= pass_offset && slot < expert_capacity) {
        expert_to_compact[expert] = slot;
        compact_to_expert[slot++] = expert;
      } else {
        expert_to_compact[expert] = -1;
      }
      ++active_index;
    }
  }
  for (; slot < expert_capacity; ++slot) {
    compact_to_expert[slot] = -1;
  }
}

__global__ void QMoERemapExpertsKernel(
    const int* expert_indices, int* compact_indices, const int* expert_to_compact, int64_t num_routes) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < num_routes) {
    compact_indices[index] = expert_to_compact[expert_indices[index]];
  }
}

void LaunchQMoECompactExperts(
    const int* expert_indices,
    int* compact_indices,
    int* expert_to_compact,
    int* compact_to_expert,
    int num_experts,
    int expert_capacity,
    int64_t num_routes,
    cudaStream_t stream,
    int pass_offset,
    bool partial_pass) {
  ORT_ENFORCE(num_experts > 0 && num_routes > 0 && expert_capacity > 0 && expert_capacity <= num_experts,
              "Invalid QMoE compact expert capacity.");
  if (partial_pass) {
    // One pass of a multi-pass launch: only the active experts [pass_offset, pass_offset + expert_capacity) are
    // mapped, so the capacity may be smaller than the number of routed experts.
    ORT_ENFORCE(pass_offset >= 0 && pass_offset < num_experts, "Invalid QMoE compact expert pass offset.");
  } else {
    // A single pass must hold every routed expert; otherwise the excess experts map to -1 and their routes are dropped.
    ORT_ENFORCE(pass_offset == 0, "QMoE compact expert pass offset requires a partial pass.");
    ORT_ENFORCE(expert_capacity >= std::min<int64_t>(num_experts, num_routes),
                "QMoE compact expert capacity cannot hold every routed expert.");
  }
  CUDA_CALL_THROW(cudaMemsetAsync(expert_to_compact, 0xff, static_cast<size_t>(num_experts) * sizeof(int), stream));
  constexpr int block = 256;
  const int grid = onnxruntime::narrow<int>((num_routes - 1) / block + 1);
  QMoEMarkActiveExpertsKernel<<<grid, block, 0, stream>>>(expert_indices, expert_to_compact, num_routes);
  CUDA_CALL_THROW(cudaGetLastError());
  QMoECompactExpertMapKernel<<<1, 1, 0, stream>>>(expert_to_compact, compact_to_expert, num_experts, expert_capacity, pass_offset);
  CUDA_CALL_THROW(cudaGetLastError());
  QMoERemapExpertsKernel<<<grid, block, 0, stream>>>(expert_indices, compact_indices, expert_to_compact, num_routes);
  CUDA_CALL_THROW(cudaGetLastError());
}

template <typename T, bool NativeDecode = false>
__device__ __forceinline__ T QMoEFp8Weight(const QMoEFp8ProjectionParams& params, int expert, int row, int col) {
  const uint8_t* weights = params.weights;
  const void* scales = params.scales;
  int scale_type = params.scale_type;
  int source_n = params.n;
  if (params.up_weights) {
    if (row % 2) {
      weights = params.up_weights;
      scales = params.up_scales;
      scale_type = params.up_scale_type;
    }
    source_n /= 2;
    row /= 2;
  } else if (params.fusion == 2) {
    row = row / 2 + (row % 2) * (source_n / 2);
  }
  const int scale_n = (source_n + params.block_size - 1) / params.block_size;
  const int scale_k = (params.k + params.block_size - 1) / params.block_size;
  const int64_t scale_index = (static_cast<int64_t>(expert) * scale_n + row / params.block_size) * scale_k +
                              col / params.block_size;
  const int64_t weight_index = (static_cast<int64_t>(expert) * source_n + row) * params.k + col;
  const float scale = scale_type == 0   ? static_cast<const float*>(scales)[scale_index]
                      : scale_type == 1 ? __half2float(static_cast<const half*>(scales)[scale_index])
                                        : __bfloat162float(static_cast<const __nv_bfloat16*>(scales)[scale_index]);
  return static_cast<T>(DecodeFloat8E4M3FN<NativeDecode>(weights[weight_index]) * scale);
}

template <typename T, bool NativeDecode = false, typename OutputT = T>
__global__ void QMoEFp8GemvKernel(QMoEFp8ProjectionParams params, const T* input, OutputT* output) {
  const int row = static_cast<int>(blockIdx.y);
  const int expert = params.experts[row];
  const int output_col = static_cast<int>(blockIdx.x) * 4 + threadIdx.x / 32;
  if (output_col >= params.n) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const int input_row = params.row_to_unpermuted ? params.row_to_unpermuted[row] % params.num_rows : row;
  const T* in_row = input + static_cast<int64_t>(input_row) * params.k;

  if (params.up_weights == nullptr && params.block_size > 0 && (params.block_size & 7) == 0 &&
      (params.k & 7) == 0) {
    const int source_n = params.n;
    const int phys_row = (params.fusion == 2)
                             ? (output_col / 2 + (output_col % 2) * (source_n / 2))
                             : output_col;
    const int scale_n = (source_n + params.block_size - 1) / params.block_size;
    const int scale_k = (params.k + params.block_size - 1) / params.block_size;
    const int64_t scale_row_base =
        (static_cast<int64_t>(expert) * scale_n + phys_row / params.block_size) * scale_k;
    const uint8_t* w_row =
        params.weights + (static_cast<int64_t>(expert) * source_n + phys_row) * params.k;

    float sum = 0.0f;
    for (int col = lane * 8; col < params.k; col += 32 * 8) {
      const int64_t s_idx = scale_row_base + col / params.block_size;
      const float scale =
          params.scale_type == 0   ? static_cast<const float*>(params.scales)[s_idx]
          : params.scale_type == 1 ? __half2float(static_cast<const half*>(params.scales)[s_idx])
                                   : __bfloat162float(static_cast<const __nv_bfloat16*>(params.scales)[s_idx]);
      const uint4 a_raw = *reinterpret_cast<const uint4*>(in_row + col);
      const T* a_vec = reinterpret_cast<const T*>(&a_raw);
      const uint2 w_raw = *reinterpret_cast<const uint2*>(w_row + col);
      const uint8_t* w_vec = reinterpret_cast<const uint8_t*>(&w_raw);
      float chunk_dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        chunk_dot = fmaf(static_cast<float>(a_vec[i]),
                         DecodeFloat8E4M3FN<NativeDecode>(w_vec[i]), chunk_dot);
      }
      sum = fmaf(chunk_dot, scale, sum);
    }
    sum = WarpReduceSum(sum);
    if (lane == 0) {
      output[static_cast<int64_t>(row) * params.n + output_col] = static_cast<OutputT>(sum);
    }
    return;
  }

  float sum = 0.0f;
  for (int col = lane; col < params.k; col += 32) {
    sum = fmaf(static_cast<float>(in_row[col]),
               static_cast<float>(QMoEFp8Weight<T, NativeDecode>(params, expert, output_col, col)), sum);
  }
  sum = WarpReduceSum(sum);
  if (lane == 0) {
    output[static_cast<int64_t>(row) * params.n + output_col] = static_cast<OutputT>(sum);
  }
}

bool QMoEFp8GemvSupportsNativeDecode() {
#if defined(ORT_CUDA_TYPE_HELPER_HAS_FP8)
  cudaFuncAttributes attributes{};
  CUDA_CALL_THROW(cudaFuncGetAttributes(&attributes, QMoEFp8GemvKernel<half, true>));
  return attributes.binaryVersion >= 90 && attributes.ptxVersion >= 90;
#else
  return false;
#endif
}

bool QMoEFp8GemvKernelUsesNativeDecode(const void* kernel) {
  return kernel == reinterpret_cast<const void*>(QMoEFp8GemvKernel<half, true>) ||
         kernel == reinterpret_cast<const void*>(QMoEFp8GemvKernel<__nv_bfloat16, true>) ||
         kernel == reinterpret_cast<const void*>(QMoEFp8GemvKernel<half, true, float>) ||
         kernel == reinterpret_cast<const void*>(QMoEFp8GemvKernel<__nv_bfloat16, true, float>);
}

__global__ void QMoEFp8ExpertTilesKernel(const int64_t* expert_offsets, int* tile_offsets, int num_experts) {
  int tiles = 0;
  tile_offsets[0] = 0;
  for (int expert = 0; expert < num_experts; ++expert) {
    tiles += static_cast<int>((expert_offsets[expert + 1] - expert_offsets[expert] + 15) / 16);
    tile_offsets[expert + 1] = tiles;
  }
}

void LaunchQMoEFp8ExpertTiles(const int64_t* expert_offsets, int* tile_offsets,
                              int num_experts, cudaStream_t stream) {
  QMoEFp8ExpertTilesKernel<<<1, 1, 0, stream>>>(expert_offsets, tile_offsets, num_experts);
  CUDA_CALL_THROW(cudaGetLastError());
}

__global__ void QMoERemapExpertRangeKernel(
    const int* __restrict__ expert_indices,
    int* __restrict__ compact_indices,
    int64_t num_routes,
    int pass_start,
    int expert_capacity) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < num_routes) {
    const int e = expert_indices[index];
    compact_indices[index] = (e >= pass_start && e < pass_start + expert_capacity) ? (e - pass_start) : -1;
  }
}

__global__ void QMoEAccumulateExpertHistogramKernel(
    const int* __restrict__ expert_indices,
    int64_t num_routes,
    int num_experts,
    int* __restrict__ global_hist) {
  __shared__ int smem_hist[1024];
  const int capped = num_experts <= 1024 ? num_experts : 1024;
  for (int i = threadIdx.x; i < capped; i += blockDim.x) {
    smem_hist[i] = 0;
  }
  __syncthreads();
  for (int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       r < num_routes;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int e = expert_indices[r];
    if (e >= 0 && e < capped) {
      atomicAdd(&smem_hist[e], 1);
    } else if (e >= capped && e < num_experts) {
      // The block-local histogram covers only the first `capped` experts; larger expert banks count the tail directly.
      atomicAdd(&global_hist[e], 1);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < capped; i += blockDim.x) {
    const int c = smem_hist[i];
    if (c > 0) {
      atomicAdd(&global_hist[i], c);
    }
  }
}

void LaunchQMoEMarkActiveExperts(
    const int* expert_indices,
    int* expert_active_mask,
    int num_experts,
    int64_t num_routes,
    cudaStream_t stream) {
  if (num_experts <= 0 || num_routes <= 0) return;
  CUDA_CALL_THROW(cudaMemsetAsync(expert_active_mask, 0xff, static_cast<size_t>(num_experts) * sizeof(int), stream));
  constexpr int block = 256;
  const int grid = onnxruntime::narrow<int>((num_routes - 1) / block + 1);
  QMoEMarkActiveExpertsKernel<<<grid, block, 0, stream>>>(expert_indices, expert_active_mask, num_routes);
  CUDA_CALL_THROW(cudaGetLastError());
}

void LaunchQMoERemapExpertRange(
    const int* expert_indices,
    int* compact_indices,
    int64_t num_routes,
    int pass_start,
    int expert_capacity,
    cudaStream_t stream) {
  if (num_routes <= 0) return;
  constexpr int block = 256;
  const int grid = onnxruntime::narrow<int>((num_routes - 1) / block + 1);
  QMoERemapExpertRangeKernel<<<grid, block, 0, stream>>>(
      expert_indices, compact_indices, num_routes, pass_start, expert_capacity);
  CUDA_CALL_THROW(cudaGetLastError());
}

void LaunchQMoEAccumulateExpertHistogram(
    const int* expert_indices,
    int64_t num_routes,
    int num_experts,
    int* global_hist,
    cudaStream_t stream) {
  if (num_routes <= 0 || num_experts <= 0 || global_hist == nullptr) return;
  constexpr int block = 256;
  const int grid = std::min<int>(onnxruntime::narrow<int>((num_routes + block - 1) / block), 32);
  QMoEAccumulateExpertHistogramKernel<<<grid, block, 0, stream>>>(
      expert_indices, num_routes, num_experts, global_hist);
  CUDA_CALL_THROW(cudaGetLastError());
}

template <typename T, typename OutputT>
__global__ void QMoEFp8GemmKernel(QMoEFp8ProjectionParams params, const T* input, OutputT* output) {
#if __CUDA_ARCH__ >= 800
  namespace wmma = nvcuda::wmma;
  const int tile = static_cast<int>(blockIdx.y);
  if (tile >= params.tile_offsets[params.num_experts]) {
    return;
  }
  int first = 0;
  int last = params.num_experts;
  while (first < last) {
    const int middle = (first + last) / 2;
    if (params.tile_offsets[middle + 1] <= tile) {
      first = middle + 1;
    } else {
      last = middle;
    }
  }
  const int expert = first;
  const int64_t row_start = params.expert_offsets[expert] + (tile - params.tile_offsets[expert]) * 16;
  const int64_t row_end = params.expert_offsets[expert + 1];
  const int column_start = static_cast<int>(blockIdx.x) * 64;
  __shared__ __align__(32) T activation_tile[16 * 32];
  __shared__ __align__(32) T weight_tile[64 * 32];
  __shared__ __align__(32) float output_tile[16 * 64];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);
  const int warp = threadIdx.x / 32;
  for (int k_start = 0; k_start < params.k; k_start += 32) {
    for (int index = threadIdx.x; index < 16 * 32; index += 128) {
      const int64_t row = row_start + index / 32;
      const int col = k_start + index % 32;
      T value = static_cast<T>(0.0f);
      if (row < row_end && col < params.k) {
        const int input_row = params.row_to_unpermuted ? params.row_to_unpermuted[row] % params.num_rows
                                                       : static_cast<int>(row);
        value = input[static_cast<int64_t>(input_row) * params.k + col];
      }
      activation_tile[index] = value;
    }
    for (int index = threadIdx.x; index < 64 * 32; index += 128) {
      const int row = column_start + index / 32;
      const int col = k_start + index % 32;
      weight_tile[index] = row < params.n && col < params.k
                               ? QMoEFp8Weight<T>(params, expert, row, col)
                               : static_cast<T>(0.0f);
    }
    __syncthreads();
    for (int inner = 0; inner < 32; inner += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> activation;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> weight;
      wmma::load_matrix_sync(activation, activation_tile + inner, 32);
      wmma::load_matrix_sync(weight, weight_tile + warp * 16 * 32 + inner, 32);
      wmma::mma_sync(accumulator, activation, weight, accumulator);
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(output_tile + warp * 16, accumulator, 64, wmma::mem_row_major);
  __syncthreads();
  for (int index = threadIdx.x; index < 16 * 64; index += 128) {
    const int64_t row = row_start + index / 64;
    const int col = column_start + index % 64;
    if (row < row_end && col < params.n) {
      output[row * params.n + col] = static_cast<OutputT>(output_tile[index]);
    }
  }
#endif
}

template <typename T, typename OutputT>
void LaunchQMoEFp8Projection(const QMoEFp8ProjectionParams& params,
                             const T* input, OutputT* output, cudaStream_t stream) {
  if (params.tile_offsets) {
    const int tiles = std::min(params.expanded_rows,
                               std::min(params.num_experts, params.expanded_rows) + params.expanded_rows / 16);
    QMoEFp8GemmKernel<T, OutputT><<<dim3((params.n + 63) / 64, tiles), 128, 0, stream>>>(params, input, output);
  } else {
    static const bool native_decode =
        ParseEnvironmentVariableWithDefault<bool>("ORT_QMOE_FP8_GEMV_NATIVE_DECODE", false);
    if (native_decode) {
      QMoEFp8GemvKernel<T, true, OutputT><<<dim3((params.n + 3) / 4, params.expanded_rows), 128, 0, stream>>>(params, input, output);
    } else {
      QMoEFp8GemvKernel<T, false, OutputT><<<dim3((params.n + 3) / 4, params.expanded_rows), 128, 0, stream>>>(params, input, output);
    }
  }
  CUDA_CALL_THROW(cudaGetLastError());
}

template <typename T, typename InputT>
__global__ void QMoEFp8ActivationKernel(const InputT* input, const T* bias, T* output,
                                        const int* experts, int rows, int inter_size, int fusion,
                                        float alpha, float beta, float limit, bool limit_after_activation) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<int64_t>(rows) * inter_size) {
    return;
  }
  const int row = static_cast<int>(index / inter_size);
  const int col = static_cast<int>(index % inter_size);
  const int n = inter_size * (fusion ? 2 : 1);
  const int gate_col = fusion ? 2 * col : col;
  float gate = static_cast<float>(input[static_cast<int64_t>(row) * n + gate_col]);
  float up = fusion ? static_cast<float>(input[static_cast<int64_t>(row) * n + gate_col + 1]) : 1.0f;
  if (bias) {
    const int bias_col = fusion == 2 ? col : gate_col;
    gate += static_cast<float>(bias[static_cast<int64_t>(experts[row]) * n + bias_col]);
    if (fusion) {
      up += static_cast<float>(bias[static_cast<int64_t>(experts[row]) * n +
                                    (fusion == 2 ? col + inter_size : gate_col + 1)]);
    }
  }
  if (fusion) {
    if (!limit_after_activation) {
      gate = fminf(gate, limit);
    }
    up = fminf(fmaxf(up, -limit), limit) + beta;
  }
  float activated = gate / (1.0f + expf(-alpha * gate));
  if (limit_after_activation) {
    if ((alpha > 0.0f && gate == -CUDART_INF_F) || (alpha < 0.0f && gate == CUDART_INF_F)) {
      activated = 0.0f;
    }
    activated = fminf(activated, limit);
  }
  output[index] = static_cast<T>(activated * up);
}

template <typename T, typename InputT>
void LaunchQMoEFp8Activation(const InputT* input, const T* bias, T* output,
                             const int* experts, int rows, int inter_size, int fusion,
                             float alpha, float beta, float limit, bool limit_after_activation, cudaStream_t stream) {
  const int64_t count = static_cast<int64_t>(rows) * inter_size;
  QMoEFp8ActivationKernel<<<narrow<int>((count + 255) / 256), 256, 0, stream>>>(
      input, bias, output, experts, rows, inter_size, fusion, alpha, beta, limit, limit_after_activation);
  CUDA_CALL_THROW(cudaGetLastError());
}

template void LaunchQMoEFp8Projection<half>(const QMoEFp8ProjectionParams&, const half*, half*, cudaStream_t);
template void LaunchQMoEFp8Projection<__nv_bfloat16>(const QMoEFp8ProjectionParams&, const __nv_bfloat16*, __nv_bfloat16*, cudaStream_t);
template void LaunchQMoEFp8Projection<half, float>(const QMoEFp8ProjectionParams&, const half*, float*, cudaStream_t);
template void LaunchQMoEFp8Projection<__nv_bfloat16, float>(const QMoEFp8ProjectionParams&, const __nv_bfloat16*, float*, cudaStream_t);
template void LaunchQMoEFp8Activation<half>(const half*, const half*, half*, const int*, int, int, int, float, float, float, bool, cudaStream_t);
template void LaunchQMoEFp8Activation<__nv_bfloat16>(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, const int*, int, int, int, float, float, float, bool, cudaStream_t);
template void LaunchQMoEFp8Activation<half, float>(const float*, const half*, half*, const int*, int, int, int, float, float, float, bool, cudaStream_t);
template void LaunchQMoEFp8Activation<__nv_bfloat16, float>(const float*, const __nv_bfloat16*, __nv_bfloat16*, const int*, int, int, int, float, float, float, bool, cudaStream_t);

template <typename T>
__global__ void QMoEAccumulatePassOutputKernel(
    float* __restrict__ accum,
    const T* __restrict__ pass_output,
    T* __restrict__ final_output,
    int64_t count,
    bool write_final) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) {
    const float sum = accum[idx] + static_cast<float>(pass_output[idx]);
    accum[idx] = sum;
    if (write_final) {
      final_output[idx] = static_cast<T>(sum);
    }
  }
}

void LaunchQMoEAccumulatePassOutput(
    float* accum,
    const half* pass_output,
    half* final_output,
    int64_t count,
    bool write_final,
    cudaStream_t stream) {
  if (count <= 0) return;
  constexpr int block = 256;
  const int grid = onnxruntime::narrow<int>((count + block - 1) / block);
  QMoEAccumulatePassOutputKernel<half><<<grid, block, 0, stream>>>(accum, pass_output, final_output, count, write_final);
  CUDA_CALL_THROW(cudaGetLastError());
}

void LaunchQMoEAccumulatePassOutput(
    float* accum,
    const __nv_bfloat16* pass_output,
    __nv_bfloat16* final_output,
    int64_t count,
    bool write_final,
    cudaStream_t stream) {
  if (count <= 0) return;
  constexpr int block = 256;
  const int grid = onnxruntime::narrow<int>((count + block - 1) / block);
  QMoEAccumulatePassOutputKernel<__nv_bfloat16><<<grid, block, 0, stream>>>(accum, pass_output, final_output, count, write_final);
  CUDA_CALL_THROW(cudaGetLastError());
}
template <typename T>
__global__ void QMoEDequantizeFp8WeightsKernel(
    const uint8_t* weights,
    const float* scales,
    T* output,
    int num_experts,
    int n,
    int k,
    int block_size,
    bool split_fc1,
    bool block_fused_fc1,
    const int* compact_to_expert,
    const T* bias,
    T* output_bias) {
  int64_t total = static_cast<int64_t>(num_experts) * n * k;
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }

  int64_t expert_stride = static_cast<int64_t>(n) * k;
  const int output_expert = static_cast<int>(index / expert_stride);
  const int expert = compact_to_expert ? compact_to_expert[output_expert] : output_expert;
  if (expert < 0) {
    return;
  }
  int64_t local_index = index % expert_stride;
  int64_t scale_index = expert;
  if (block_size > 0) {
    int scale_n = n / block_size + (n % block_size != 0);
    int scale_k = k / block_size + (k % block_size != 0);
    scale_index = (static_cast<int64_t>(expert) * scale_n + local_index / k / block_size) * scale_k +
                  local_index % k / block_size;
  }
  float value = DecodeFloat8E4M3FN(weights[static_cast<int64_t>(expert) * expert_stride + local_index]) *
                scales[scale_index];
  // Normalize separate and block-fused gate/up projections to interleaved rows.
  int64_t output_index = index;
  if (split_fc1) {
    output_index = static_cast<int64_t>(output_expert) * 2 * expert_stride + 2 * (local_index / k) * k + local_index % k;
  } else if (block_fused_fc1) {
    int64_t row = local_index / k;
    int64_t output_row = row < n / 2 ? 2 * row : 2 * (row - n / 2) + 1;
    output_index = static_cast<int64_t>(output_expert) * expert_stride + output_row * k + local_index % k;
  }
  output[output_index] = static_cast<T>(value);
  if (bias && local_index % k == 0) {
    output_bias[output_index / k] = bias[static_cast<int64_t>(expert) * n + local_index / k];
  }
}

template <typename T>
__global__ void QMoEDequantizeFp8WeightsVec16Kernel(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ scales,
    T* __restrict__ output,
    int num_experts,
    int n,
    int k,
    int k_chunks,
    int block_size,
    int scale_n,
    int scale_k,
    bool split_fc1,
    bool block_fused_fc1,
    const int* __restrict__ compact_to_expert,
    const T* __restrict__ bias,
    T* __restrict__ output_bias) {
  const int64_t total_chunks = static_cast<int64_t>(num_experts) * n * k_chunks;
  const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (chunk_idx >= total_chunks) {
    return;
  }

  const int col_chunk = static_cast<int>(chunk_idx % k_chunks);
  const int64_t row_linear = chunk_idx / k_chunks;
  const int row = static_cast<int>(row_linear % n);
  const int output_expert = static_cast<int>(row_linear / n);
  const int expert = compact_to_expert ? compact_to_expert[output_expert] : output_expert;
  if (expert < 0) {
    return;
  }

  const int col = col_chunk * 16;
  const int64_t scale_index =
      block_size > 0
          ? (static_cast<int64_t>(expert) * scale_n + row / block_size) * scale_k + col / block_size
          : static_cast<int64_t>(expert);
  const float scale = scales[scale_index];

  const int64_t in_offset = (static_cast<int64_t>(expert) * n + row) * k + col;
  const uint4 raw = *reinterpret_cast<const uint4*>(weights + in_offset);
  const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(&raw);

  T out_vec[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    out_vec[i] = static_cast<T>(DecodeFloat8E4M3FN<true>(w_bytes[i]) * scale);
  }

  int64_t out_row = row;
  int64_t out_n = n;
  if (split_fc1) {
    out_row = 2 * static_cast<int64_t>(row);
    out_n = 2 * static_cast<int64_t>(n);
  } else if (block_fused_fc1) {
    out_row = row < n / 2 ? 2 * static_cast<int64_t>(row) : 2 * static_cast<int64_t>(row - n / 2) + 1;
  }
  const int64_t out_offset = (static_cast<int64_t>(output_expert) * out_n + out_row) * k + col;
  uint4* out_ptr = reinterpret_cast<uint4*>(output + out_offset);
  out_ptr[0] = *reinterpret_cast<const uint4*>(&out_vec[0]);
  out_ptr[1] = *reinterpret_cast<const uint4*>(&out_vec[8]);

  if (bias && col_chunk == 0) {
    output_bias[static_cast<int64_t>(output_expert) * out_n + out_row] =
        bias[static_cast<int64_t>(expert) * n + row];
  }
}

template <typename T>
void LaunchQMoEDequantizeFp8WeightsImpl(
    const uint8_t* weights,
    const float* scales,
    T* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    int block_size,
    bool split_fc1,
    bool block_fused_fc1,
    const int* compact_to_expert,
    const T* bias,
    T* output_bias) {
  ORT_ENFORCE(bias == nullptr || output_bias != nullptr, "QMoE FP8 bias gathering requires an output buffer.");
  if ((k & 15) == 0 && (block_size <= 0 || (block_size & 15) == 0) &&
      (reinterpret_cast<uintptr_t>(weights) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(output) & 15u) == 0) {
    const int k_chunks = k / 16;
    const int scale_n = block_size > 0 ? (n + block_size - 1) / block_size : 1;
    const int scale_k = block_size > 0 ? (k + block_size - 1) / block_size : 1;
    const int64_t total_chunks = static_cast<int64_t>(num_experts) * n * k_chunks;
    constexpr int block = 256;
    const int grid = onnxruntime::narrow<int>((total_chunks + block - 1) / block);
    QMoEDequantizeFp8WeightsVec16Kernel<<<grid, block, 0, stream>>>(
        weights, scales, output, num_experts, n, k, k_chunks, block_size, scale_n, scale_k,
        split_fc1, block_fused_fc1, compact_to_expert, bias, output_bias);
    CUDA_CALL_THROW(cudaGetLastError());
    return;
  }
  int64_t total = static_cast<int64_t>(num_experts) * n * k;
  constexpr int block = 256;
  int grid = onnxruntime::narrow<int>((total + block - 1) / block);
  QMoEDequantizeFp8WeightsKernel<<<grid, block, 0, stream>>>(
      weights, scales, output, num_experts, n, k, block_size, split_fc1, block_fused_fc1,
      compact_to_expert, bias, output_bias);
  CUDA_CALL_THROW(cudaGetLastError());
}

void LaunchQMoEDequantizeFp8Weights(
    const uint8_t* weights,
    const float* scales,
    half* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    int block_size,
    bool split_fc1,
    bool block_fused_fc1,
    const int* compact_to_expert,
    const half* bias,
    half* output_bias) {
  LaunchQMoEDequantizeFp8WeightsImpl(weights, scales, output, num_experts, n, k, stream,
                                     block_size, split_fc1, block_fused_fc1, compact_to_expert, bias, output_bias);
}

void LaunchQMoEDequantizeFp8Weights(
    const uint8_t* weights,
    const float* scales,
    __nv_bfloat16* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    int block_size,
    bool split_fc1,
    bool block_fused_fc1,
    const int* compact_to_expert,
    const __nv_bfloat16* bias,
    __nv_bfloat16* output_bias) {
  LaunchQMoEDequantizeFp8WeightsImpl(weights, scales, output, num_experts, n, k, stream,
                                     block_size, split_fc1, block_fused_fc1, compact_to_expert, bias, output_bias);
}

// NVFP4 dequantization. Identical structure to QMoEDequantizeFp4WeightsKernel (MXFP4) except:
//   (a) block size is 16 (scale_k = k / 16) instead of 32,
//   (b) the per-block scale is a Float8E4M3FN byte decoded via DecodeFloat8E4M3FN
//       instead of a Float8E8M0 byte decoded via DecodeUE8M0.
// Weight layout [E, K, N/2] (N-packed) and nibble selection are identical to the MXFP4 kernel.
//   value = DecodeFp4E2M1(fp4_code) * DecodeE4M3(block_scale[n, k/16]) * global_scales[expert]
template <typename T>
__global__ void QMoEDequantizeNvfp4WeightsKernel(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    T* output,
    int num_experts,
    int n,
    int k,
    const int* compact_to_expert,
    const T* bias,
    T* output_bias,
    bool weights_row_major) {
  int64_t total = static_cast<int64_t>(num_experts) * n * k;
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }

  int64_t expert_stride = static_cast<int64_t>(n) * k;
  const int output_expert = static_cast<int>(index / expert_stride);
  const int expert = compact_to_expert ? compact_to_expert[output_expert] : output_expert;
  if (expert < 0) {
    return;
  }
  int64_t offset = index % expert_stride;
  int row = static_cast<int>(offset / k);
  int col = static_cast<int>(offset - static_cast<int64_t>(row) * k);

  int packed_n = n / 2;
  const int64_t packed_index = weights_row_major
                                   ? (static_cast<int64_t>(expert) * n + row) * (k / 2) + col / 2
                                   : (static_cast<int64_t>(expert) * k + col) * packed_n + row / 2;
  const int nibble = weights_row_major ? col : row;
  uint8_t packed = packed_weights[packed_index];
  uint8_t fp4_code = (nibble & 1) == 0 ? (packed & 0x0F) : (packed >> 4);

  constexpr int kNvfp4BlockSize = 16;
  int scale_k = k / kNvfp4BlockSize;
  uint8_t scale_code = block_scales[(static_cast<int64_t>(expert) * n + row) * scale_k + col / kNvfp4BlockSize];
  float value = DecodeFp4E2M1(fp4_code) * DecodeFloat8E4M3FN(scale_code) * global_scales[expert];
  output[index] = static_cast<T>(value);
  if (bias && col == 0) {
    output_bias[static_cast<int64_t>(output_expert) * n + row] = bias[static_cast<int64_t>(expert) * n + row];
  }
}

// Float8E4M3FN decode built from float bits; returns exactly the values of DecodeFloat8E4M3FN.
__device__ __forceinline__ float DecodeFloat8E4M3FNFast(uint32_t code) {
  const uint32_t exponent = (code >> 3) & 0x0Fu;
  const uint32_t mantissa = code & 0x07u;
  float value;
  if (exponent == 0u) {
    value = static_cast<float>(mantissa) * 0.001953125f;  // 2^-9
  } else if (exponent == 0x0Fu && mantissa == 0x07u) {
    return __int_as_float(0x7fffffff);
  } else {
    value = __uint_as_float(((exponent + 120u) << 23) | (mantissa << 20));
  }
  return (code & 0x80u) ? -value : value;
}

// Row-major NVFP4 dequantization, [E, n, k/2] packed bytes (low nibble = even column) and
// [E, n, k/16] block scales. One thread converts 32 consecutive columns of one row: a 16-byte load,
// two scale bytes and 64 bytes of output, so loads and stores are fully coalesced (the scalar kernel
// above issues one byte load and one 2-byte store per element with a 64-bit div/mod each).
// Values are computed in the same order as the scalar kernel, (e2m1 * e4m3) * global, so the output is bit identical.
template <typename T>
__global__ void QMoEDequantizeNvfp4RowMajorKernel(
    const uint8_t* __restrict__ packed_weights,
    const uint8_t* __restrict__ block_scales,
    const float* __restrict__ global_scales,
    T* __restrict__ output,
    int num_experts,
    int n,
    int k,
    const int* __restrict__ compact_to_expert,
    const T* __restrict__ bias,
    T* __restrict__ output_bias,
    const uint8_t* __restrict__ resident_packed_weights = nullptr,
    const uint8_t* __restrict__ resident_block_scales = nullptr,
    const int* __restrict__ resident_expert_to_slot = nullptr,
    int pass_start_expert = -1,
    const int* __restrict__ expert_active_mask = nullptr,
    const uint8_t* __restrict__ host_packed_weights = nullptr,
    const uint8_t* __restrict__ host_block_scales = nullptr,
    size_t host_expert_stride = 0,
    const int* __restrict__ host_expert_to_slot = nullptr) {
  const int groups_per_row = k >> 5;
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_experts) * n * groups_per_row;
  if (index >= total) {
    return;
  }
  const int64_t global_row = index / groups_per_row;
  const int group = static_cast<int>(index - global_row * groups_per_row);
  const int output_expert = static_cast<int>(global_row / n);
  const int row = static_cast<int>(global_row - static_cast<int64_t>(output_expert) * n);
  const int expert = (pass_start_expert >= 0)
                         ? (pass_start_expert + output_expert)
                         : (compact_to_expert ? compact_to_expert[output_expert] : output_expert);
  if (expert < 0 || (expert_active_mask != nullptr && expert_active_mask[expert] < 0)) {
    return;
  }
  const int resident_slot = (resident_expert_to_slot != nullptr) ? resident_expert_to_slot[expert] : -1;
  const bool use_resident = (resident_slot >= 0 && resident_packed_weights != nullptr && resident_block_scales != nullptr);
  int host_slot = -1;
  int cold_index = (pass_start_expert >= 0) ? output_expert : expert;
  if (!use_resident && host_expert_to_slot != nullptr) {
    if (pass_start_expert >= 0) {
      const int map_val = host_expert_to_slot[output_expert];
      if (map_val <= -2 && host_packed_weights != nullptr) {
        host_slot = -2 - map_val;
        cold_index = -1;
      } else {
        cold_index = map_val;
      }
    } else if (host_packed_weights != nullptr) {
      host_slot = host_expert_to_slot[expert];
    }
  }
  const bool use_host_cache = (host_slot >= 0 && host_packed_weights != nullptr && host_block_scales != nullptr && host_expert_stride > 0);
  if (!use_resident && !use_host_cache && cold_index < 0) {
    return;
  }
  const size_t w_row_bytes = static_cast<size_t>(k >> 1);
  const size_t s_row_bytes = static_cast<size_t>(k >> 4);
  const uint8_t* w_expert_base = use_resident
                                     ? (resident_packed_weights + static_cast<size_t>(resident_slot) * n * w_row_bytes)
                                     : (use_host_cache
                                            ? (host_packed_weights + static_cast<size_t>(host_slot) * host_expert_stride)
                                            : (packed_weights + static_cast<size_t>(cold_index) * n * w_row_bytes));
  const uint8_t* s_expert_base = use_resident
                                     ? (resident_block_scales + static_cast<size_t>(resident_slot) * n * s_row_bytes)
                                     : (use_host_cache
                                            ? (host_block_scales + static_cast<size_t>(host_slot) * host_expert_stride)
                                            : (block_scales + static_cast<size_t>(cold_index) * n * s_row_bytes));
  const int64_t orig_source_row = static_cast<int64_t>(expert) * n + row;
  const uint4 packed = *reinterpret_cast<const uint4*>(w_expert_base + static_cast<size_t>(row) * w_row_bytes + (static_cast<int64_t>(group) << 4));
  const uint16_t scale_pair = *reinterpret_cast<const uint16_t*>(s_expert_base + static_cast<size_t>(row) * s_row_bytes + (group << 1));
  const float global_scale = global_scales[expert];
  const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

  uint4 staged[4];
  T* values = reinterpret_cast<T*>(staged);
#pragma unroll
  for (int half_block = 0; half_block < 2; ++half_block) {
    const float block_scale = DecodeFloat8E4M3FNFast((scale_pair >> (8 * half_block)) & 0xFFu);
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const uint32_t word = words[half_block * 2 + w];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float fp4 = DecodeFp4E2M1(static_cast<uint8_t>((word >> (4 * j)) & 0x0Fu));
        values[half_block * 16 + w * 8 + j] = static_cast<T>((fp4 * block_scale) * global_scale);
      }
    }
  }
  uint4* dst = reinterpret_cast<uint4*>(output + global_row * k + (static_cast<int64_t>(group) << 5));
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    dst[v] = staged[v];
  }
  if (bias && group == 0) {
    output_bias[global_row] = bias[orig_source_row];
  }
}

template <typename T>
void LaunchQMoEDequantizeNvfp4WeightsImpl(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    T* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    const int* compact_to_expert,
    const T* bias,
    T* output_bias,
    bool weights_row_major,
    const uint8_t* resident_packed_weights = nullptr,
    const uint8_t* resident_block_scales = nullptr,
    const int* resident_expert_to_slot = nullptr,
    int pass_start_expert = -1,
    const int* expert_active_mask = nullptr,
    const uint8_t* host_packed_weights = nullptr,
    const uint8_t* host_block_scales = nullptr,
    size_t host_expert_stride = 0,
    const int* host_expert_to_slot = nullptr) {
  ORT_ENFORCE(bias == nullptr || output_bias != nullptr, "QMoE NVFP4 bias gathering requires an output buffer.");
  constexpr int block = 256;
  if (!weights_row_major && !compact_to_expert && pass_start_expert < 0 && !bias && QMoEDequantizeFp4VecApplies<16>(num_experts, n, k)) {
    const dim3 tile_block(kQMoEDequantizeFp4TileK / kQMoEDequantizeFp4VecK, kQMoEDequantizeFp4TileN);
    const dim3 tile_grid((n + kQMoEDequantizeFp4TileN - 1) / kQMoEDequantizeFp4TileN,
                         k / kQMoEDequantizeFp4TileK, num_experts);
    QMoEDequantizeFp4WeightsVecKernel<T, 16, true><<<tile_grid, tile_block, 0, stream>>>(
        packed_weights, block_scales, global_scales, output, n, k);
    CUDA_CALL_THROW(cudaGetLastError());
    return;
  }
  if (weights_row_major && (k % 32) == 0) {
    const int64_t threads = static_cast<int64_t>(num_experts) * n * (k / 32);
    const int64_t blocks = (threads + block - 1) / block;
    QMoEDequantizeNvfp4RowMajorKernel<T><<<onnxruntime::narrow<int>(blocks), block, 0, stream>>>(
        packed_weights, block_scales, global_scales, output, num_experts, n, k, compact_to_expert, bias, output_bias,
        resident_packed_weights, resident_block_scales, resident_expert_to_slot, pass_start_expert, expert_active_mask,
        host_packed_weights, host_block_scales, host_expert_stride, host_expert_to_slot);
    CUDA_CALL_THROW(cudaGetLastError());
    return;
  }
  int64_t total = static_cast<int64_t>(num_experts) * n * k;
  int grid = onnxruntime::narrow<int>((total + block - 1) / block);
  QMoEDequantizeNvfp4WeightsKernel<<<grid, block, 0, stream>>>(
      packed_weights, block_scales, global_scales, output, num_experts, n, k,
      compact_to_expert, bias, output_bias, weights_row_major);
  CUDA_CALL_THROW(cudaGetLastError());
}

void LaunchQMoEDequantizeNvfp4Weights(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    half* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    const int* compact_to_expert,
    const half* bias,
    half* output_bias,
    bool weights_row_major,
    const uint8_t* resident_packed_weights,
    const uint8_t* resident_block_scales,
    const int* resident_expert_to_slot,
    int pass_start_expert,
    const int* expert_active_mask,
    const uint8_t* host_packed_weights,
    const uint8_t* host_block_scales,
    size_t host_expert_stride,
    const int* host_expert_to_slot) {
  LaunchQMoEDequantizeNvfp4WeightsImpl(packed_weights, block_scales, global_scales, output, num_experts, n, k,
                                       stream, compact_to_expert, bias, output_bias, weights_row_major,
                                       resident_packed_weights, resident_block_scales, resident_expert_to_slot,
                                       pass_start_expert, expert_active_mask,
                                       host_packed_weights, host_block_scales, host_expert_stride, host_expert_to_slot);
}

void LaunchQMoEDequantizeNvfp4Weights(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    __nv_bfloat16* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    const int* compact_to_expert,
    const __nv_bfloat16* bias,
    __nv_bfloat16* output_bias,
    bool weights_row_major,
    const uint8_t* resident_packed_weights,
    const uint8_t* resident_block_scales,
    const int* resident_expert_to_slot,
    int pass_start_expert,
    const int* expert_active_mask,
    const uint8_t* host_packed_weights,
    const uint8_t* host_block_scales,
    size_t host_expert_stride,
    const int* host_expert_to_slot) {
  LaunchQMoEDequantizeNvfp4WeightsImpl(packed_weights, block_scales, global_scales, output, num_experts, n, k,
                                       stream, compact_to_expert, bias, output_bias, weights_row_major,
                                       resident_packed_weights, resident_block_scales, resident_expert_to_slot,
                                       pass_start_expert, expert_active_mask,
                                       host_packed_weights, host_block_scales, host_expert_stride, host_expert_to_slot);
}

// NVFP4 counterpart of QMoECombineFp4ScalesForGemvKernel. Identical [E, n, k_blocks] ->
// [E, k_blocks, n] transpose and per-expert global-scale fold, but the per-block scale byte is a
// Float8E4M3FN code decoded via DecodeFloat8E4M3FN (block size 16) instead of a Float8E8M0 code
// decoded via DecodeUE8M0 (block size 32). Produces the TypeA folded scales the fused MoE GEMV
// consumes for NVFP4 (quant_type="nvfp4").
template <typename T>
__global__ void QMoECombineNvfp4ScalesForGemvKernel(
    const uint8_t* block_scales,
    const float* global_scales,
    T* output,
    int experts,
    int n,
    int k_blocks) {
  int64_t total = static_cast<int64_t>(experts) * n * k_blocks;
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }

  int64_t expert_stride = static_cast<int64_t>(n) * k_blocks;
  int expert = static_cast<int>(index / expert_stride);
  int64_t offset = index - static_cast<int64_t>(expert) * expert_stride;
  int row = static_cast<int>(offset / k_blocks);
  int k_block = static_cast<int>(offset - static_cast<int64_t>(row) * k_blocks);

  int64_t output_index = (static_cast<int64_t>(expert) * k_blocks + k_block) * n + row;
  float scale = DecodeFloat8E4M3FN(block_scales[index]) * global_scales[expert];
  output[output_index] = static_cast<T>(scale);
}

template <typename T>
void LaunchQMoECombineNvfp4ScalesForGemvImpl(
    const uint8_t* block_scales,
    const float* global_scales,
    T* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream) {
  int64_t total = static_cast<int64_t>(experts) * n * k_blocks;
  constexpr int block = 256;
  int grid = onnxruntime::narrow<int>((total + block - 1) / block);
  QMoECombineNvfp4ScalesForGemvKernel<<<grid, block, 0, stream>>>(
      block_scales, global_scales, output, experts, n, k_blocks);
  CUDA_CALL_THROW(cudaGetLastError());
}

void LaunchQMoECombineNvfp4ScalesForGemv(
    const uint8_t* block_scales,
    const float* global_scales,
    half* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream) {
  LaunchQMoECombineNvfp4ScalesForGemvImpl(block_scales, global_scales, output, experts, n, k_blocks, stream);
}

void LaunchQMoECombineNvfp4ScalesForGemv(
    const uint8_t* block_scales,
    const float* global_scales,
    __nv_bfloat16* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream) {
  LaunchQMoECombineNvfp4ScalesForGemvImpl(block_scales, global_scales, output, experts, n, k_blocks, stream);
}

// Repack column-major FP4 packed weights to row-major layout.
// Input: [experts, k, n/2] packed col-major (each byte holds 2 values along n).
// Output: [experts, n, k/2] packed row-major (each byte holds 2 values along k).
// One thread per output byte.
__global__ void QMoERepackFP4ColToRowKernel(
    const uint8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    int experts,
    int64_t k,
    int64_t n) {
  const int64_t k_half = k / 2;
  const int64_t n_half = n / 2;
  const int64_t out_expert_stride = n * k_half;
  const int64_t in_expert_stride = k * n_half;
  const int64_t total = static_cast<int64_t>(experts) * out_expert_stride;

  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  int64_t expert = idx / out_expert_stride;
  int64_t rem = idx - expert * out_expert_stride;
  int64_t row = rem / k_half;       // output row index [0, n)
  int64_t col_byte = rem % k_half;  // output byte index [0, k/2)

  int64_t col_even = col_byte * 2;
  int64_t col_odd = col_even + 1;

  // Source byte addresses: src[expert][col][row/2]
  int64_t in_base = expert * in_expert_stride;
  uint8_t src_even = input[in_base + col_even * n_half + row / 2];
  uint8_t src_odd = input[in_base + col_odd * n_half + row / 2];

  // Extract nibble based on row parity
  uint8_t low_code = (row % 2 == 0) ? (src_even & 0x0F) : ((src_even >> 4) & 0x0F);
  uint8_t high_code = (row % 2 == 0) ? (src_odd & 0x0F) : ((src_odd >> 4) & 0x0F);

  output[idx] = low_code | static_cast<uint8_t>(high_code << 4);
}

void LaunchQMoERepackFP4ColToRow(
    const uint8_t* input,
    uint8_t* output,
    int experts,
    int64_t k,
    int64_t n,
    cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(experts) * n * (k / 2);
  constexpr int kThreads = 256;
  int blocks = onnxruntime::narrow<int>((total + kThreads - 1) / kThreads);
  QMoERepackFP4ColToRowKernel<<<blocks, kThreads, 0, stream>>>(
      input, output, experts, k, n);
}

namespace {

template <int Bits>
__device__ __forceinline__ unsigned int LoadRowLocalPackedCode(
    const uint8_t* row, size_t row_bytes, size_t logical_index) {
  static_assert(Bits >= 1 && Bits <= 8);
  const size_t bit_offset = logical_index * Bits;
  const size_t byte_offset = bit_offset / 8;
  const unsigned int shift = static_cast<unsigned int>(bit_offset % 8);
  unsigned int word = row[byte_offset];
  if (shift + Bits > 8 && byte_offset + 1 < row_bytes) {
    word |= static_cast<unsigned int>(row[byte_offset + 1]) << 8;
  }
  return (word >> shift) & ((1u << Bits) - 1u);
}

template <int Bits>
__device__ __forceinline__ uint32_t LoadPackedCodeWord(
    const uint8_t* __restrict__ row_ptr, int byte_offset, int word_idx) {
  if constexpr (Bits == 2) {
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(row_ptr + byte_offset);
    return __ldg(&u16[word_idx]);
  } else {
    const uint32_t* u32 = reinterpret_cast<const uint32_t*>(row_ptr + byte_offset);
    return __ldg(&u32[word_idx]);
  }
}

template <int Bits>
__device__ __forceinline__ uint32_t AlignPackedCodeWord(uint32_t w0, int bit_shift) {
  if constexpr (Bits == 3) {
    const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 1);
    return __funnelshift_r(w0, w1, bit_shift);
  } else {
    return w0;
  }
}

template <int Bits>
__device__ __forceinline__ void Unpack8CenteredCodesFromWord(uint32_t w, float (&q)[8]) {
  static constexpr uint32_t kLut = (0xf0 & 0xcc) | 0xaa;
  uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
  if constexpr (Bits == 2) {
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b0) : "r"(w), "n"(0x3u << 0), "n"(150u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b1) : "r"(w), "n"(0x3u << 2), "n"(148u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b2) : "r"(w), "n"(0x3u << 4), "n"(146u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b3) : "r"(w), "n"(0x3u << 6), "n"(144u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b4) : "r"(w), "n"(0x3u << 8), "n"(142u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b5) : "r"(w), "n"(0x3u << 10), "n"(140u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b6) : "r"(w), "n"(0x3u << 12), "n"(138u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b7) : "r"(w), "n"(0x3u << 14), "n"(136u << 23), "n"(kLut));
    q[0] = __uint_as_float(b0) - 8388610.0f;
    q[1] = __uint_as_float(b1) - 2097154.0f;
    q[2] = __uint_as_float(b2) - 524290.0f;
    q[3] = __uint_as_float(b3) - 131074.0f;
    q[4] = __uint_as_float(b4) - 32770.0f;
    q[5] = __uint_as_float(b5) - 8194.0f;
    q[6] = __uint_as_float(b6) - 2050.0f;
    q[7] = __uint_as_float(b7) - 514.0f;
  } else if constexpr (Bits == 3) {
    const uint32_t w_s3 = w >> 3;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b0) : "r"(w), "n"(0x7u << 0), "n"(150u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b1) : "r"(w), "n"(0x7u << 3), "n"(147u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b2) : "r"(w), "n"(0x7u << 6), "n"(144u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b3) : "r"(w), "n"(0x7u << 9), "n"(141u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b4) : "r"(w), "n"(0x7u << 12), "n"(138u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b5) : "r"(w), "n"(0x7u << 15), "n"(135u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b6) : "r"(w), "n"(0x7u << 18), "n"(132u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b7) : "r"(w_s3), "n"(0x7u << 18), "n"(132u << 23), "n"(kLut));
    q[0] = __uint_as_float(b0) - 8388612.0f;
    q[1] = __uint_as_float(b1) - 1048580.0f;
    q[2] = __uint_as_float(b2) - 131076.0f;
    q[3] = __uint_as_float(b3) - 16388.0f;
    q[4] = __uint_as_float(b4) - 2052.0f;
    q[5] = __uint_as_float(b5) - 260.0f;
    q[6] = __uint_as_float(b6) - 36.0f;
    q[7] = __uint_as_float(b7) - 36.0f;
  } else {
    static_assert(Bits == 4);
    const uint32_t w_hi = w >> 20;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b0) : "r"(w), "n"(0xFu << 0), "n"(150u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b1) : "r"(w), "n"(0xFu << 4), "n"(146u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b2) : "r"(w), "n"(0xFu << 8), "n"(142u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b3) : "r"(w), "n"(0xFu << 12), "n"(138u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b4) : "r"(w), "n"(0xFu << 16), "n"(134u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b5) : "r"(w_hi), "n"(0xFu << 0), "n"(150u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b6) : "r"(w_hi), "n"(0xFu << 4), "n"(146u << 23), "n"(kLut));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(b7) : "r"(w_hi), "n"(0xFu << 8), "n"(142u << 23), "n"(kLut));
    q[0] = __uint_as_float(b0) - 8388616.0f;
    q[1] = __uint_as_float(b1) - 524296.0f;
    q[2] = __uint_as_float(b2) - 32776.0f;
    q[3] = __uint_as_float(b3) - 2056.0f;
    q[4] = __uint_as_float(b4) - 136.0f;
    q[5] = __uint_as_float(b5) - 8388616.0f;
    q[6] = __uint_as_float(b6) - 524296.0f;
    q[7] = __uint_as_float(b7) - 32776.0f;
  }
}

// Rounds each dequantized weight to T before accumulation, matching Int3WeightElem in the scalar kernels.
template <typename T>
__device__ __forceinline__ float Dot8DequantizedWeights(const float4& a0, const float4& a1, const float q[8], float scale) {
  const auto w = [scale](float code) { return static_cast<float>(static_cast<T>(code * scale)); };
  return a0.x * w(q[0]) + a0.y * w(q[1]) + a0.z * w(q[2]) + a0.w * w(q[3]) +
         a1.x * w(q[4]) + a1.y * w(q[5]) + a1.z * w(q[6]) + a1.w * w(q[7]);
}

// Dot product with the same FMA association the compiler produces for the expression in Dot8DequantizedWeights.
__device__ __forceinline__ float Dot8Weights(const float4& a0, const float4& a1, const float (&w)[8]) {
  float t = __fmul_rn(a0.y, w[1]);
  t = __fmaf_rn(a0.x, w[0], t);
  t = __fmaf_rn(a0.z, w[2], t);
  t = __fmaf_rn(a0.w, w[3], t);
  t = __fmaf_rn(a1.x, w[4], t);
  t = __fmaf_rn(a1.y, w[5], t);
  t = __fmaf_rn(a1.z, w[6], t);
  return __fmaf_rn(a1.w, w[7], t);
}

// bf16(code * scale) for 3-bit codes via packed bf16x2 math. Codes j and j + 4 share one 32-bit register: after
// aligning, code j sits in the top three mantissa bits of the low half (0x4100 | code << 4 == 8 + code) and code j + 4
// in the low three mantissa bits of the high half (0x4300 | code == 128 + code). Subtracting {12, 132} gives the exact
// centered code, and a single bf16 multiply rounds once, exactly like rounding the exact fp32 product.
__device__ __forceinline__ void DequantizeInt3x8Bf16(uint32_t w, __nv_bfloat16 scale, float (&out)[8]) {
  static constexpr uint32_t kLut = (0xf0 & 0xcc) | 0xaa;
  static constexpr uint32_t kCenterBits = 0x43044140u;
  const __nv_bfloat162 scale2 = __halves2bfloat162(scale, scale);
  const __nv_bfloat162 center2 = *reinterpret_cast<const __nv_bfloat162*>(&kCenterBits);
  const auto convert_pair = [&](uint32_t shifted, int lo_index) {
    uint32_t magic;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(magic) : "r"(shifted), "n"(0x00070070u), "n"(0x43004100u), "n"(kLut));
    const __nv_bfloat162 centered = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&magic), center2);
    const __nv_bfloat162 product = __hmul2(centered, scale2);
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(&product);
    out[lo_index] = __uint_as_float(bits << 16);
    out[lo_index + 4] = __uint_as_float(bits & 0xffff0000u);
  };
  convert_pair(w << 4, 0);
  convert_pair(w << 1, 1);
  convert_pair(w >> 2, 2);
  convert_pair(w >> 5, 3);
}

// Dequantizes 8 packed codes to weights rounded to T (matching Int3WeightElem in the scalar kernels).
template <typename T, int Bits>
__device__ __forceinline__ void DequantizeWeights8(uint32_t w_aligned, T raw_scale, float (&out)[8]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16> && Bits == 3) {
    DequantizeInt3x8Bf16(w_aligned, raw_scale, out);
  } else {
    float q[8];
    Unpack8CenteredCodesFromWord<Bits>(w_aligned, q);
    const float scale = static_cast<float>(raw_scale);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      out[j] = static_cast<float>(static_cast<T>(q[j] * scale));
    }
  }
}

template <typename T>
__device__ __forceinline__ void UnpackVec8ToFloat(const T* __restrict__ smem_ptr, float4& a0, float4& a1) {
  const uint4 raw = *reinterpret_cast<const uint4*>(smem_ptr);
  const T* vals = reinterpret_cast<const T*>(&raw);
  a0.x = static_cast<float>(vals[0]);
  a0.y = static_cast<float>(vals[1]);
  a0.z = static_cast<float>(vals[2]);
  a0.w = static_cast<float>(vals[3]);
  a1.x = static_cast<float>(vals[4]);
  a1.y = static_cast<float>(vals[5]);
  a1.z = static_cast<float>(vals[6]);
  a1.w = static_cast<float>(vals[7]);
}

template <int Bits>
__device__ __forceinline__ void Unpack8CenteredCodes(
    const uint8_t* __restrict__ row_ptr, int iter, int lane, float (&out_q)[8]) {
  const int word_idx = (Bits == 3) ? ((lane * 3) >> 2) : lane;
  const int bit_shift = (Bits == 3) ? ((lane * 24) & 31) : 0;
  const uint32_t w0 = LoadPackedCodeWord<Bits>(row_ptr, iter * (32 * Bits), word_idx);
  const uint32_t w_aligned = AlignPackedCodeWord<Bits>(w0, bit_shift);
  Unpack8CenteredCodesFromWord<Bits>(w_aligned, out_q);
}
template <typename T, int Bits>
__device__ __forceinline__ float Int3WeightElem(
    const Int3Projection& projection, size_t row, int logical_k, int block_size, int feature) {
  const size_t row_bytes = (static_cast<size_t>(logical_k) * Bits + 7) / 8;
  const size_t blocks = logical_k / block_size;
  const unsigned int code = LoadRowLocalPackedCode<Bits>(
      projection.weights + row * row_bytes, row_bytes, feature);
  int zero = 1 << (Bits - 1);
  if (projection.zeros) {
    const size_t zero_bytes = (blocks * Bits + 7) / 8;
    zero = static_cast<int>(LoadRowLocalPackedCode<Bits>(
        projection.zeros + row * zero_bytes, zero_bytes, feature / block_size));
  }
  const float scale = static_cast<float>(static_cast<const T*>(projection.scales)[row * blocks + feature / block_size]);
  return static_cast<float>(static_cast<T>((static_cast<int>(code) - zero) * scale));
}

template <typename T, int Bits>
__global__ void FusedFc1ScalarKernel(Int3MoeParams params) {
  const size_t total_routes = (params.total_routes_override > 0)
                                  ? static_cast<size_t>(params.total_routes_override)
                                  : (static_cast<size_t>(params.rows) * params.top_k);
  const size_t item = static_cast<size_t>(blockIdx.x) * 4 + threadIdx.x / 32;
  const size_t count = total_routes * params.intermediate;
  if (item >= count) return;
  const int lane = threadIdx.x % 32;
  const size_t route = item / params.intermediate;
  const int column = item % params.intermediate;
  const int expert = params.experts[route];
  if (expert < 0) return;
  const size_t weight_row = static_cast<size_t>(expert) * (2 * params.intermediate) + 2 * column;
  const int token = params.input_is_gathered
                        ? static_cast<int>(route)
                        : (params.source_route_ids ? params.source_route_ids[route]
                                                   : static_cast<int>(route / params.top_k));
  const auto* input = static_cast<const T*>(params.input) + static_cast<size_t>(token) * params.hidden;
  float gate = 0.0f;
  float up = 0.0f;
  for (int feature = lane; feature < params.hidden; feature += 32) {
    const float value = static_cast<float>(input[feature]);
    gate += value * Int3WeightElem<T, Bits>(params.fc1, weight_row, params.hidden, params.block_size, feature);
    up += value * Int3WeightElem<T, Bits>(params.fc1, weight_row + 1, params.hidden, params.block_size, feature);
  }
  gate = WarpReduceSum(gate);
  up = WarpReduceSum(up);
  if (lane == 0) {
    if (params.fc1.bias) {
      gate += static_cast<float>(static_cast<const T*>(params.fc1.bias)[weight_row]);
      up += static_cast<float>(static_cast<const T*>(params.fc1.bias)[weight_row + 1]);
    }
    gate = fminf(gate, params.limit);
    up = fminf(fmaxf(up, -params.limit), params.limit);
    static_cast<T*>(params.activation)[item] = static_cast<T>(
        (gate / (1.0f + expf(-params.alpha * gate))) * (up + params.beta));
  }
}

template <typename T, int Bits>
__global__ void Fc2RouteScalarKernel(Int3MoeParams params) {
  const size_t total_routes = (params.total_routes_override > 0)
                                  ? static_cast<size_t>(params.total_routes_override)
                                  : (static_cast<size_t>(params.rows) * params.top_k);
  const size_t item = static_cast<size_t>(blockIdx.x) * 4 + threadIdx.x / 32;
  if (item >= total_routes * params.hidden) return;
  const int lane = threadIdx.x % 32;
  const size_t route = item / params.hidden;
  const int column = item % params.hidden;
  const int expert = params.experts[route];
  if (expert < 0) return;
  const size_t weight_row = static_cast<size_t>(expert) * params.hidden + column;
  const auto* input = static_cast<const T*>(params.activation) + route * params.intermediate;
  float value = 0.0f;
  for (int feature = lane; feature < params.intermediate; feature += 32) {
    value += static_cast<float>(input[feature]) *
             Int3WeightElem<T, Bits>(params.fc2, weight_row, params.intermediate, params.block_size, feature);
  }
  value = WarpReduceSum(value);
  if (lane == 0) {
    if (params.fc2.bias) {
      const size_t orig_route =
          params.fc2_bias_route_ids ? static_cast<size_t>(params.fc2_bias_route_ids[route]) : route;
      const int bias_expert =
          params.fc2_bias_expert_indices ? params.fc2_bias_expert_indices[orig_route] : expert;
      const size_t bias_row = static_cast<size_t>(bias_expert) * params.hidden + column;
      value += static_cast<float>(static_cast<const T*>(params.fc2.bias)[bias_row]);
    }
    static_cast<T*>(params.fc2_partial)[route * params.hidden + column] = static_cast<T>(value);
  }
}

template <typename T, int Bits>
__global__ void Fc2AndFinalizeScalarKernel(Int3MoeParams params) {
  const size_t item = static_cast<size_t>(blockIdx.x) * 4 + threadIdx.x / 32;
  if (item >= static_cast<size_t>(params.rows) * params.hidden) return;
  const int lane = threadIdx.x % 32;
  const size_t token = item / params.hidden;
  const int column = item % params.hidden;
  float output = 0.0f;
  for (int selected = 0; selected < params.top_k; ++selected) {
    const size_t route = token * params.top_k + selected;
    const int expert = params.experts[route];
    if (expert < 0) continue;
    const size_t weight_row = static_cast<size_t>(expert) * params.hidden + column;
    const auto* input = static_cast<const T*>(params.activation) + route * params.intermediate;
    float value = 0.0f;
    for (int feature = lane; feature < params.intermediate; feature += 32) {
      value += static_cast<float>(input[feature]) *
               Int3WeightElem<T, Bits>(params.fc2, weight_row, params.intermediate, params.block_size, feature);
    }
    value = WarpReduceSum(value);
    if (lane == 0) {
      if (params.fc2.bias) value += static_cast<float>(static_cast<const T*>(params.fc2.bias)[weight_row]);
      value = static_cast<float>(static_cast<T>(value));
      const float scale = params.router_weights
                              ? static_cast<float>(static_cast<const T*>(params.router_weights)[token * params.num_experts + expert])
                              : params.routing_scales[route];
      output += value * scale;
    }
  }
  if (lane == 0) static_cast<T*>(params.output)[item] = static_cast<T>(output);
}

template <int Bits>
__device__ __forceinline__ void Unpack8CenteredCodes128(
    const uint8_t* __restrict__ row_ptr, int iter, int sub_lane, float (&out_q)[8]) {
  const int word_idx = (Bits == 3) ? ((sub_lane * 3) >> 2) : sub_lane;
  const int bit_shift = (Bits == 3) ? ((sub_lane * 24) & 31) : 0;
  const uint32_t w0 = LoadPackedCodeWord<Bits>(row_ptr, iter * (16 * Bits), word_idx);
  const uint32_t w_aligned = AlignPackedCodeWord<Bits>(w0, bit_shift);
  Unpack8CenteredCodesFromWord<Bits>(w_aligned, out_q);
}

template <typename T, int Bits, int BlockSize>
__global__ void __launch_bounds__(128, 7) FusedFc1FastVecKernel(Int3MoeParams params) {
  extern __shared__ uint4 s_raw[];
  T* s_in0 = reinterpret_cast<T*>(s_raw);
  int route0 = static_cast<int>(blockIdx.y);
  int route1 = -1;
  if (params.route_groups != nullptr) {
    const int2 grp = __ldg(&params.route_groups[blockIdx.y]);
    route0 = grp.x;
    route1 = grp.y;
    if (route0 < 0) return;
  }
  const int expert = __ldg(&params.experts[route0]);
  if (expert < 0) return;

  const int vec_count = params.hidden >> 3;
  const int token0 = params.input_is_gathered
                         ? route0
                         : (params.source_route_ids ? __ldg(&params.source_route_ids[route0])
                                                    : (route0 / params.top_k));
  const uint4* in_u4_0 =
      reinterpret_cast<const uint4*>(static_cast<const T*>(params.input) + static_cast<size_t>(token0) * params.hidden);
  for (int i = static_cast<int>(threadIdx.x); i < vec_count; i += 128) {
    s_raw[i] = __ldg(&in_u4_0[i]);
  }
  if (route1 >= 0) {
    const int token1 = params.input_is_gathered
                           ? route1
                           : (params.source_route_ids ? __ldg(&params.source_route_ids[route1])
                                                      : (route1 / params.top_k));
    const uint4* in_u4_1 = reinterpret_cast<const uint4*>(
        static_cast<const T*>(params.input) + static_cast<size_t>(token1) * params.hidden);
    uint4* s_raw1 = s_raw + vec_count;
    for (int i = static_cast<int>(threadIdx.x); i < vec_count; i += 128) {
      s_raw1[i] = __ldg(&in_u4_1[i]);
    }
  }
  __syncthreads();

  constexpr int kColsPerWarp = 4;
  constexpr int kRowsPerWarp = 8;
  constexpr int kColsPerBlock = 16;

  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col0 = static_cast<int>(blockIdx.x) * kColsPerBlock + warp_id * kColsPerWarp;
  if (col0 >= params.intermediate) return;

  const size_t row0 = static_cast<size_t>(expert) * (2 * params.intermediate) + 2 * col0;
  const size_t row_bytes = (static_cast<size_t>(params.hidden) * Bits) / 8;
  const size_t blocks = static_cast<size_t>(params.hidden) / BlockSize;

  constexpr int kBytesPerIter = 32 * Bits;
  constexpr int kBlocksPerIter = 256 / BlockSize;
  constexpr int kLaneBlockShift = (BlockSize == 32) ? 2 : ((BlockSize == 64) ? 3 : 4);
  const int word_idx = (Bits == 3) ? ((lane * 3) >> 2) : lane;
  const int bit_shift = (Bits == 3) ? ((lane * 24) & 31) : 0;
  const int lane_blk = lane >> kLaneBlockShift;

  const uint8_t* w_base = params.fc1.weights + row0 * row_bytes;
  const T* s_base = static_cast<const T*>(params.fc1.scales) + row0 * blocks + lane_blk;

  float acc0[kRowsPerWarp] = {0.0f};
  const int full_iters = params.hidden >> 8;

  if (route1 < 0) {
#pragma unroll 2
    for (int iter = 0; iter < full_iters; ++iter) {
      const int feature = (iter << 8) + (lane << 3);
      const int iter_byte_offset = iter * kBytesPerIter;
      const int scale_iter_offset = iter * kBlocksPerIter;
      uint32_t w0[kRowsPerWarp];
      T raw_s[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        w0[r] = LoadPackedCodeWord<Bits>(w_base + r * row_bytes, iter_byte_offset, word_idx);
        raw_s[r] = __ldg(&s_base[r * blocks + scale_iter_offset]);
      }
      float4 a0, a1;
      UnpackVec8ToFloat<T>(&s_in0[feature], a0, a1);
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const uint32_t w_aligned = AlignPackedCodeWord<Bits>(w0[r], bit_shift);
        float wq[8];
        DequantizeWeights8<T, Bits>(w_aligned, raw_s[r], wq);
        acc0[r] += Dot8Weights(a0, a1, wq);
      }
    }
  } else {
    float acc1[kRowsPerWarp] = {0.0f};
    const T* s_in1 = s_in0 + params.hidden;
#pragma unroll 2
    for (int iter = 0; iter < full_iters; ++iter) {
      const int feature = (iter << 8) + (lane << 3);
      const int iter_byte_offset = iter * kBytesPerIter;
      const int scale_iter_offset = iter * kBlocksPerIter;
      uint32_t w0[kRowsPerWarp];
      T raw_s[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        w0[r] = LoadPackedCodeWord<Bits>(w_base + r * row_bytes, iter_byte_offset, word_idx);
        raw_s[r] = __ldg(&s_base[r * blocks + scale_iter_offset]);
      }
      float4 a0_0, a1_0, a0_1, a1_1;
      UnpackVec8ToFloat<T>(&s_in0[feature], a0_0, a1_0);
      UnpackVec8ToFloat<T>(&s_in1[feature], a0_1, a1_1);
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const uint32_t w_aligned = AlignPackedCodeWord<Bits>(w0[r], bit_shift);
        float wq[8];
        DequantizeWeights8<T, Bits>(w_aligned, raw_s[r], wq);
        acc0[r] += Dot8Weights(a0_0, a1_0, wq);
        acc1[r] += Dot8Weights(a0_1, a1_1, wq);
      }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      acc1[r] = WarpReduceSum(acc1[r]);
    }
    if (lane < kColsPerWarp) {
      float gate = (lane == 0) ? acc1[0] : (lane == 1 ? acc1[2] : (lane == 2 ? acc1[4] : acc1[6]));
      float up = (lane == 0) ? acc1[1] : (lane == 1 ? acc1[3] : (lane == 2 ? acc1[5] : acc1[7]));
      if (params.fc1.bias) {
        const T* b_ptr = static_cast<const T*>(params.fc1.bias) + row0 + lane * 2;
        gate += static_cast<float>(b_ptr[0]);
        up += static_cast<float>(b_ptr[1]);
      }
      gate = fminf(gate, params.limit);
      up = fminf(fmaxf(up, -params.limit), params.limit);
      T* out_ptr1 = static_cast<T*>(params.activation) + static_cast<size_t>(route1) * params.intermediate + col0;
      out_ptr1[lane] = static_cast<T>((gate / (1.0f + expf(-params.alpha * gate))) * (up + params.beta));
    }
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    acc0[r] = WarpReduceSum(acc0[r]);
  }
  if (lane < kColsPerWarp) {
    float gate = (lane == 0) ? acc0[0] : (lane == 1 ? acc0[2] : (lane == 2 ? acc0[4] : acc0[6]));
    float up = (lane == 0) ? acc0[1] : (lane == 1 ? acc0[3] : (lane == 2 ? acc0[5] : acc0[7]));
    if (params.fc1.bias) {
      const T* b_ptr = static_cast<const T*>(params.fc1.bias) + row0 + lane * 2;
      gate += static_cast<float>(b_ptr[0]);
      up += static_cast<float>(b_ptr[1]);
    }
    gate = fminf(gate, params.limit);
    up = fminf(fmaxf(up, -params.limit), params.limit);
    T* out_ptr0 = static_cast<T*>(params.activation) + static_cast<size_t>(route0) * params.intermediate + col0;
    out_ptr0[lane] = static_cast<T>((gate / (1.0f + expf(-params.alpha * gate))) * (up + params.beta));
  }
}

template <typename T, int Bits, int BlockSize>
__global__ void __launch_bounds__(128, 6) Fc2RouteFastVecKernel(Int3MoeParams params) {
  extern __shared__ uint4 s_raw[];
  T* s_act0 = reinterpret_cast<T*>(s_raw);
  int route0 = static_cast<int>(blockIdx.y);
  int route1 = -1;
  if (params.route_groups != nullptr) {
    const int2 grp = __ldg(&params.route_groups[blockIdx.y]);
    route0 = grp.x;
    route1 = grp.y;
    if (route0 < 0) return;
  }
  const int exp_id = __ldg(&params.experts[route0]);
  if (exp_id < 0) return;

  const int vec_count = params.intermediate >> 3;
  const uint4* act_u4_0 = reinterpret_cast<const uint4*>(
      static_cast<const T*>(params.activation) + static_cast<size_t>(route0) * params.intermediate);
  for (int i = static_cast<int>(threadIdx.x); i < vec_count; i += 128) {
    s_raw[i] = __ldg(&act_u4_0[i]);
  }
  if (route1 >= 0) {
    const uint4* act_u4_1 = reinterpret_cast<const uint4*>(
        static_cast<const T*>(params.activation) + static_cast<size_t>(route1) * params.intermediate);
    uint4* s_raw1 = s_raw + vec_count;
    for (int i = static_cast<int>(threadIdx.x); i < vec_count; i += 128) {
      s_raw1[i] = __ldg(&act_u4_1[i]);
    }
  }
  __syncthreads();

  constexpr int kColsPerHalfWarp = 4;
  constexpr int kColsPerBlock = 32;

  const int half_warp_id = static_cast<int>(threadIdx.x) >> 4;
  const int sub_lane = static_cast<int>(threadIdx.x) & 15;
  const int col0 = static_cast<int>(blockIdx.x) * kColsPerBlock + half_warp_id * kColsPerHalfWarp;
  if (col0 >= params.hidden) return;
  const size_t w_row0 = static_cast<size_t>(exp_id) * params.hidden + col0;
  const size_t row_bytes = (static_cast<size_t>(params.intermediate) * Bits) / 8;
  const size_t blocks = static_cast<size_t>(params.intermediate) / BlockSize;

  constexpr int kBytesPerIter = 16 * Bits;
  constexpr int kBlocksPerIter = 128 / BlockSize;
  constexpr int kSubLaneBlockShift = (BlockSize == 32) ? 2 : ((BlockSize == 64) ? 3 : 4);
  const int word_idx = (Bits == 3) ? ((sub_lane * 3) >> 2) : sub_lane;
  const int bit_shift = (Bits == 3) ? ((sub_lane * 24) & 31) : 0;
  const int sub_lane_blk = sub_lane >> kSubLaneBlockShift;

  const uint8_t* w_base = params.fc2.weights + w_row0 * row_bytes;
  const T* s_base = static_cast<const T*>(params.fc2.scales) + w_row0 * blocks + sub_lane_blk;
  const int num_iters128 = params.intermediate >> 7;

  float v0[kColsPerHalfWarp] = {0.0f};
  if (route1 < 0) {
#pragma unroll 5
    for (int iter = 0; iter < num_iters128; ++iter) {
      const int feature = (iter << 7) + (sub_lane << 3);
      const int iter_byte_offset = iter * kBytesPerIter;
      const int scale_iter_offset = iter * kBlocksPerIter;
      uint32_t w0[kColsPerHalfWarp];
      T raw_s[kColsPerHalfWarp];
#pragma unroll
      for (int r = 0; r < kColsPerHalfWarp; ++r) {
        w0[r] = LoadPackedCodeWord<Bits>(w_base + r * row_bytes, iter_byte_offset, word_idx);
        raw_s[r] = __ldg(&s_base[r * blocks + scale_iter_offset]);
      }
      float4 a0, a1;
      UnpackVec8ToFloat<T>(&s_act0[feature], a0, a1);
#pragma unroll
      for (int r = 0; r < kColsPerHalfWarp; ++r) {
        const uint32_t w_aligned = AlignPackedCodeWord<Bits>(w0[r], bit_shift);
        float wq[8];
        DequantizeWeights8<T, Bits>(w_aligned, raw_s[r], wq);
        v0[r] += Dot8Weights(a0, a1, wq);
      }
    }
  } else {
    float v1[kColsPerHalfWarp] = {0.0f};
    const T* s_act1 = s_act0 + params.intermediate;
#pragma unroll 5
    for (int iter = 0; iter < num_iters128; ++iter) {
      const int feature = (iter << 7) + (sub_lane << 3);
      const int iter_byte_offset = iter * kBytesPerIter;
      const int scale_iter_offset = iter * kBlocksPerIter;
      uint32_t w0[kColsPerHalfWarp];
      T raw_s[kColsPerHalfWarp];
#pragma unroll
      for (int r = 0; r < kColsPerHalfWarp; ++r) {
        w0[r] = LoadPackedCodeWord<Bits>(w_base + r * row_bytes, iter_byte_offset, word_idx);
        raw_s[r] = __ldg(&s_base[r * blocks + scale_iter_offset]);
      }
      float4 a0_0, a1_0, a0_1, a1_1;
      UnpackVec8ToFloat<T>(&s_act0[feature], a0_0, a1_0);
      UnpackVec8ToFloat<T>(&s_act1[feature], a0_1, a1_1);
#pragma unroll
      for (int r = 0; r < kColsPerHalfWarp; ++r) {
        const uint32_t w_aligned = AlignPackedCodeWord<Bits>(w0[r], bit_shift);
        float wq[8];
        DequantizeWeights8<T, Bits>(w_aligned, raw_s[r], wq);
        v0[r] += Dot8Weights(a0_0, a1_0, wq);
        v1[r] += Dot8Weights(a0_1, a1_1, wq);
      }
    }
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
#pragma unroll
      for (int r = 0; r < kColsPerHalfWarp; ++r) {
        v1[r] += __shfl_down_sync(0xffffffffu, v1[r], d);
      }
    }
    if (sub_lane == 0) {
      if (params.fc2.bias) {
        const size_t orig_route1 =
            params.fc2_bias_route_ids ? static_cast<size_t>(__ldg(&params.fc2_bias_route_ids[route1]))
                                      : static_cast<size_t>(route1);
        const int bias_exp1 =
            params.fc2_bias_expert_indices ? __ldg(&params.fc2_bias_expert_indices[orig_route1]) : exp_id;
        const T* b_ptr = static_cast<const T*>(params.fc2.bias) + static_cast<size_t>(bias_exp1) * params.hidden + col0;
#pragma unroll
        for (int r = 0; r < kColsPerHalfWarp; ++r) {
          v1[r] += static_cast<float>(b_ptr[r]);
        }
      }
      T* part_ptr1 = static_cast<T*>(params.fc2_partial) + static_cast<size_t>(route1) * params.hidden + col0;
#pragma unroll
      for (int r = 0; r < kColsPerHalfWarp; ++r) {
        part_ptr1[r] = static_cast<T>(v1[r]);
      }
    }
  }

#pragma unroll
  for (int d = 8; d > 0; d >>= 1) {
#pragma unroll
    for (int r = 0; r < kColsPerHalfWarp; ++r) {
      v0[r] += __shfl_down_sync(0xffffffffu, v0[r], d);
    }
  }
  if (sub_lane == 0) {
    if (params.fc2.bias) {
      const size_t orig_route0 =
          params.fc2_bias_route_ids ? static_cast<size_t>(__ldg(&params.fc2_bias_route_ids[route0]))
                                    : static_cast<size_t>(route0);
      const int bias_exp0 =
          params.fc2_bias_expert_indices ? __ldg(&params.fc2_bias_expert_indices[orig_route0]) : exp_id;
      const T* b_ptr = static_cast<const T*>(params.fc2.bias) + static_cast<size_t>(bias_exp0) * params.hidden + col0;
#pragma unroll
      for (int r = 0; r < kColsPerHalfWarp; ++r) {
        v0[r] += static_cast<float>(b_ptr[r]);
      }
    }
    T* part_ptr0 = static_cast<T*>(params.fc2_partial) + static_cast<size_t>(route0) * params.hidden + col0;
#pragma unroll
    for (int r = 0; r < kColsPerHalfWarp; ++r) {
      part_ptr0[r] = static_cast<T>(v0[r]);
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(128) FinalizeRoutesVec8Kernel(Int3MoeParams params) {
  const size_t token = blockIdx.y;
  const int col = (static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x)) * 8;
  if (col >= params.hidden) return;

  const size_t route_base = token * params.top_k;
  const T* part_base = static_cast<const T*>(params.fc2_partial) + route_base * params.hidden + col;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int selected = 0; selected < params.top_k; ++selected) {
    const size_t route = route_base + selected;
    const float rscale = __ldg(&params.routing_scales[route]);
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(part_base + static_cast<size_t>(selected) * params.hidden));
    const T* vals = reinterpret_cast<const T*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] += static_cast<float>(vals[j]) * rscale;
    }
  }
  uint4 out_u4;
  T* out_vals = reinterpret_cast<T*>(&out_u4);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    out_vals[j] = static_cast<T>(acc[j]);
  }
  *reinterpret_cast<uint4*>(static_cast<T*>(params.output) + token * params.hidden + col) = out_u4;
}

template <typename T>
__device__ __forceinline__ void UnpackVec8ToFloat4Pair(const uint4& u, float4& a0, float4& a1) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    a0 = make_float4(f0.x, f0.y, f1.x, f1.y);
    a1 = make_float4(f2.x, f2.y, f3.x, f3.y);
  } else {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
    a0 = make_float4(f0.x, f0.y, f1.x, f1.y);
    a1 = make_float4(f2.x, f2.y, f3.x, f3.y);
  }
}

template <typename T, int Bits>
__global__ void __launch_bounds__(256) FusedFc1FastKernel(Int3MoeParams params) {
  extern __shared__ float s_input[];
  const size_t route = blockIdx.y;
  const int expert = __ldg(&params.experts[route]);
  if (expert < 0) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col0 = static_cast<int>(blockIdx.x) * 16 + warp_id * 2;
  const size_t token = params.input_is_gathered
                           ? route
                           : (params.source_route_ids ? static_cast<size_t>(__ldg(&params.source_route_ids[route]))
                                                      : (route / params.top_k));
  const T* in_row = static_cast<const T*>(params.input) + token * params.hidden;
  for (int i = threadIdx.x; i < params.hidden; i += 256) {
    s_input[i] = static_cast<float>(__ldg(&in_row[i]));
  }
  __syncthreads();
  if (col0 >= params.intermediate) return;
  const bool has_col1 = (col0 + 1) < params.intermediate;

  const size_t row0 = static_cast<size_t>(expert) * (2 * params.intermediate) + 2 * col0;
  const size_t row_bytes = (static_cast<size_t>(params.hidden) * Bits) / 8;
  const size_t blocks = static_cast<size_t>(params.hidden) / params.block_size;
  const uint8_t* w_g0 = params.fc1.weights + row0 * row_bytes;
  const uint8_t* w_u0 = w_g0 + row_bytes;
  const uint8_t* w_g1 = has_col1 ? (w_u0 + row_bytes) : w_g0;
  const uint8_t* w_u1 = has_col1 ? (w_g1 + row_bytes) : w_u0;
  const T* s_g0 = static_cast<const T*>(params.fc1.scales) + row0 * blocks;
  const T* s_u0 = s_g0 + blocks;
  const T* s_g1 = has_col1 ? (s_u0 + blocks) : s_g0;
  const T* s_u1 = has_col1 ? (s_g1 + blocks) : s_u0;

  float gate0 = 0.0f, up0 = 0.0f, gate1 = 0.0f, up1 = 0.0f;
  const int full_iters = params.hidden / 256;
  for (int iter = 0, feature = lane * 8; iter < full_iters; ++iter, feature += 256) {
    const float4 a0 = *reinterpret_cast<const float4*>(&s_input[feature]);
    const float4 a1 = *reinterpret_cast<const float4*>(&s_input[feature + 4]);
    const int blk = feature / params.block_size;
    float q[8];

    Unpack8CenteredCodes<Bits>(w_g0, iter, lane, q);
    gate0 += Dot8DequantizedWeights<T>(a0, a1, q, static_cast<float>(__ldg(&s_g0[blk])));

    Unpack8CenteredCodes<Bits>(w_u0, iter, lane, q);
    up0 += Dot8DequantizedWeights<T>(a0, a1, q, static_cast<float>(__ldg(&s_u0[blk])));

    if (has_col1) {
      Unpack8CenteredCodes<Bits>(w_g1, iter, lane, q);
      gate1 += Dot8DequantizedWeights<T>(a0, a1, q, static_cast<float>(__ldg(&s_g1[blk])));

      Unpack8CenteredCodes<Bits>(w_u1, iter, lane, q);
      up1 += Dot8DequantizedWeights<T>(a0, a1, q, static_cast<float>(__ldg(&s_u1[blk])));
    }
  }
  gate0 = WarpReduceSum(gate0);
  up0 = WarpReduceSum(up0);
  gate1 = WarpReduceSum(gate1);
  up1 = WarpReduceSum(up1);
  if (lane == 0) {
    if (params.fc1.bias) {
      const T* b_ptr = static_cast<const T*>(params.fc1.bias) + row0;
      gate0 += static_cast<float>(b_ptr[0]);
      up0 += static_cast<float>(b_ptr[1]);
      if (has_col1) {
        gate1 += static_cast<float>(b_ptr[2]);
        up1 += static_cast<float>(b_ptr[3]);
      }
    }
    gate0 = fminf(gate0, params.limit);
    up0 = fminf(fmaxf(up0, -params.limit), params.limit);
    T* out_ptr = static_cast<T*>(params.activation) + route * params.intermediate + col0;
    out_ptr[0] = static_cast<T>((gate0 / (1.0f + expf(-params.alpha * gate0))) * (up0 + params.beta));
    if (has_col1) {
      gate1 = fminf(gate1, params.limit);
      up1 = fminf(fmaxf(up1, -params.limit), params.limit);
      out_ptr[1] = static_cast<T>((gate1 / (1.0f + expf(-params.alpha * gate1))) * (up1 + params.beta));
    }
  }
}

template <typename T, int Bits>
__global__ void __launch_bounds__(256) Fc2RouteFastKernel(Int3MoeParams params) {
  extern __shared__ float s_act[];
  const size_t route = blockIdx.y;
  const int exp_id = __ldg(&params.experts[route]);
  if (exp_id < 0) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half_id = lane >> 4;
  const int sub_lane = lane & 15;
  // Each 16-lane half-warp computes 2 adjacent columns (4 columns per warp, 32 columns per CTA)
  const int col0 = static_cast<int>(blockIdx.x) * 32 + warp_id * 4 + half_id * 2;

  const T* act_row = static_cast<const T*>(params.activation) + route * params.intermediate;
  for (int i = threadIdx.x; i < params.intermediate; i += 256) {
    s_act[i] = static_cast<float>(__ldg(&act_row[i]));
  }
  __syncthreads();
  if (col0 >= params.hidden) return;
  const bool has_col1 = (col0 + 1) < params.hidden;

  const size_t w_row0 = static_cast<size_t>(exp_id) * params.hidden + col0;
  const size_t row_bytes = (static_cast<size_t>(params.intermediate) * Bits) / 8;
  const size_t blocks = static_cast<size_t>(params.intermediate) / params.block_size;
  const uint8_t* w0_ptr = params.fc2.weights + w_row0 * row_bytes;
  const uint8_t* w1_ptr = has_col1 ? (w0_ptr + row_bytes) : w0_ptr;
  const T* s0_ptr = static_cast<const T*>(params.fc2.scales) + w_row0 * blocks;
  const T* s1_ptr = has_col1 ? (s0_ptr + blocks) : s0_ptr;
  const int num_iters128 = params.intermediate / 128;

  float v0 = 0.0f;
  float v1 = 0.0f;
  for (int iter = 0, feature = sub_lane * 8; iter < num_iters128; ++iter, feature += 128) {
    const float4 a0 = *reinterpret_cast<const float4*>(&s_act[feature]);
    const float4 a1 = *reinterpret_cast<const float4*>(&s_act[feature + 4]);
    const int blk = feature / params.block_size;
    float q[8];

    Unpack8CenteredCodes128<Bits>(w0_ptr, iter, sub_lane, q);
    v0 += Dot8DequantizedWeights<T>(a0, a1, q, static_cast<float>(__ldg(&s0_ptr[blk])));

    if (has_col1) {
      Unpack8CenteredCodes128<Bits>(w1_ptr, iter, sub_lane, q);
      v1 += Dot8DequantizedWeights<T>(a0, a1, q, static_cast<float>(__ldg(&s1_ptr[blk])));
    }
  }
#pragma unroll
  for (int d = 8; d > 0; d >>= 1) {
    v0 += __shfl_down_sync(0xffffffffu, v0, d);
    v1 += __shfl_down_sync(0xffffffffu, v1, d);
  }
  if (sub_lane == 0) {
    if (params.fc2.bias) {
      const size_t orig_route =
          params.fc2_bias_route_ids ? static_cast<size_t>(__ldg(&params.fc2_bias_route_ids[route])) : route;
      const int bias_exp_id =
          params.fc2_bias_expert_indices ? __ldg(&params.fc2_bias_expert_indices[orig_route]) : exp_id;
      const T* b_ptr = static_cast<const T*>(params.fc2.bias) + static_cast<size_t>(bias_exp_id) * params.hidden + col0;
      v0 += static_cast<float>(b_ptr[0]);
      if (has_col1) v1 += static_cast<float>(b_ptr[1]);
    }
    T* part_ptr = static_cast<T*>(params.fc2_partial) + route * params.hidden + col0;
    part_ptr[0] = static_cast<T>(v0);
    if (has_col1) part_ptr[1] = static_cast<T>(v1);
  }
}

template <typename T>
__global__ void __launch_bounds__(256) FinalizeRoutesFastKernel(Int3MoeParams params) {
  const size_t token = blockIdx.y;
  const int col = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (col >= params.hidden) return;

  const size_t route_base = token * params.top_k;
  const T* part_base = static_cast<const T*>(params.fc2_partial) + route_base * params.hidden + col;
  float acc = 0.0f;
  for (int selected = 0; selected < params.top_k; ++selected) {
    const size_t route = route_base + selected;
    const float rscale =
        params.router_weights
            ? static_cast<float>(static_cast<const T*>(params.router_weights)[token * params.num_experts + __ldg(&params.experts[route])])
            : __ldg(&params.routing_scales[route]);
    acc += static_cast<float>(__ldg(&part_base[static_cast<size_t>(selected) * params.hidden])) * rscale;
  }
  static_cast<T*>(params.output)[token * params.hidden + col] = static_cast<T>(acc);
}

template <typename T>
__global__ void CheckInt3ContentKernel(Int3Projection projection, size_t rows, int logical_k,
                                       int block_size, int* invalid) {
  const size_t blocks = logical_k / block_size;
  const size_t count = rows * blocks;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const float scale = static_cast<float>(static_cast<const T*>(projection.scales)[index]);
    if (!isfinite(scale) || scale < 0) atomicExch(invalid, 1);
    if (projection.zeros && projection.bits == 3) {
      const size_t bytes = (blocks * 3 + 7) / 8;
      const auto* row = projection.zeros + (index / blocks) * bytes;
      if (LoadRowLocalPackedCode<3>(row, bytes, index % blocks) != 4) atomicExch(invalid, 1);
      const int used_bits = (blocks * 3) % 8;
      if (index % blocks == 0 && used_bits && (row[bytes - 1] >> used_bits) != 0) {
        atomicExch(invalid, 1);
      }
    }
  }
}

template <int kGroupRows>
__global__ void __launch_bounds__(512) BuildInt3ExpertTilesKernel(
    const int* __restrict__ experts, int total_routes, int num_experts,
    int* __restrict__ sorted_routes, Int3ExpertTileDesc* __restrict__ tile_descs, int* __restrict__ num_tiles_out) {
  __shared__ int s_counts[512];
  __shared__ int s_offsets[512];
  __shared__ int s_tile_offsets[512];
  __shared__ int s_write_pos[512];

  const int tid = threadIdx.x;
  s_counts[tid] = 0;
  __syncthreads();

  for (int r = tid; r < total_routes; r += 512) {
    const int e = __ldg(&experts[r]);
    if (e >= 0 && e < num_experts) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int run_off = 0;
    int run_tile = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int c = s_counts[e];
      s_offsets[e] = run_off;
      s_write_pos[e] = run_off;
      s_tile_offsets[e] = run_tile;
      run_off += c;
      run_tile += (c + kGroupRows - 1) / kGroupRows;
    }
    *num_tiles_out = run_tile;
  }
  __syncthreads();

  for (int r = tid; r < total_routes; r += 512) {
    const int e = __ldg(&experts[r]);
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&s_write_pos[e], 1);
      sorted_routes[pos] = r;
    }
  }
  if (tid < num_experts) {
    const int c = s_counts[tid];
    const int num_t = (c + kGroupRows - 1) / kGroupRows;
    const int base_start = s_offsets[tid];
    const int base_tile = s_tile_offsets[tid];
    for (int t = 0; t < num_t; ++t) {
      const int rem = c - t * kGroupRows;
      tile_descs[base_tile + t] =
          Int3ExpertTileDesc{tid, base_start + t * kGroupRows, rem < kGroupRows ? rem : kGroupRows};
    }
  }
}

template <typename T, int Bits, int kLanes>
__device__ __forceinline__ void LoadGroupedWeights8(
    const uint8_t* row, int iteration, int lane, T scale, float (&weights)[8]) {
  const int word_index = Bits == 3 ? (lane * 3) >> 2 : lane;
  const int bit_shift = Bits == 3 ? (lane * 24) & 31 : 0;
  const uint32_t packed = LoadPackedCodeWord<Bits>(row, iteration * (kLanes * Bits), word_index);
  DequantizeWeights8<T, Bits>(AlignPackedCodeWord<Bits>(packed, bit_shift), scale, weights);
}

template <typename T, int Bits, int kGroupRows>
__global__ void __launch_bounds__(256, 4) FusedFc1GroupedFastKernel(
    Int3MoeParams params, const int* __restrict__ sorted_routes,
    const Int3ExpertTileDesc* __restrict__ tile_descs, const int* __restrict__ num_tiles_ptr) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= __ldg(num_tiles_ptr)) return;
  const Int3ExpertTileDesc desc = tile_descs[tile_idx];
  const int expert = desc.expert;
  const int count = desc.count;

  __shared__ int s_routes[kGroupRows];
  extern __shared__ char smem_raw[];
  T* s_input = reinterpret_cast<T*>(smem_raw);

  if (threadIdx.x < count) {
    s_routes[threadIdx.x] = __ldg(&sorted_routes[desc.start_idx + threadIdx.x]);
  }
  __syncthreads();

  const int vec_len = params.hidden / 8;
  for (int r = 0; r < count; ++r) {
    const size_t route = static_cast<size_t>(s_routes[r]);
    const size_t token = params.input_is_gathered
                             ? route
                             : (params.source_route_ids ? static_cast<size_t>(__ldg(&params.source_route_ids[route]))
                                                        : (route / params.top_k));
    const uint4* in_row4 = reinterpret_cast<const uint4*>(static_cast<const T*>(params.input) + token * params.hidden);
    uint4* s_row4 = reinterpret_cast<uint4*>(s_input + static_cast<size_t>(r) * params.hidden);
    for (int v = threadIdx.x; v < vec_len; v += 256) {
      s_row4[v] = __ldg(&in_row4[v]);
    }
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col0 = static_cast<int>(blockIdx.x) * 16 + warp_id * 2;
  if (col0 >= params.intermediate) return;
  const bool has_col1 = (col0 + 1) < params.intermediate;

  const int block_shift = __ffs(params.block_size) - 1;
  const size_t row0 = static_cast<size_t>(expert) * (2 * params.intermediate) + 2 * col0;
  const size_t row_bytes = (static_cast<size_t>(params.hidden) * Bits) / 8;
  const size_t blocks = static_cast<size_t>(params.hidden >> block_shift);
  const uint8_t* w_g0 = params.fc1.weights + row0 * row_bytes;
  const uint8_t* w_u0 = w_g0 + row_bytes;
  const uint8_t* w_g1 = has_col1 ? (w_u0 + row_bytes) : w_g0;
  const uint8_t* w_u1 = has_col1 ? (w_g1 + row_bytes) : w_u0;
  const T* s_g0 = static_cast<const T*>(params.fc1.scales) + row0 * blocks;
  const T* s_u0 = s_g0 + blocks;
  const T* s_g1 = has_col1 ? (s_u0 + blocks) : s_g0;
  const T* s_u1 = has_col1 ? (s_g1 + blocks) : s_u0;

  float gate0[kGroupRows]{};
  float up0[kGroupRows]{};
  float gate1[kGroupRows]{};
  float up1[kGroupRows]{};

  const int full_iters = params.hidden >> 8;
  for (int iter = 0, feature = lane * 8; iter < full_iters; ++iter, feature += 256) {
    const int blk = feature >> block_shift;
    float q_g0[8], q_u0[8], q_g1[8], q_u1[8];
    LoadGroupedWeights8<T, Bits, 32>(w_g0, iter, lane, __ldg(&s_g0[blk]), q_g0);
    LoadGroupedWeights8<T, Bits, 32>(w_u0, iter, lane, __ldg(&s_u0[blk]), q_u0);
    if (has_col1) {
      LoadGroupedWeights8<T, Bits, 32>(w_g1, iter, lane, __ldg(&s_g1[blk]), q_g1);
      LoadGroupedWeights8<T, Bits, 32>(w_u1, iter, lane, __ldg(&s_u1[blk]), q_u1);
    }
#pragma unroll
    for (int r = 0; r < kGroupRows; ++r) {
      if (r < count) {
        const uint4 u = *reinterpret_cast<const uint4*>(&s_input[static_cast<size_t>(r) * params.hidden + feature]);
        float4 a0, a1;
        UnpackVec8ToFloat4Pair<T>(u, a0, a1);
        gate0[r] += a0.x * q_g0[0] + a0.y * q_g0[1] + a0.z * q_g0[2] + a0.w * q_g0[3] +
                    a1.x * q_g0[4] + a1.y * q_g0[5] + a1.z * q_g0[6] + a1.w * q_g0[7];
        up0[r] += a0.x * q_u0[0] + a0.y * q_u0[1] + a0.z * q_u0[2] + a0.w * q_u0[3] +
                  a1.x * q_u0[4] + a1.y * q_u0[5] + a1.z * q_u0[6] + a1.w * q_u0[7];
        if (has_col1) {
          gate1[r] += a0.x * q_g1[0] + a0.y * q_g1[1] + a0.z * q_g1[2] + a0.w * q_g1[3] +
                      a1.x * q_g1[4] + a1.y * q_g1[5] + a1.z * q_g1[6] + a1.w * q_g1[7];
          up1[r] += a0.x * q_u1[0] + a0.y * q_u1[1] + a0.z * q_u1[2] + a0.w * q_u1[3] +
                    a1.x * q_u1[4] + a1.y * q_u1[5] + a1.z * q_u1[6] + a1.w * q_u1[7];
        }
      }
    }
  }

  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  if (lane == 0 && params.fc1.bias) {
    const T* b_ptr = static_cast<const T*>(params.fc1.bias) + row0;
    b0 = static_cast<float>(b_ptr[0]);
    b1 = static_cast<float>(b_ptr[1]);
    if (has_col1) {
      b2 = static_cast<float>(b_ptr[2]);
      b3 = static_cast<float>(b_ptr[3]);
    }
  }

#pragma unroll
  for (int r = 0; r < kGroupRows; ++r) {
    if (r < count) {
      float g0 = WarpReduceSum(gate0[r]);
      float u0 = WarpReduceSum(up0[r]);
      float g1 = WarpReduceSum(gate1[r]);
      float u1 = WarpReduceSum(up1[r]);
      if (lane == 0) {
        g0 = fminf(g0 + b0, params.limit);
        u0 = fminf(fmaxf(u0 + b1, -params.limit), params.limit);
        const size_t route = static_cast<size_t>(s_routes[r]);
        T* out_ptr = static_cast<T*>(params.activation) + route * params.intermediate + col0;
        out_ptr[0] = static_cast<T>((g0 / (1.0f + expf(-params.alpha * g0))) * (u0 + params.beta));
        if (has_col1) {
          g1 = fminf(g1 + b2, params.limit);
          u1 = fminf(fmaxf(u1 + b3, -params.limit), params.limit);
          out_ptr[1] = static_cast<T>((g1 / (1.0f + expf(-params.alpha * g1))) * (u1 + params.beta));
        }
      }
    }
  }
}

template <typename T, int Bits, int kGroupRows>
__global__ void __launch_bounds__(256, 3) Fc2GroupedFastKernel(
    Int3MoeParams params, const int* __restrict__ sorted_routes,
    const Int3ExpertTileDesc* __restrict__ tile_descs, const int* __restrict__ num_tiles_ptr) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= __ldg(num_tiles_ptr)) return;
  const Int3ExpertTileDesc desc = tile_descs[tile_idx];
  const int exp_id = desc.expert;
  const int count = desc.count;

  __shared__ int s_routes[kGroupRows];
  extern __shared__ uint4 s_act_raw[];
  T* s_act = reinterpret_cast<T*>(s_act_raw);

  if (threadIdx.x < count) {
    s_routes[threadIdx.x] = __ldg(&sorted_routes[desc.start_idx + threadIdx.x]);
  }
  __syncthreads();

  const int vec_len = params.intermediate / 8;
  for (int r = 0; r < count; ++r) {
    const size_t route = static_cast<size_t>(s_routes[r]);
    const uint4* act_row4 =
        reinterpret_cast<const uint4*>(static_cast<const T*>(params.activation) + route * params.intermediate);
    uint4* s_row4 = reinterpret_cast<uint4*>(s_act + static_cast<size_t>(r) * params.intermediate);
    for (int v = threadIdx.x; v < vec_len; v += 256) {
      s_row4[v] = __ldg(&act_row4[v]);
    }
  }
  __syncthreads();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half_id = lane >> 4;
  const int sub_lane = lane & 15;
  const int col0 = static_cast<int>(blockIdx.x) * 64 + warp_id * 8 + half_id * 4;
  if (col0 >= params.hidden) return;
  const bool has_col1 = (col0 + 1) < params.hidden;
  const bool has_col2 = (col0 + 2) < params.hidden;
  const bool has_col3 = (col0 + 3) < params.hidden;

  const int block_shift = __ffs(params.block_size) - 1;
  const size_t w_row0 = static_cast<size_t>(exp_id) * params.hidden + col0;
  const size_t row_bytes = (static_cast<size_t>(params.intermediate) * Bits) / 8;
  const size_t blocks = static_cast<size_t>(params.intermediate >> block_shift);
  const uint8_t* w0_ptr = params.fc2.weights + w_row0 * row_bytes;
  const uint8_t* w1_ptr = has_col1 ? (w0_ptr + row_bytes) : w0_ptr;
  const uint8_t* w2_ptr = has_col2 ? (w1_ptr + row_bytes) : w0_ptr;
  const uint8_t* w3_ptr = has_col3 ? (w2_ptr + row_bytes) : w0_ptr;
  const T* s0_ptr = static_cast<const T*>(params.fc2.scales) + w_row0 * blocks;
  const T* s1_ptr = has_col1 ? (s0_ptr + blocks) : s0_ptr;
  const T* s2_ptr = has_col2 ? (s1_ptr + blocks) : s0_ptr;
  const T* s3_ptr = has_col3 ? (s2_ptr + blocks) : s0_ptr;
  const int num_iters128 = params.intermediate >> 7;

  float v0[kGroupRows]{};
  float v1[kGroupRows]{};
  float v2[kGroupRows]{};
  float v3[kGroupRows]{};
  for (int iter = 0, feature = sub_lane * 8; iter < num_iters128; ++iter, feature += 128) {
    const int blk = feature >> block_shift;
    float q0[8], q1[8];
    LoadGroupedWeights8<T, Bits, 16>(w0_ptr, iter, sub_lane, __ldg(&s0_ptr[blk]), q0);
    if (has_col1) {
      LoadGroupedWeights8<T, Bits, 16>(w1_ptr, iter, sub_lane, __ldg(&s1_ptr[blk]), q1);
    }
#pragma unroll
    for (int r = 0; r < kGroupRows; ++r) {
      if (r < count) {
        const T* row_act = s_act + static_cast<size_t>(r) * params.intermediate + feature;
        float4 a0, a1;
        UnpackVec8ToFloat4Pair<T>(*reinterpret_cast<const uint4*>(row_act), a0, a1);
        v0[r] += a0.x * q0[0] + a0.y * q0[1] + a0.z * q0[2] + a0.w * q0[3] +
                 a1.x * q0[4] + a1.y * q0[5] + a1.z * q0[6] + a1.w * q0[7];
        if (has_col1) {
          v1[r] += a0.x * q1[0] + a0.y * q1[1] + a0.z * q1[2] + a0.w * q1[3] +
                   a1.x * q1[4] + a1.y * q1[5] + a1.z * q1[6] + a1.w * q1[7];
        }
      }
    }
    if (has_col2) {
      LoadGroupedWeights8<T, Bits, 16>(w2_ptr, iter, sub_lane, __ldg(&s2_ptr[blk]), q0);
      if (has_col3) {
        LoadGroupedWeights8<T, Bits, 16>(w3_ptr, iter, sub_lane, __ldg(&s3_ptr[blk]), q1);
      }
#pragma unroll
      for (int r = 0; r < kGroupRows; ++r) {
        if (r < count) {
          const T* row_act = s_act + static_cast<size_t>(r) * params.intermediate + feature;
          float4 a0, a1;
          UnpackVec8ToFloat4Pair<T>(*reinterpret_cast<const uint4*>(row_act), a0, a1);
          v2[r] += a0.x * q0[0] + a0.y * q0[1] + a0.z * q0[2] + a0.w * q0[3] +
                   a1.x * q0[4] + a1.y * q0[5] + a1.z * q0[6] + a1.w * q0[7];
          if (has_col3) {
            v3[r] += a0.x * q1[0] + a0.y * q1[1] + a0.z * q1[2] + a0.w * q1[3] +
                     a1.x * q1[4] + a1.y * q1[5] + a1.z * q1[6] + a1.w * q1[7];
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kGroupRows; ++r) {
    if (r < count) {
      float sum0 = v0[r], sum1 = v1[r], sum2 = v2[r], sum3 = v3[r];
#pragma unroll
      for (int d = 8; d > 0; d >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, d);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, d);
        sum2 += __shfl_down_sync(0xffffffffu, sum2, d);
        sum3 += __shfl_down_sync(0xffffffffu, sum3, d);
      }
      if (sub_lane == 0) {
        const size_t route = static_cast<size_t>(s_routes[r]);
        if (params.fc2.bias) {
          const size_t orig_route =
              params.fc2_bias_route_ids ? static_cast<size_t>(__ldg(&params.fc2_bias_route_ids[route])) : route;
          const int bias_exp_id =
              params.fc2_bias_expert_indices ? __ldg(&params.fc2_bias_expert_indices[orig_route]) : exp_id;
          const T* b_ptr =
              static_cast<const T*>(params.fc2.bias) + static_cast<size_t>(bias_exp_id) * params.hidden + col0;
          sum0 += static_cast<float>(b_ptr[0]);
          if (has_col1) sum1 += static_cast<float>(b_ptr[1]);
          if (has_col2) sum2 += static_cast<float>(b_ptr[2]);
          if (has_col3) sum3 += static_cast<float>(b_ptr[3]);
        }
        T* part_ptr = static_cast<T*>(params.fc2_partial) + route * params.hidden + col0;
        part_ptr[0] = static_cast<T>(sum0);
        if (has_col1) part_ptr[1] = static_cast<T>(sum1);
        if (has_col2) part_ptr[2] = static_cast<T>(sum2);
        if (has_col3) part_ptr[3] = static_cast<T>(sum3);
      }
    }
  }
}

template <typename T>
cudaError_t LaunchInt3Typed(const Int3MoeParams& params, cudaStream_t stream,
                            bool* used_grouped = nullptr, bool* used_tensor_core = nullptr) {
  if (used_grouped != nullptr) *used_grouped = false;
  if (used_tensor_core != nullptr) *used_tensor_core = false;
  const size_t total_routes = (params.total_routes_override > 0)
                                  ? static_cast<size_t>(params.total_routes_override)
                                  : (static_cast<size_t>(params.rows) * params.top_k);
  const size_t fc1_smem = static_cast<size_t>(params.hidden) * sizeof(float);
  const size_t fc2_smem = static_cast<size_t>(params.intermediate) * sizeof(float);
  const Int3DecodeKernel kernel = SelectInt3DecodeKernel(params);

  if (kernel != Int3DecodeKernel::kScalar) {
    if (kernel == Int3DecodeKernel::kGrouped) {
      const auto launch_grouped = [&]<int kGroupRows>() -> cudaError_t {
        if (used_grouped != nullptr) *used_grouped = true;
        const size_t grouped_fc1_smem = static_cast<size_t>(kGroupRows) * params.hidden * sizeof(T);
        const size_t grouped_fc2_smem = static_cast<size_t>(kGroupRows) * params.intermediate * sizeof(T);
        const auto configure_dynamic_smem = [&](auto grouped_kernel, size_t dynamic_bytes) {
          if (dynamic_bytes + kGroupRows * sizeof(int) <= 48 * 1024) {
            return cudaSuccess;
          }
          return cudaFuncSetAttribute(grouped_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(params.grouped_shared_memory_limit - kGroupRows * sizeof(int)));
        };
        cudaError_t shared_status = cudaSuccess;
        if (params.fc1.bits == 2) {
          shared_status = configure_dynamic_smem(FusedFc1GroupedFastKernel<T, 2, kGroupRows>, grouped_fc1_smem);
        } else if (params.fc1.bits == 3) {
          shared_status = configure_dynamic_smem(FusedFc1GroupedFastKernel<T, 3, kGroupRows>, grouped_fc1_smem);
        } else {
          shared_status = configure_dynamic_smem(FusedFc1GroupedFastKernel<T, 4, kGroupRows>, grouped_fc1_smem);
        }
        if (shared_status != cudaSuccess) return shared_status;
        if (params.fc2.bits == 2) {
          shared_status = configure_dynamic_smem(Fc2GroupedFastKernel<T, 2, kGroupRows>, grouped_fc2_smem);
        } else if (params.fc2.bits == 3) {
          shared_status = configure_dynamic_smem(Fc2GroupedFastKernel<T, 3, kGroupRows>, grouped_fc2_smem);
        } else {
          shared_status = configure_dynamic_smem(Fc2GroupedFastKernel<T, 4, kGroupRows>, grouped_fc2_smem);
        }
        if (shared_status != cudaSuccess) return shared_status;
        static const bool grouped_carveout_set = []() {
          (void)cudaFuncSetAttribute(FusedFc1GroupedFastKernel<T, 2, kGroupRows>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
          (void)cudaFuncSetAttribute(FusedFc1GroupedFastKernel<T, 3, kGroupRows>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
          (void)cudaFuncSetAttribute(FusedFc1GroupedFastKernel<T, 4, kGroupRows>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
          (void)cudaFuncSetAttribute(Fc2GroupedFastKernel<T, 2, kGroupRows>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
          (void)cudaFuncSetAttribute(Fc2GroupedFastKernel<T, 3, kGroupRows>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
          (void)cudaFuncSetAttribute(Fc2GroupedFastKernel<T, 4, kGroupRows>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
          (void)cudaGetLastError();
          return true;
        }();
        (void)grouped_carveout_set;
        const int total_r = static_cast<int>(total_routes);
        const int max_tiles = total_r / kGroupRows + std::min<int>(total_r, params.num_experts);
        int* sorted_routes = params.grouped_workspace;
        int* num_tiles_dev = sorted_routes + total_r;
        auto* tile_descs = reinterpret_cast<Int3ExpertTileDesc*>(num_tiles_dev + 4);

        BuildInt3ExpertTilesKernel<kGroupRows><<<1, 512, 0, stream>>>(
            params.experts, total_r, params.num_experts, sorted_routes, tile_descs, num_tiles_dev);
        auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;

        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          cudaError_t tc_status = cudaSuccess;
          if (int3_tc::TryLaunchBf16Grouped(params, sorted_routes, tile_descs, num_tiles_dev, max_tiles, stream,
                                            tc_status)) {
            if (tc_status != cudaSuccess) return tc_status;
            if (used_tensor_core != nullptr) *used_tensor_core = true;
            if (params.output != nullptr) {
              const dim3 fin_grid(static_cast<unsigned>((params.hidden + 255) / 256), static_cast<unsigned>(params.rows));
              FinalizeRoutesFastKernel<T><<<fin_grid, 256, 0, stream>>>(params);
              return cudaGetLastError();
            }
            return cudaSuccess;
          }
        }

        const dim3 fc1_grid(static_cast<unsigned>((params.intermediate + 15) / 16), static_cast<unsigned>(max_tiles));
        if (params.fc1.bits == 2) {
          FusedFc1GroupedFastKernel<T, 2, kGroupRows><<<fc1_grid, 256, grouped_fc1_smem, stream>>>(
              params, sorted_routes, tile_descs, num_tiles_dev);
        } else if (params.fc1.bits == 3) {
          FusedFc1GroupedFastKernel<T, 3, kGroupRows><<<fc1_grid, 256, grouped_fc1_smem, stream>>>(
              params, sorted_routes, tile_descs, num_tiles_dev);
        } else {
          FusedFc1GroupedFastKernel<T, 4, kGroupRows><<<fc1_grid, 256, grouped_fc1_smem, stream>>>(
              params, sorted_routes, tile_descs, num_tiles_dev);
        }
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;

        const dim3 fc2_grid(static_cast<unsigned>((params.hidden + 63) / 64), static_cast<unsigned>(max_tiles));
        if (params.fc2.bits == 2) {
          Fc2GroupedFastKernel<T, 2, kGroupRows><<<fc2_grid, 256, grouped_fc2_smem, stream>>>(
              params, sorted_routes, tile_descs, num_tiles_dev);
        } else if (params.fc2.bits == 3) {
          Fc2GroupedFastKernel<T, 3, kGroupRows><<<fc2_grid, 256, grouped_fc2_smem, stream>>>(
              params, sorted_routes, tile_descs, num_tiles_dev);
        } else {
          Fc2GroupedFastKernel<T, 4, kGroupRows><<<fc2_grid, 256, grouped_fc2_smem, stream>>>(
              params, sorted_routes, tile_descs, num_tiles_dev);
        }
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;

        if (params.output != nullptr) {
          const dim3 fin_grid(static_cast<unsigned>((params.hidden + 255) / 256), static_cast<unsigned>(params.rows));
          FinalizeRoutesFastKernel<T><<<fin_grid, 256, 0, stream>>>(params);
          return cudaGetLastError();
        }
        return cudaSuccess;
      };
      return params.grouped_rows == 4 ? launch_grouped.template operator()<4>()
                                      : launch_grouped.template operator()<8>();
    }

    if (kernel == Int3DecodeKernel::kTensorCore || kernel == Int3DecodeKernel::kFastVectorized) {
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        cudaError_t tc_status = cudaSuccess;
        if (int3_tc::TryLaunchBf16(params, stream, tc_status)) {
          if (tc_status != cudaSuccess) return tc_status;
          if (used_tensor_core != nullptr) *used_tensor_core = true;
          if (params.output != nullptr) {
            const dim3 tc_fin_grid(static_cast<unsigned>((params.hidden / 8 + 127) / 128),
                                   static_cast<unsigned>(params.rows));
            FinalizeRoutesVec8Kernel<T><<<tc_fin_grid, 128, 0, stream>>>(params);
          }
          return cudaGetLastError();
        }
      }
      const size_t route_slots = params.route_groups != nullptr ? 2 : 1;
      const size_t fc1_vec_smem = route_slots * static_cast<size_t>(params.hidden) * sizeof(T);
      const size_t fc2_vec_smem = route_slots * static_cast<size_t>(params.intermediate) * sizeof(T);
      const dim3 fc1_grid(static_cast<unsigned>(params.intermediate / 16), static_cast<unsigned>(total_routes));
      auto launch_fc1_vec = [&]<int Bits, int BlockSize>() {
        FusedFc1FastVecKernel<T, Bits, BlockSize><<<fc1_grid, 128, fc1_vec_smem, stream>>>(params);
      };
      auto dispatch_fc1_bits = [&]<int BlockSize>() {
        if (params.fc1.bits == 2) {
          launch_fc1_vec.template operator()<2, BlockSize>();
        } else if (params.fc1.bits == 3) {
          launch_fc1_vec.template operator()<3, BlockSize>();
        } else {
          launch_fc1_vec.template operator()<4, BlockSize>();
        }
      };
      if (params.block_size == 32) {
        dispatch_fc1_bits.template operator()<32>();
      } else if (params.block_size == 64) {
        dispatch_fc1_bits.template operator()<64>();
      } else {
        dispatch_fc1_bits.template operator()<128>();
      }
      auto status = cudaGetLastError();
      if (status != cudaSuccess) return status;

      const dim3 fc2_grid(static_cast<unsigned>(params.hidden / 32), static_cast<unsigned>(total_routes));
      auto launch_fc2_vec = [&]<int Bits, int BlockSize>() {
        Fc2RouteFastVecKernel<T, Bits, BlockSize><<<fc2_grid, 128, fc2_vec_smem, stream>>>(params);
      };
      auto dispatch_fc2_bits = [&]<int BlockSize>() {
        if (params.fc2.bits == 2) {
          launch_fc2_vec.template operator()<2, BlockSize>();
        } else if (params.fc2.bits == 3) {
          launch_fc2_vec.template operator()<3, BlockSize>();
        } else {
          launch_fc2_vec.template operator()<4, BlockSize>();
        }
      };
      if (params.block_size == 32) {
        dispatch_fc2_bits.template operator()<32>();
      } else if (params.block_size == 64) {
        dispatch_fc2_bits.template operator()<64>();
      } else {
        dispatch_fc2_bits.template operator()<128>();
      }
      status = cudaGetLastError();
      if (status != cudaSuccess) return status;

      if (params.output != nullptr) {
        if (params.router_weights == nullptr) {
          const dim3 fin_vec_grid(static_cast<unsigned>((params.hidden / 8 + 127) / 128),
                                  static_cast<unsigned>(params.rows));
          FinalizeRoutesVec8Kernel<T><<<fin_vec_grid, 128, 0, stream>>>(params);
        } else {
          const dim3 fin_grid(static_cast<unsigned>((params.hidden + 255) / 256),
                              static_cast<unsigned>(params.rows));
          FinalizeRoutesFastKernel<T><<<fin_grid, 256, 0, stream>>>(params);
        }
      }
      return cudaGetLastError();
    }

    Int3MoeParams ungrouped_params = params;
    ungrouped_params.route_groups = nullptr;
    const dim3 fc1_grid(static_cast<unsigned>((params.intermediate + 15) / 16), static_cast<unsigned>(total_routes));
    if (params.fc1.bits == 2) {
      FusedFc1FastKernel<T, 2><<<fc1_grid, 256, fc1_smem, stream>>>(ungrouped_params);
    } else if (params.fc1.bits == 3) {
      FusedFc1FastKernel<T, 3><<<fc1_grid, 256, fc1_smem, stream>>>(ungrouped_params);
    } else {
      FusedFc1FastKernel<T, 4><<<fc1_grid, 256, fc1_smem, stream>>>(ungrouped_params);
    }
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;

    const dim3 fc2_grid(static_cast<unsigned>((params.hidden + 31) / 32), static_cast<unsigned>(total_routes));
    if (params.fc2.bits == 2) {
      Fc2RouteFastKernel<T, 2><<<fc2_grid, 256, fc2_smem, stream>>>(ungrouped_params);
    } else if (params.fc2.bits == 3) {
      Fc2RouteFastKernel<T, 3><<<fc2_grid, 256, fc2_smem, stream>>>(ungrouped_params);
    } else {
      Fc2RouteFastKernel<T, 4><<<fc2_grid, 256, fc2_smem, stream>>>(ungrouped_params);
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;

    if (params.output != nullptr) {
      const dim3 fin_grid(static_cast<unsigned>((params.hidden + 255) / 256), static_cast<unsigned>(params.rows));
      FinalizeRoutesFastKernel<T><<<fin_grid, 256, 0, stream>>>(ungrouped_params);
      return cudaGetLastError();
    }
    return cudaSuccess;
  }

  const size_t fc1_count = total_routes * params.intermediate;
  const size_t fc2_count = static_cast<size_t>(params.rows) * params.hidden;
  const unsigned int fc1_blocks = static_cast<unsigned int>((fc1_count + 3) / 4);
  const unsigned int fc2_blocks = static_cast<unsigned int>((fc2_count + 3) / 4);
  if (params.fc1.bits == 2) {
    FusedFc1ScalarKernel<T, 2><<<fc1_blocks, 128, 0, stream>>>(params);
  } else if (params.fc1.bits == 3) {
    FusedFc1ScalarKernel<T, 3><<<fc1_blocks, 128, 0, stream>>>(params);
  } else {
    FusedFc1ScalarKernel<T, 4><<<fc1_blocks, 128, 0, stream>>>(params);
  }
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  if (params.output == nullptr && params.fc2_partial != nullptr) {
    const size_t fc2_route_count = total_routes * params.hidden;
    const unsigned int fc2_route_blocks = static_cast<unsigned int>((fc2_route_count + 3) / 4);
    if (params.fc2.bits == 2) {
      Fc2RouteScalarKernel<T, 2><<<fc2_route_blocks, 128, 0, stream>>>(params);
    } else if (params.fc2.bits == 3) {
      Fc2RouteScalarKernel<T, 3><<<fc2_route_blocks, 128, 0, stream>>>(params);
    } else {
      Fc2RouteScalarKernel<T, 4><<<fc2_route_blocks, 128, 0, stream>>>(params);
    }
    return cudaGetLastError();
  }
  if (params.fc2.bits == 2) {
    Fc2AndFinalizeScalarKernel<T, 2><<<fc2_blocks, 128, 0, stream>>>(params);
  } else if (params.fc2.bits == 3) {
    Fc2AndFinalizeScalarKernel<T, 3><<<fc2_blocks, 128, 0, stream>>>(params);
  } else {
    Fc2AndFinalizeScalarKernel<T, 4><<<fc2_blocks, 128, 0, stream>>>(params);
  }
  return cudaGetLastError();
}

}  // namespace

Int3DecodeKernel SelectInt3DecodeKernel(const Int3MoeParams& params) {
  const size_t total_routes = (params.total_routes_override > 0)
                                  ? static_cast<size_t>(params.total_routes_override)
                                  : (static_cast<size_t>(params.rows) * params.top_k);
  const size_t fc1_smem = static_cast<size_t>(params.hidden) * sizeof(float);
  const size_t fc2_smem = static_cast<size_t>(params.intermediate) * sizeof(float);
  const size_t group_rows = params.grouped_rows == 4 ? 4 : 8;
  const size_t grouped_fc2_element_size =
      params.allow_compact_grouped_workspace ? sizeof(uint16_t) : sizeof(float);
  const size_t max_grouped_tiles = (total_routes + group_rows - 1) / group_rows + static_cast<size_t>(params.num_experts);
  const bool grouped_fits = params.grouped_workspace != nullptr && total_routes >= 32 &&
                            (params.grouped_rows == 4 || params.grouped_rows == 8) &&
                            params.num_experts > 0 && params.num_experts <= 512 &&
                            params.block_size > 0 && (params.block_size & (params.block_size - 1)) == 0 &&
                            (reinterpret_cast<uintptr_t>(params.input) & 15u) == 0 &&
                            (reinterpret_cast<uintptr_t>(params.activation) & 15u) == 0 &&
                            group_rows * params.hidden * sizeof(uint16_t) + group_rows * sizeof(int) <= params.grouped_shared_memory_limit &&
                            group_rows * params.intermediate * grouped_fc2_element_size + group_rows * sizeof(int) <= params.grouped_shared_memory_limit;
  const bool routes_fit_grid =
      (total_routes <= 65535 && params.rows <= 65535) ||
      (grouped_fits && max_grouped_tiles <= 65535 && (params.output == nullptr || params.rows <= 65535));
  const bool can_use_fast =
      params.fc2_partial != nullptr &&
      params.fc1.zeros == nullptr && params.fc2.zeros == nullptr &&
      params.hidden % 256 == 0 && params.intermediate % 128 == 0 &&
      params.block_size >= 8 && params.block_size % 8 == 0 &&
      (reinterpret_cast<uintptr_t>(params.fc1.weights) & 3u) == 0 &&
      (reinterpret_cast<uintptr_t>(params.fc2.weights) & 3u) == 0 &&
      routes_fit_grid &&
      fc1_smem <= 48 * 1024 && fc2_smem <= 48 * 1024;
  if (!can_use_fast) return Int3DecodeKernel::kScalar;

  if (grouped_fits) return Int3DecodeKernel::kGrouped;

  const bool can_use_vec_fast =
      params.intermediate % 16 == 0 && params.hidden % 32 == 0 &&
      (params.block_size == 32 || params.block_size == 64 || params.block_size == 128) &&
      (reinterpret_cast<uintptr_t>(params.input) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(params.activation) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(params.fc2_partial) & 15u) == 0 &&
      (params.output == nullptr || (reinterpret_cast<uintptr_t>(params.output) & 15u) == 0);
  if (!can_use_vec_fast) return Int3DecodeKernel::kFast;
  if (params.is_bfloat16 && int3_tc::CanLaunchBf16(params)) {
    return Int3DecodeKernel::kTensorCore;
  }
  return Int3DecodeKernel::kFastVectorized;
}

bool CanUseInt3TcPrePack() {
  if (onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_VALIDATE_INT3_CONTENT", 0) != 0 ||
      !int3_tc::DeviceSupportsBf16Mma()) {
    return false;
  }
  cudaFuncAttributes fc1_attributes{}, fc2_attributes{};
  if (cudaFuncGetAttributes(&fc1_attributes, int3_tc::Int3TcCoalescedKernel<true, 4, 2, 4, 0, 3>) != cudaSuccess ||
      cudaFuncGetAttributes(&fc2_attributes, int3_tc::Int3TcCoalescedKernel<false, 4, 1, 8, 0, 3>) != cudaSuccess ||
      fc1_attributes.ptxVersion < 80 || fc2_attributes.ptxVersion < 80) {
    return false;
  }
  return true;
}

void LaunchPrePackInt3Weights(const uint8_t* raw_weights, uint8_t* packed_weights,
                              int num_experts, int n, int k, cudaStream_t stream) {
  const int total_mblocks = num_experts * (n >> 4);
  const int pack_grid = (total_mblocks + 7) / 8;
  int3_tc::PrePackInt3WeightsKernel<<<pack_grid, 256, 0, stream>>>(raw_weights, packed_weights, num_experts, n, k);
  CUDA_CALL_THROW(cudaGetLastError());
}

void LaunchPrePackInt3Scales(const __nv_bfloat16* raw_scales, __nv_bfloat16* packed_scales,
                             int num_experts, int n, int k, cudaStream_t stream) {
  const int total_mblocks = num_experts * (n >> 4);
  const int pack_grid = (total_mblocks + 7) / 8;
  int3_tc::PrePackInt3ScalesKernel<<<pack_grid, 256, 0, stream>>>(raw_scales, packed_scales, num_experts, n, k);
  CUDA_CALL_THROW(cudaGetLastError());
}

cudaError_t LaunchInt3Moe(const Int3MoeParams& params, cudaStream_t stream,
                          bool* used_grouped, bool* used_tensor_core) {
  if (used_grouped != nullptr) *used_grouped = false;
  if (used_tensor_core != nullptr) *used_tensor_core = false;
  if (params.rows == 0) return cudaSuccess;
  if ((params.fc1.bits < 2 || params.fc1.bits > 4) ||
      (params.fc2.bits < 2 || params.fc2.bits > 4) || params.hidden <= 0 ||
      params.intermediate <= 0 || params.top_k <= 0 || params.block_size <= 0) {
    return cudaErrorInvalidValue;
  }
  return params.is_bfloat16 ? LaunchInt3Typed<__nv_bfloat16>(params, stream, used_grouped, used_tensor_core)
                            : LaunchInt3Typed<half>(params, stream, used_grouped, used_tensor_core);
}

cudaError_t ValidateInt3MoeContent(const Int3Projection& projection, size_t rows,
                                   int logical_k, int block_size, bool is_bfloat16,
                                   int* invalid, cudaStream_t stream) {
  if (is_bfloat16) {
    CheckInt3ContentKernel<__nv_bfloat16><<<256, 256, 0, stream>>>(projection, rows, logical_k, block_size, invalid);
  } else {
    CheckInt3ContentKernel<half><<<256, 256, 0, stream>>>(projection, rows, logical_k, block_size, invalid);
  }
  return cudaGetLastError();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

namespace onnxruntime::llm::kernels {

template <typename T>
__global__ void BatchedTransposeKernel(const T* __restrict__ input, T* __restrict__ output, int batch, int rows, int cols) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t matrix_size = static_cast<int64_t>(rows) * cols;
  int64_t total_size = static_cast<int64_t>(batch) * matrix_size;

  if (idx < total_size) {
    int64_t b = idx / matrix_size;
    int64_t rem = idx % matrix_size;
    int r = rem / cols;
    int c = rem % cols;

    int64_t out_idx = b * matrix_size + static_cast<int64_t>(c) * rows + r;
    output[out_idx] = input[idx];
  }
}

void LaunchBatchedTranspose(cudaStream_t stream, const void* input, void* output, int batch, int rows, int cols, int element_size) {
  int64_t total_elements = static_cast<int64_t>(batch) * rows * cols;
  int threads = 256;
  int blocks = onnxruntime::narrow<int>((total_elements + threads - 1) / threads);

  if (element_size == 1) {
    BatchedTransposeKernel<uint8_t><<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(input), static_cast<uint8_t*>(output), batch, rows, cols);
  } else if (element_size == 2) {
    BatchedTransposeKernel<uint16_t><<<blocks, threads, 0, stream>>>(static_cast<const uint16_t*>(input), static_cast<uint16_t*>(output), batch, rows, cols);
  } else if (element_size == 4) {
    BatchedTransposeKernel<uint32_t><<<blocks, threads, 0, stream>>>(static_cast<const uint32_t*>(input), static_cast<uint32_t*>(output), batch, rows, cols);
  } else {
    ORT_THROW("LaunchBatchedTranspose: unsupported element_size ", element_size,
              " (supported: 1, 2, 4)");
  }
}

}  // namespace onnxruntime::llm::kernels
