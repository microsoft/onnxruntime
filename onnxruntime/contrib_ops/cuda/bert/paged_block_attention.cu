// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/paged_block_attention.h"

#include <algorithm>
#include <cstdint>

#include "contrib_ops/cuda/bert/paged_gqa_decode.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

using paged_gqa::Exp2;
using paged_gqa::kHead;
using paged_gqa::kLog2E;
using paged_gqa::MmaBf16;

constexpr int kQueryRows = 32;  // query rows (tokens x heads of one KV head) of a block
constexpr int kTileKeys = 128;  // keys of a block
constexpr int kThreads = 256;
constexpr int kMaxTiles = 64;
constexpr int kRowStride = kHead + 8;  // elements per shared row, so that the 8 rows of an ldmatrix hit different banks
constexpr int kSharedBytes = (kQueryRows + 2 * kTileKeys) * kRowStride * static_cast<int>(sizeof(__nv_bfloat16));

__device__ __forceinline__ void CopyAsync16(uint32_t dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
#else
  (void)dst;
  (void)src;
  (void)valid;
#endif
}

__device__ __forceinline__ void LoadMatrix(uint32_t (&r)[4], uint32_t address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
#else
  (void)r;
  (void)address;
#endif
}

__device__ __forceinline__ void LoadMatrixTransposed(uint32_t (&r)[4], uint32_t address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
#else
  (void)r;
  (void)address;
#endif
}

__device__ __forceinline__ uint32_t FloatsToBf162(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&pair);
#else
  (void)a;
  (void)b;
  return 0u;
#endif
}

// Token i of the step sees the keys [First(i), past + i + 1).
struct Step {
  int past;
  int count;  // tokens of the sequence
  int window;

  __device__ __forceinline__ explicit Step(const PagedBlockAttentionParams& p)
      // These loads bypass L1, since they may run before griddepcontrol.wait.
      : past(max(0, __ldcg(p.past_seqlens))),
        count(max(0, min(p.tokens, __ldcg(p.cumulative_seqlens_q + 1)))),
        window(p.local_window) {}
  __device__ __forceinline__ int First(int i) const {
    if (window <= 0 || i >= count) return 0;
    return max(0, past + (i + 1 - window));
  }
};

// Grid (splits, kv heads, row blocks). Warp w takes 16 query rows (w / 4) and 32 keys (w % 4) for the scores, and the
// same rows and 32 dimensions of the values for the output.
__global__ void __launch_bounds__(kThreads, 1) PagedBlockAttentionKernel(const PagedBlockAttentionParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char shared[];
  __shared__ float shared_max[4][kQueryRows];
  __shared__ float shared_sum[4][kQueryRows];
  const int hk = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int group = p.num_heads / p.kv_heads;
  const int block_tokens = kQueryRows / group;
  const int first_token = static_cast<int>(blockIdx.z) * block_tokens;

  // The merge kernel waits for the partials.
  onnxruntime::cuda::PdlLaunchDependents();
  if (!p.metadata_ready) onnxruntime::cuda::PdlWait();
  const Step step(p);
  const int last_token = min(step.count, first_token + block_tokens) - 1;
  const int tile = step.First(first_token) / kTileKeys + static_cast<int>(blockIdx.x);
  const int64_t tile_start_wide = static_cast<int64_t>(tile) * kTileKeys;
  if (last_token < first_token || tile_start_wide > static_cast<int64_t>(step.past) + last_token) {
    // The merge skips the splits past the last key.
    if (p.metadata_ready) onnxruntime::cuda::PdlWait();
    return;
  }

  const int tile_start = static_cast<int>(tile_start_wide);
  const int page = tile_start / p.block_size;
  const int block = page < p.max_blocks_per_seq ? __ldcg(p.block_table + page) : -1;
  const bool mapped = block >= 0 && block < p.num_blocks;
  const int64_t slot =
      mapped ? static_cast<int64_t>(block) * p.block_size + (tile_start - page * p.block_size) : 0;
  const int64_t cache_base = (slot * p.kv_heads + hk) * kHead;
  const int64_t cache_stride = static_cast<int64_t>(p.kv_heads) * kHead;
  const uint32_t q_shared = static_cast<uint32_t>(__cvta_generic_to_shared(shared));
  const uint32_t k_shared = q_shared + kQueryRows * kRowStride * 2;
  const uint32_t v_shared = k_shared + kTileKeys * kRowStride * 2;

  // Requests the keys [first, last) of the tile. Those past the end of the sequence become zero without a load.
  const int tile_end = static_cast<int>(static_cast<int64_t>(step.past) + last_token + 1 - tile_start);
  const auto request_keys = [&](int first, int last) {
#pragma unroll
    for (int i = 0; i < kTileKeys * 16 / kThreads; ++i) {
      const int row = (tid + kThreads * i) >> 4;
      const int chunk = tid & 15;
      if (row >= first && row < last) {
        const int64_t src = cache_base + row * cache_stride + chunk * 8;
        const uint32_t dst = (row * kRowStride + chunk * 8) * 2;
        CopyAsync16(k_shared + dst, p.key_cache + src, mapped && row < tile_end);
        CopyAsync16(v_shared + dst, p.value_cache + src, mapped && row < tile_end);
      }
    }
  };
  // The rows of earlier steps are complete when this kernel starts, those of this step after the wait.
  const int complete = p.metadata_ready ? min(kTileKeys, max(0, step.past - tile_start)) : 0;
  if (complete > 0) request_keys(0, complete);
  if (p.metadata_ready) onnxruntime::cuda::PdlWait();
  const int64_t q_base = (static_cast<int64_t>(first_token) * p.num_heads + hk * group) * kHead;
#pragma unroll
  for (int i = 0; i < kQueryRows * 16 / kThreads; ++i) {
    const int row = (tid + kThreads * i) >> 4;
    const int chunk = tid & 15;
    const bool valid = first_token + row / group < step.count;
    const int64_t src = valid ? static_cast<int64_t>(row / group) * p.num_heads + row % group : 0;
    CopyAsync16(q_shared + (row * kRowStride + chunk * 8) * 2, p.query + q_base + src * kHead + chunk * 8, valid);
  }
  if (complete < kTileKeys) request_keys(complete, kTileKeys);
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();

  const int row_tile = warp >> 2;
  const int part = warp & 3;
  float score[4][4]{};
#pragma unroll
  for (int k = 0; k < kHead; k += 32) {
    uint32_t q0[4], q1[4];
    const uint32_t q_row = q_shared + ((row_tile * 16 + (lane & 15)) * kRowStride + k + (lane >> 4) * 8) * 2;
    LoadMatrix(q0, q_row);
    LoadMatrix(q1, q_row + 32);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      uint32_t keys[4];
      LoadMatrix(keys, k_shared + ((part * 32 + nt * 8 + (lane & 7)) * kRowStride + k + (lane >> 3) * 8) * 2);
      MmaBf16(score[nt], q0[0], q0[1], q0[2], q0[3], keys[0], keys[1]);
      MmaBf16(score[nt], q1[0], q1[1], q1[2], q1[3], keys[2], keys[3]);
    }
  }

  // This lane holds the scores of the rows g and g + 8 of its row tile for the keys 8 nt + 2 t + {0, 1} of its part.
  const float score_scale = p.scale * kLog2E;
  const int row0 = row_tile * 16 + g;
  const int token0 = first_token + row0 / group;
  const int token1 = first_token + (row0 + 8) / group;
  const int first0 = step.First(token0);
  const int first1 = step.First(token1);
  const int end0 = token0 < step.count ? step.past + token0 + 1 : 0;
  const int end1 = token1 < step.count ? step.past + token1 + 1 : 0;
  float max0 = -INFINITY;
  float max1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int key = tile_start + part * 32 + 8 * nt + 2 * t + c;
      score[nt][c] = mapped && key >= first0 && key < end0 ? score[nt][c] * score_scale : -INFINITY;
      score[nt][2 + c] = mapped && key >= first1 && key < end1 ? score[nt][2 + c] * score_scale : -INFINITY;
      max0 = fmaxf(max0, score[nt][c]);
      max1 = fmaxf(max1, score[nt][2 + c]);
    }
  }
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, off));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, off));
  }
  if (t == 0) {
    shared_max[part][row0] = max0;
    shared_max[part][row0 + 8] = max1;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    max0 = fmaxf(max0, shared_max[i][row0]);
    max1 = fmaxf(max1, shared_max[i][row0 + 8]);
  }
  const float base0 = max0 == -INFINITY ? 0.0f : max0;
  const float base1 = max1 == -INFINITY ? 0.0f : max1;
  float sum0 = 0.0f;
  float sum1 = 0.0f;
  uint32_t* const probabilities = reinterpret_cast<uint32_t*>(shared);  // they replace the query
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const float p00 = Exp2(score[nt][0] - base0);
    const float p01 = Exp2(score[nt][1] - base0);
    const float p10 = Exp2(score[nt][2] - base1);
    const float p11 = Exp2(score[nt][3] - base1);
    sum0 += p00 + p01;
    sum1 += p10 + p11;
    const int pair = part * 16 + 4 * nt + t;
    probabilities[row0 * (kRowStride / 2) + pair] = FloatsToBf162(p00, p01);
    probabilities[(row0 + 8) * (kRowStride / 2) + pair] = FloatsToBf162(p10, p11);
  }
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, off);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
  }
  if (t == 0) {
    shared_sum[part][row0] = sum0;
    shared_sum[part][row0 + 8] = sum1;
  }
  __syncthreads();

  float out[4][4]{};
  bool nonfinite = false;
#pragma unroll
  for (int key = 0; key < kTileKeys; key += 16) {
    uint32_t weights[4];
    LoadMatrix(weights, q_shared + ((row_tile * 16 + (lane & 15)) * kRowStride + key + (lane >> 4) * 8) * 2);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint32_t values[4];
      LoadMatrixTransposed(values,
                           v_shared + ((key + (lane & 15)) * kRowStride + part * 32 + i * 16 + (lane >> 4) * 8) * 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        constexpr uint32_t exponent = 0x7f80;
        nonfinite |= (values[j] & exponent) == exponent ||
                     (values[j] & (exponent << 16)) == (exponent << 16);
      }
      MmaBf16(out[2 * i], weights[0], weights[1], weights[2], weights[3], values[0], values[1]);
      MmaBf16(out[2 * i + 1], weights[0], weights[1], weights[2], weights[3], values[2], values[3]);
    }
  }
  if (__any_sync(0xffffffffu, nonfinite)) {
    // Zero probabilities cannot mask NaN or infinity inside an MMA. Read only keys visible to each query row.
    const auto* values_bf16 = reinterpret_cast<const __nv_bfloat16*>(shared + (v_shared - q_shared));
    const auto* weights = reinterpret_cast<const __nv_bfloat16*>(probabilities);
    const auto accumulate_row = [&](int row, int first, int end, int acc) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i][acc] = 0.0f;
        out[i][acc + 1] = 0.0f;
      }
      for (int key = max(0, first - tile_start); key < min(kTileKeys, end - tile_start); ++key) {
        const float weight = __bfloat162float(weights[row * kRowStride + key]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int dim = part * 32 + i * 8 + 2 * t;
          out[i][acc] = fmaf(weight, __bfloat162float(values_bf16[key * kRowStride + dim]), out[i][acc]);
          out[i][acc + 1] = fmaf(weight, __bfloat162float(values_bf16[key * kRowStride + dim + 1]), out[i][acc + 1]);
        }
      }
    };
    accumulate_row(row0, first0, end0, 0);
    accumulate_row(row0 + 8, first1, end1, 2);
  }

  const int64_t partial =
      (static_cast<int64_t>(blockIdx.z) * p.kv_heads + hk) * p.num_splits + static_cast<int64_t>(blockIdx.x);
  const int64_t row = partial * kQueryRows + row0;
  float* const dst = p.partial_o + row * kHead + part * 32 + 2 * t;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    *reinterpret_cast<float2*>(dst + 8 * nt) = make_float2(out[nt][0], out[nt][1]);
    *reinterpret_cast<float2*>(dst + 8 * kHead + 8 * nt) = make_float2(out[nt][2], out[nt][3]);
  }
  if (t == 0 && part == 0) {
    float total0 = 0.0f;
    float total1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      total0 += shared_sum[i][row0];
      total1 += shared_sum[i][row0 + 8];
    }
    p.partial_ml[row] = make_float2(max0, total0);
    p.partial_ml[row + 8] = make_float2(max1, total1);
  }
#else
  (void)p;
#endif
}

constexpr int kMergeRows = 4;
constexpr int kMergeThreads = kMergeRows * 32;

// Grid (kv heads, row blocks, 8): a thread sums 4 dimensions of a query row over the splits, in split order.
__global__ void __launch_bounds__(kMergeThreads) PagedBlockAttentionMergeKernel(const PagedBlockAttentionParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  onnxruntime::cuda::PdlLaunchDependents();
  if (!p.metadata_ready) onnxruntime::cuda::PdlWait();
  const int hk = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.z) * kMergeRows + (static_cast<int>(threadIdx.x) >> 5);
  const int dim = (static_cast<int>(threadIdx.x) & 31) * 4;
  const int group = p.num_heads / p.kv_heads;
  const int block_tokens = kQueryRows / group;
  const int first_token = static_cast<int>(blockIdx.y) * block_tokens;
  const int token = first_token + row / group;
  const Step step(p);
  const int last_token = min(step.count, first_token + block_tokens) - 1;
  const int splits =
      token < step.count
          ? min(p.num_splits, (step.past + last_token) / kTileKeys - step.First(first_token) / kTileKeys + 1)
          : 0;
  if (p.metadata_ready) onnxruntime::cuda::PdlWait();
  if (token >= p.tokens) return;

  constexpr int kRound = 20;  // splits in flight at once: all of a 2K window
  const int64_t base = (static_cast<int64_t>(blockIdx.y) * p.kv_heads + hk) * p.num_splits;
  float top = -INFINITY;  // the maximum that sum and acc are relative to
  float sum = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s0 = 0; s0 < splits; s0 += kRound) {
    float2 ml[kRound];
    float4 x[kRound];
#pragma unroll
    for (int i = 0; i < kRound; ++i) {
      ml[i] = make_float2(-INFINITY, 0.0f);
      if (s0 + i < splits) {
        const int64_t partial = (base + s0 + i) * kQueryRows + row;
        ml[i] = __ldcg(p.partial_ml + partial);
        x[i] = __ldcg(reinterpret_cast<const float4*>(p.partial_o + partial * kHead + dim));
      }
    }
    float round_top = top;
#pragma unroll
    for (int i = 0; i < kRound; ++i) round_top = fmaxf(round_top, ml[i].x);
    if (s0 > 0 && top != round_top) {
      const float f = top == -INFINITY ? 0.0f : Exp2(top - round_top);
      sum *= f;
      acc.x *= f;
      acc.y *= f;
      acc.z *= f;
      acc.w *= f;
    }
    top = round_top;
#pragma unroll
    for (int i = 0; i < kRound; ++i) {
      if (s0 + i < splits) {
        const float f = ml[i].x == -INFINITY ? 0.0f : Exp2(ml[i].x - top);
        sum += f * ml[i].y;
        acc.x += f * x[i].x;
        acc.y += f * x[i].y;
        acc.z += f * x[i].z;
        acc.w += f * x[i].w;
      }
    }
  }
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  const int64_t out_row = static_cast<int64_t>(token) * p.num_heads + hk * group + row % group;
  *reinterpret_cast<uint2*>(p.output + out_row * kHead + dim) =
      make_uint2(FloatsToBf162(acc.x * inv, acc.y * inv), FloatsToBf162(acc.z * inv, acc.w * inv));
#else
  (void)p;
#endif
}

int RowBlocks(int tokens, int num_heads, int kv_heads) {
  const int block_tokens = kQueryRows / (num_heads / kv_heads);
  return (tokens + block_tokens - 1) / block_tokens;
}

size_t PartialRows(int tokens, int num_heads, int kv_heads, int splits) {
  return static_cast<size_t>(RowBlocks(tokens, num_heads, kv_heads)) * kv_heads * splits * kQueryRows;
}

}  // namespace

int PagedBlockAttentionSplits(int num_heads, int kv_heads, int head_size, int block_size, int max_kv_len,
                              int local_window) {
  if (num_heads <= 0 || kv_heads <= 0 || num_heads % kv_heads != 0 || head_size != kHead || block_size <= 0 ||
      block_size % kTileKeys != 0 || max_kv_len <= 0) {
    return 0;
  }
  const int group = num_heads / kv_heads;
  if (group <= 0 || group > kQueryRows || kQueryRows % group != 0) return 0;
  const int64_t tiles = (static_cast<int64_t>(max_kv_len) + kTileKeys - 1) / kTileKeys;
  if (tiles <= 0) return 0;
  if (local_window <= 0 || local_window >= max_kv_len) return tiles <= kMaxTiles ? static_cast<int>(tiles) : 0;
  // The tokens of a block see local_window + block_tokens - 1 consecutive keys, at any alignment.
  const int64_t keys = static_cast<int64_t>(local_window) + kQueryRows / group - 1;
  const int64_t splits = std::min<int64_t>(tiles, (keys + kTileKeys - 2) / kTileKeys + 1);
  return splits <= kMaxTiles ? static_cast<int>(splits) : 0;
}

size_t PagedBlockAttentionPartialOutBytes(int tokens, int num_heads, int kv_heads, int splits) {
  return PartialRows(tokens, num_heads, kv_heads, splits) * kHead * sizeof(float);
}

size_t PagedBlockAttentionPartialMlBytes(int tokens, int num_heads, int kv_heads, int splits) {
  return PartialRows(tokens, num_heads, kv_heads, splits) * sizeof(float2);
}

Status LaunchPagedBlockAttention(const PagedBlockAttentionParams& params, cudaStream_t stream) {
  ORT_RETURN_IF_NOT(params.num_splits > 0 && params.num_splits <= kMaxTiles && params.num_heads > 0 &&
                        params.kv_heads > 0 && params.num_heads % params.kv_heads == 0,
                    "PagedBlockAttention: unsupported shape");
  const int group = params.num_heads / params.kv_heads;
  ORT_RETURN_IF_NOT(group <= kQueryRows && kQueryRows % group == 0, "PagedBlockAttention: unsupported group size");
  ORT_RETURN_IF_NOT(params.partial_o != nullptr && params.partial_ml != nullptr,
                    "PagedBlockAttention: split partials were not allocated");
  const auto aligned16 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  ORT_RETURN_IF_NOT(aligned16(params.query) && aligned16(params.key_cache) && aligned16(params.value_cache),
                    "PagedBlockAttention: the query and the KV cache must be 16-byte aligned");
  ORT_RETURN_IF_NOT(reinterpret_cast<uintptr_t>(params.output) % 8 == 0,
                    "PagedBlockAttention: the output must be 8-byte aligned");
  if (params.tokens == 0) {
    return Status::OK();
  }
  static onnxruntime::cuda::CudaPerDeviceFlag shared_memory;
  ORT_RETURN_IF_NOT(shared_memory.Get([](int) {
    const cudaError_t err = cudaFuncSetAttribute(PagedBlockAttentionKernel,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
    if (err != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    return true;
  }),
                    "PagedBlockAttention: the device has too little shared memory");
  const unsigned kv_heads = static_cast<unsigned>(params.kv_heads);
  const unsigned row_blocks = static_cast<unsigned>(RowBlocks(params.tokens, params.num_heads, params.kv_heads));
  static onnxruntime::cuda::CudaPerDeviceFlag split_image;
  CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(
      split_image, PagedBlockAttentionKernel, dim3(static_cast<unsigned>(params.num_splits), kv_heads, row_blocks),
      dim3(kThreads), kSharedBytes, stream, params));
  static onnxruntime::cuda::CudaPerDeviceFlag merge_image;
  CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(merge_image, PagedBlockAttentionMergeKernel,
                                                          dim3(kv_heads, row_blocks, kQueryRows / kMergeRows),
                                                          dim3(kMergeThreads), 0, stream, params));
  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
