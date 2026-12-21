// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// CUDA headers, then cub, before ORT headers (cub/config.cuh trips C4193 otherwise).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "core/providers/cuda/cu_inc/cub.cuh"

#include "contrib_ops/cuda/bert/paged_attention_kv_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>
#include <cmath>

#include "core/common/float8.h"
#include "core/providers/cuda/cuda_common.h"
#include "contrib_ops/cuda/bert/kv_cache_codecs.cuh"
#include "contrib_ops/cuda/bert/kv_tiered_addressing.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;
using namespace onnxruntime::kv_cache;

namespace {

constexpr int kInt4MinVal = -8;
constexpr int kInt4MaxVal = 7;

__device__ __forceinline__ int KvFindBatch(int token_id, const int32_t* cu_q, int batch_size) {
  if (token_id < 0 || token_id >= cu_q[batch_size]) return -1;
  int lo = 0, hi = batch_size - 1;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (token_id < cu_q[mid + 1]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
}

__device__ __forceinline__ int64_t KvResolveWriteSlot(int token_id,
                                                      const int32_t* slot_mapping,
                                                      const int32_t* block_table,
                                                      const int32_t* past_seqlens,
                                                      const int32_t* cu_q,
                                                      const int32_t* seq_valid,
                                                      int batch_size,
                                                      int max_blocks_per_seq,
                                                      int block_size) {
  const int b = KvFindBatch(token_id, cu_q, batch_size);
  if (b < 0 || (seq_valid != nullptr && seq_valid[b] == 0)) return -1;
  if (slot_mapping != nullptr) {
    return slot_mapping[token_id];
  }
  const int pos = past_seqlens[b] + (token_id - cu_q[b]);
  const int bidx = pos / block_size;
  if (bidx < 0 || bidx >= max_blocks_per_seq) return -1;
  const int bid = block_table[b * max_blocks_per_seq + bidx];
  if (bid < 0) return -1;
  return static_cast<int64_t>(bid) * block_size + (pos % block_size);
}

// Warp-level encode & write for one (token, kv_head) row on ONE side (K or V).
// HeadDim is a multiple of 32 up to 256. Rotation needs a power of two and int8_g64 a multiple of 64;
// CheckKvSideCodecGeometry rejects other combinations before launch.
template <typename T, int HeadDim>
__global__ void KvFormatAppendSideWarpKernel(const T* __restrict__ src,
                                             void* __restrict__ cache_dev,
                                             void* __restrict__ side_dev,
                                             const float* __restrict__ static_scale,
                                             const int32_t* __restrict__ block_table,
                                             const int32_t* __restrict__ past_seqlens,
                                             const int32_t* __restrict__ cu_q,
                                             const int32_t* __restrict__ seq_valid,
                                             const int32_t* __restrict__ slot_mapping,
                                             int batch_size,
                                             int token_count,
                                             int kv_num_heads,
                                             int block_size,
                                             int64_t dev_num_slots,
                                             int max_blocks_per_seq,
                                             int src_stride,
                                             KvFormatSideRuntime rt,
                                             int32_t* __restrict__ err_flag) {
  constexpr int R = HeadDim / 32;
  const int warp_global = static_cast<int>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_units = token_count * kv_num_heads;
  if (warp_global >= total_units) return;

  const int token = warp_global / kv_num_heads;
  const int kv_head = warp_global % kv_num_heads;

  int64_t slot = 0;
  if (lane == 0) {
    slot = KvResolveWriteSlot(token, slot_mapping, block_table, past_seqlens, cu_q, seq_valid,
                              batch_size, max_blocks_per_seq, block_size);
  }
  slot = __shfl_sync(0xffffffffu, slot, 0);
  if (slot < 0) return;
  if (slot >= dev_num_slots) {
    // New tokens must land in device blocks; a host destination is an invariant violation.
    if (lane == 0 && err_flag != nullptr) atomicExch(err_flag, 1);
    return;
  }

  const T* row_src = src + static_cast<int64_t>(token) * src_stride + static_cast<int64_t>(kv_head) * HeadDim;
  float vals[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    vals[r] = static_cast<float>(row_src[lane + 32 * r]);
  }
  if constexpr ((HeadDim & (HeadDim - 1)) == 0) {
    if (rt.rotate_hadamard) {
      KvNormalizedHadamardWarp<HeadDim>(vals, lane);
    }
  }

  const int64_t row_index = slot * kv_num_heads + kv_head;
  const int64_t data_base = row_index * rt.data_extent;
  const int64_t side_base = row_index * rt.side_extent;

  switch (rt.codec) {
    case KvSideCodec::kFp16: {
      // BF16/FP32 inputs can exceed the FP16 range (e.g. BF16 K with an FP16 V cache, without V normalization). Saturate so the
      // cache never holds inf, matching the relative-attention FP16-cache path.
      constexpr float kFp16Max = 65504.0f;
      auto* dst = reinterpret_cast<__half*>(cache_dev) + data_base;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        dst[lane + 32 * r] = __float2half_rn(fminf(fmaxf(vals[r], -kFp16Max), kFp16Max));
      }
      break;
    }
    case KvSideCodec::kBf16: {
      auto* dst = reinterpret_cast<__nv_bfloat16*>(cache_dev) + data_base;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        dst[lane + 32 * r] = __float2bfloat16(vals[r]);
      }
      break;
    }
    case KvSideCodec::kInt8G64Fp16:
      KvEncodeInt8G64RowWarp<HeadDim>(vals, lane, reinterpret_cast<int8_t*>(cache_dev) + data_base,
                                      reinterpret_cast<__half*>(side_dev) + side_base);
      break;
    case KvSideCodec::kFp8PerTokenHeadFp16:
      KvEncodeFp8RowWarp<HeadDim>(vals, lane, reinterpret_cast<uint8_t*>(cache_dev) + data_base,
                                  reinterpret_cast<__half*>(side_dev) + side_base);
      break;
    case KvSideCodec::kNvfp4G16Fp8: {
      // Stage the rotated row in shared memory (one row per warp) so contiguous 16-element groups pack cleanly.
      extern __shared__ float smem_all[];
      KvEncodeNvfp4G16RowWarp<HeadDim>(vals, lane, smem_all + (threadIdx.x >> 5) * HeadDim,
                                       reinterpret_cast<uint8_t*>(cache_dev) + data_base,
                                       reinterpret_cast<uint8_t*>(side_dev) + side_base);
      break;
    }
    case KvSideCodec::kInt8PerTokenHeadFp32:
      KvEncodeInt8PerTokenHeadRowWarp<HeadDim>(vals, lane, reinterpret_cast<int8_t*>(cache_dev) + data_base,
                                               reinterpret_cast<float*>(side_dev) + side_base);
      break;
    case KvSideCodec::kInt4PerTokenHeadFp32: {
      extern __shared__ float smem_all[];
      float* row_s = smem_all + (threadIdx.x >> 5) * HeadDim;
      float local_max = 0.0f;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        row_s[lane + 32 * r] = vals[r];
        local_max = fmaxf(local_max, fabsf(vals[r]));
      }
      const float amax = KvWarpMax(local_max);
      const float s = amax > 0.0f ? (amax / 7.0f) : 0.0f;
      const float inv = s > 0.0f ? (1.0f / s) : 0.0f;
      // A tiny scale can be finite while its reciprocal overflows, so 0 * inv would be NaN: divide by the scale.
      const bool divide = !isfinite(inv);
      __syncwarp();
      auto* dst = reinterpret_cast<uint8_t*>(cache_dev) + data_base;
      auto* s_dst = reinterpret_cast<float*>(side_dev) + side_base;
      for (int p = lane; p < HeadDim / 2; p += 32) {
        const float x0 = divide ? row_s[2 * p] / s : row_s[2 * p] * inv;
        const float x1 = divide ? row_s[2 * p + 1] / s : row_s[2 * p + 1] * inv;
        const int q0 = inv == 0.0f ? 0 : __float2int_rn(fmaxf(kInt4MinVal, fminf(kInt4MaxVal, x0)));
        const int q1 = inv == 0.0f ? 0 : __float2int_rn(fmaxf(kInt4MinVal, fminf(kInt4MaxVal, x1)));
        dst[p] = static_cast<uint8_t>((q0 - kInt4MinVal) | ((q1 - kInt4MinVal) << 4));
      }
      if (lane == 0) s_dst[0] = s;
      break;
    }
    case KvSideCodec::kInt8StaticFp32: {
      auto* dst = reinterpret_cast<int8_t*>(cache_dev) + data_base;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * HeadDim + d] : static_scale[0]);
        const float scaled = s == 0.0f ? 0.0f : (vals[r] / s);
        dst[d] = static_cast<int8_t>(__float2int_rn(fmaxf(-128.0f, fminf(127.0f, scaled))));
      }
      break;
    }
    case KvSideCodec::kFp8StaticFp32: {
      auto* dst = reinterpret_cast<uint8_t*>(cache_dev) + data_base;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * HeadDim + d] : static_scale[0]);
        const float scaled = s == 0.0f ? 0.0f : (vals[r] / s);
        dst[d] = KvEncodeFp8E4M3(scaled);
      }
      break;
    }
    case KvSideCodec::kInt4StaticFp32: {
      extern __shared__ float smem_all[];
      float* row_s = smem_all + (threadIdx.x >> 5) * HeadDim;
#pragma unroll
      for (int r = 0; r < R; ++r) row_s[lane + 32 * r] = vals[r];
      __syncwarp();
      auto* dst = reinterpret_cast<uint8_t*>(cache_dev) + data_base;
      for (int p = lane; p < HeadDim / 2; p += 32) {
        const float s0 = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * HeadDim + 2 * p] : static_scale[0]);
        const float s1 = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * HeadDim + 2 * p + 1] : static_scale[0]);
        const int q0 = s0 == 0.0f ? 0 : __float2int_rn(fmaxf(kInt4MinVal, fminf(kInt4MaxVal, row_s[2 * p] / s0)));
        const int q1 = s1 == 0.0f ? 0 : __float2int_rn(fmaxf(kInt4MinVal, fminf(kInt4MaxVal, row_s[2 * p + 1] / s1)));
        dst[p] = static_cast<uint8_t>((q0 - kInt4MinVal) | ((q1 - kInt4MinVal) << 4));
      }
      break;
    }
    case KvSideCodec::kUnsupported:
      break;
  }
}

// Generic per-element dequantize helper reading from a resolved physical block pointer + side pointer.
__device__ __forceinline__ float KvReadDecodedChannel(const uint8_t* data_block,
                                                      const uint8_t* side_block,
                                                      const float* static_scale,
                                                      int slot_in_block,
                                                      int kv_head,
                                                      int kv_num_heads,
                                                      int head_size,
                                                      int channel,
                                                      const KvFormatSideRuntime& rt) {
  const int64_t row_in_block = static_cast<int64_t>(slot_in_block) * kv_num_heads + kv_head;
  const int64_t data_off = row_in_block * rt.data_extent;
  const int64_t side_off = row_in_block * rt.side_extent;

  switch (rt.codec) {
    case KvSideCodec::kFp16:
      return __half2float(reinterpret_cast<const __half*>(data_block)[data_off + channel]);
    case KvSideCodec::kBf16:
      return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(data_block)[data_off + channel]);
    case KvSideCodec::kInt8G64Fp16: {
      const int8_t q = reinterpret_cast<const int8_t*>(data_block)[data_off + channel];
      const float s = __half2float(reinterpret_cast<const __half*>(side_block)[side_off + (channel >> 6)]);
      return static_cast<float>(q) * s;
    }
    case KvSideCodec::kFp8PerTokenHeadFp16: {
      const uint8_t bits = data_block[data_off + channel];
      const float s = __half2float(reinterpret_cast<const __half*>(side_block)[side_off]);
      return KvDecodeFp8E4M3(bits) * s;
    }
    case KvSideCodec::kNvfp4G16Fp8: {
      const uint8_t packed = data_block[data_off + (channel >> 1)];
      const uint8_t nib = (channel & 1) ? (packed >> 4) : (packed & 0x0fu);
      const float s = KvDecodeFp8E4M3(side_block[side_off + (channel >> 4)]);
      return KvDecodeFp4E2M1(nib) * s;
    }
    case KvSideCodec::kInt8PerTokenHeadFp32: {
      const int8_t q = reinterpret_cast<const int8_t*>(data_block)[data_off + channel];
      const float s = reinterpret_cast<const float*>(side_block)[side_off];
      return static_cast<float>(q) * s;
    }
    case KvSideCodec::kInt4PerTokenHeadFp32: {
      const uint8_t packed = data_block[data_off + (channel >> 1)];
      const int nib = (channel & 1) ? (packed >> 4) : (packed & 0x0fu);
      const float s = reinterpret_cast<const float*>(side_block)[side_off];
      return static_cast<float>(nib + kInt4MinVal) * s;
    }
    case KvSideCodec::kInt8StaticFp32: {
      const int8_t q = reinterpret_cast<const int8_t*>(data_block)[data_off + channel];
      const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * head_size + channel] : static_scale[0]);
      return static_cast<float>(q) * s;
    }
    case KvSideCodec::kFp8StaticFp32: {
      const uint8_t bits = data_block[data_off + channel];
      const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * head_size + channel] : static_scale[0]);
      return KvDecodeFp8E4M3(bits) * s;
    }
    case KvSideCodec::kInt4StaticFp32: {
      const uint8_t packed = data_block[data_off + (channel >> 1)];
      const int nib = (channel & 1) ? (packed >> 4) : (packed & 0x0fu);
      const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * head_size + channel] : static_scale[0]);
      return static_cast<float>(nib + kInt4MinVal) * s;
    }
    case KvSideCodec::kUnsupported:
      break;
  }
  return 0.0f;
}

template <int HeadDim>
__device__ __forceinline__ void KvRotateRegsWarpFixed(float (&v)[8], int lane) {
  float t[HeadDim / 32];
#pragma unroll
  for (int r = 0; r < HeadDim / 32; ++r) t[r] = v[r];
  KvNormalizedHadamardWarp<HeadDim>(t, lane);
#pragma unroll
  for (int r = 0; r < HeadDim / 32; ++r) v[r] = t[r];
}

// Rotates one head held as v[r] = row[lane + 32 * r] in FP32. Rotated formats require a power-of-two head_size in
// [32, 256] (CheckKvSideCodecGeometry), and every lane of the warp must call this.
__device__ __forceinline__ void KvRotateRegsWarp(float (&v)[8], int head_size, int lane) {
  switch (head_size) {
    case 32:
      KvRotateRegsWarpFixed<32>(v, lane);
      break;
    case 64:
      KvRotateRegsWarpFixed<64>(v, lane);
      break;
    case 128:
      KvRotateRegsWarpFixed<128>(v, lane);
      break;
    case 256:
      KvRotateRegsWarpFixed<256>(v, lane);
      break;
    default:
      break;
  }
}

// General split-KV flash-decoding kernel supporting independent K/V codecs AND tiered pools.
// One CTA (128 threads = 4 warps) owns one (head_id, token_id, split_id).
// Each warp holds up to 8 channels per lane (supports head_size <= 256).
template <typename T>
__global__ void KvFormatPagedDecodeSplitKernel(const T* __restrict__ query,
                                               KvTieredSet pools,
                                               const float* __restrict__ k_static_scale,
                                               const float* __restrict__ v_static_scale,
                                               const int32_t* __restrict__ block_table,
                                               const int32_t* __restrict__ cu_q,
                                               const int32_t* __restrict__ cu_kv,
                                               const int32_t* __restrict__ seq_valid,
                                               KvFormatPagedAttentionParams params,
                                               int32_t num_splits,
                                               float* __restrict__ partial_out,
                                               float* __restrict__ partial_max,
                                               float* __restrict__ partial_sum) {
  constexpr int kThreads = 128;
  constexpr int kWarps = kThreads / 32;

  const int token_id = blockIdx.x;
  const int head_id = blockIdx.y;
  const int split_id = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int batch_id = KvFindBatch(token_id, cu_q, params.batch_size);
  const int64_t partial_idx = (static_cast<int64_t>(split_id) * params.token_count + token_id) * params.num_heads + head_id;
  if (batch_id < 0 || (seq_valid != nullptr && seq_valid[batch_id] == 0)) {
    if (tid == 0) {
      partial_max[partial_idx] = -FLT_MAX;
      partial_sum[partial_idx] = 0.0f;
    }
    return;
  }

  const int q_index = token_id - cu_q[batch_id];
  const int q_len = cu_q[batch_id + 1] - cu_q[batch_id];
  const int seq_kv_len = cu_kv[batch_id + 1] - cu_kv[batch_id];
  const int query_end = seq_kv_len - q_len + q_index + 1;
  const int kv_len = params.is_causal ? query_end : seq_kv_len;

  const int tokens_per_split = (kv_len + num_splits - 1) / num_splits;
  int kv_begin = split_id * tokens_per_split;
  const int kv_end = min(kv_len, kv_begin + tokens_per_split);
  if (params.local_window_size > 0) {
    kv_begin = max(kv_begin, query_end - params.local_window_size);
  }
  if (kv_begin >= kv_end) {
    if (tid == 0) {
      partial_max[partial_idx] = -FLT_MAX;
      partial_sum[partial_idx] = 0.0f;
    }
    return;
  }

  const int head_size = params.head_size;
  const int kv_head = head_id / (params.num_heads / params.kv_num_heads);
  const T* q_ptr = query + (static_cast<int64_t>(token_id) * params.num_heads + head_id) * head_size;

  // Dynamic shared memory: warp_m[4], warp_l[4], warp_o[4 * head_size]
  extern __shared__ float smem[];
  float* warp_m = smem;
  float* warp_l = warp_m + kWarps;
  float* warp_o = warp_l + kWarps;

  float q_reg[8];
  float v_acc[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int c = lane + 32 * r;
    q_reg[r] = (c < head_size) ? static_cast<float>(q_ptr[c]) : 0.0f;
    v_acc[r] = 0.0f;
  }
  // K is stored rotated, so q.k = (Hq).(Hk); rotate Q here in FP32 rather than materializing it as T.
  if (params.rotate_query) {
    KvRotateRegsWarp(q_reg, head_size, lane);
  }

  const float softcap = params.softcap;
  const float scale = params.scale;
  const float softcap_scale = softcap > 0.0f ? (scale / softcap) : 0.0f;

  float m_w = -FLT_MAX;
  float l_w = 0.0f;

  for (int pos = kv_begin + warp_id; pos < kv_end; pos += kWarps) {
    const int bidx = pos / params.block_size;
    if (bidx >= params.max_num_blocks_per_seq) continue;
    const int block_id = block_table[batch_id * params.max_num_blocks_per_seq + bidx];
    if (block_id < 0) continue;
    const int slot_in_block = pos % params.block_size;

    const uint8_t* k_blk = ResolveBlock(pools.k, block_id);
    const uint8_t* ks_blk = pools.k_side.dev != nullptr ? ResolveBlock(pools.k_side, block_id) : nullptr;
    const uint8_t* v_blk = ResolveBlock(pools.v, block_id);
    const uint8_t* vs_blk = pools.v_side.dev != nullptr ? ResolveBlock(pools.v_side, block_id) : nullptr;

    float dot = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int c = lane + 32 * r;
      if (c < head_size) {
        const float kv = KvReadDecodedChannel(k_blk, ks_blk, k_static_scale, slot_in_block, kv_head,
                                              params.kv_num_heads, head_size, c, params.k_rt);
        dot = fmaf(q_reg[r], kv, dot);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }

    float logit = softcap > 0.0f ? softcap * tanhf(dot * softcap_scale) : dot * scale;
    if (params.relative_query != nullptr) {
      const int distance = query_end - 1 - pos;
      float relative = 0.0f;
      if (lane < 16 && distance >= 0 && distance < 1024) {
        relative = params.relative_query[(static_cast<int64_t>(token_id) * params.num_heads + head_id) * 16 + lane] *
                   params.relative_bias[lane * 1024 + distance];
      }
      for (int off = 16; off > 0; off >>= 1) relative += __shfl_xor_sync(0xffffffffu, relative, off);
      logit += relative;
    }
    const float m_new = fmaxf(m_w, logit);
    const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
    const float p = __expf(logit - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;

#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int c = lane + 32 * r;
      if (c < head_size) {
        const float vv = KvReadDecodedChannel(v_blk, vs_blk, v_static_scale, slot_in_block, kv_head,
                                              params.kv_num_heads, head_size, c, params.v_rt);
        v_acc[r] = fmaf(v_acc[r], alpha, p * vv);
      }
    }
  }

  if (lane == 0) {
    warp_m[warp_id] = m_w;
    warp_l[warp_id] = l_w;
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int c = lane + 32 * r;
    if (c < head_size) {
      warp_o[warp_id * head_size + c] = v_acc[r];
    }
  }
  __syncthreads();

  float m_all = -FLT_MAX;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    if (warp_l[w] > 0.0f) m_all = fmaxf(m_all, warp_m[w]);
  }
  float l_all = 0.0f;
  float w_scales[kWarps];
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    w_scales[w] = (warp_l[w] > 0.0f) ? __expf(warp_m[w] - m_all) : 0.0f;
    l_all += warp_l[w] * w_scales[w];
  }

  float* p_out = partial_out + partial_idx * head_size;
  for (int c = tid; c < head_size; c += kThreads) {
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      acc += warp_o[w * head_size + c] * w_scales[w];
    }
    p_out[c] = acc;
  }
  if (tid == 0) {
    partial_max[partial_idx] = m_all;
    partial_sum[partial_idx] = l_all;
  }
}

template <typename T>
__global__ void KvFormatPagedDecodeMergeKernel(const float* __restrict__ partial_out,
                                               const float* __restrict__ partial_max,
                                               const float* __restrict__ partial_sum,
                                               const T* __restrict__ head_sink,
                                               T* __restrict__ output,
                                               int token_count,
                                               int num_heads,
                                               int head_size,
                                               int num_splits,
                                               bool sink_per_token,
                                               bool rotate_output) {
  __shared__ float row[256];
  const int token_id = blockIdx.x;
  const int head_id = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t th_stride = static_cast<int64_t>(token_count) * num_heads;
  const int64_t base_head = static_cast<int64_t>(token_id) * num_heads + head_id;

  float m = -FLT_MAX;
  for (int s = 0; s < num_splits; ++s) {
    const int64_t idx = static_cast<int64_t>(s) * th_stride + base_head;
    if (partial_sum[idx] > 0.0f) {
      m = fmaxf(m, partial_max[idx]);
    }
  }
  float l = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const int64_t idx = static_cast<int64_t>(s) * th_stride + base_head;
    const float ps = partial_sum[idx];
    if (ps > 0.0f) {
      l += ps * __expf(partial_max[idx] - m);
    }
  }
  float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  if (head_sink != nullptr && l > 0.0f) {
    // The sink joins the softmax denominator only; rescale every split to the new running max.
    const float sink = static_cast<float>(head_sink[sink_per_token ? base_head : head_id]);
    const float m_new = fmaxf(m, sink);
    const float l_new = l * __expf(m - m_new) + __expf(sink - m_new);
    inv_l = (l_new > 0.0f) ? (1.0f / l_new) : 0.0f;
    m = m_new;
  }

  T* out_row = output + base_head * head_size;
  for (int c = tid; c < head_size; c += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const int64_t idx = static_cast<int64_t>(s) * th_stride + base_head;
      if (partial_sum[idx] > 0.0f) {
        acc += partial_out[idx * head_size + c] * __expf(partial_max[idx] - m);
      }
    }
    if (rotate_output) {
      row[c] = acc * inv_l;
    } else {
      out_row[c] = static_cast<T>(acc * inv_l);
    }
  }
  if (!rotate_output) return;
  // V is stored rotated: apply the inverse rotation (H^T = H) before narrowing to T.
  __syncthreads();
  if (tid < 32) {
    float v[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int c = tid + 32 * r;
      v[r] = c < head_size ? row[c] : 0.0f;
    }
    KvRotateRegsWarp(v, head_size, tid);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int c = tid + 32 * r;
      if (c < head_size) out_row[c] = static_cast<T>(v[r]);
    }
  }
}

}  // namespace

Status ResolveKvSideRuntime(const KvFormat& fmt,
                            int32_t storage_elem_type,
                            KVQuantizationType legacy_quant,
                            int32_t head_size,
                            KvFormatSideRuntime& out) {
  out = KvFormatSideRuntime{};
  KvFormat effective = fmt;
  if (fmt.IsAuto()) {
    // No format attribute: derive the format from the cache element type and the legacy quant attribute.
    effective = KvFormat{};
    switch (storage_elem_type) {
      case kDataTypeFloat16:
      case kDataTypeBFloat16:
        // Matches the standard path, which rejects quantization of a native cache rather than ignoring it.
        if (legacy_quant != KVQuantizationType::NONE) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                 "PagedAttention (CUDA): a quantization type requires an INT8, FP8, or INT4 KV cache, "
                                 "but the cache element type is ",
                                 storage_elem_type);
        }
        effective.element =
            storage_elem_type == kDataTypeFloat16 ? KvLogicalType::kFloat16 : KvLogicalType::kBFloat16;
        break;
      case kDataTypeInt8:
      case kDataTypeFloat8E4M3FN:
      case kDataTypeUint8:
        effective.encoding = KvEncoding::kScalarLinear;
        effective.element = storage_elem_type == kDataTypeInt8           ? KvLogicalType::kInt8
                            : storage_elem_type == kDataTypeFloat8E4M3FN ? KvLogicalType::kFloat8E4M3FN
                                                                         : KvLogicalType::kInt4;
        effective.scale.type = kDataTypeFloat;
        effective.scale.granularity = static_cast<KvQuantGranularity>(static_cast<int>(legacy_quant));
        break;
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                               "PagedAttention (CUDA): unsupported KV cache element type ", storage_elem_type);
    }
  }

  const KvSideCodecInfo info = ClassifyKvSideCodec(effective, storage_elem_type);
  if (info.kind == KvSideCodec::kUnsupported) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "PagedAttention (CUDA): KV cache format '",
                           KvFormatToString(effective), "' is not implemented: ", info.reason);
  }
  // Format attributes come from the model as written, so the kernels' group and rotation geometry is enforced here
  // (e.g. int8_g64 at head_dim 32 would encode nothing).
  {
    std::string geometry_reason;
    if (!CheckKvSideCodecGeometry(info, head_size, geometry_reason)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "PagedAttention (CUDA): KV cache format '",
                             KvFormatToString(effective), "': ", geometry_reason);
    }
  }
  const auto layout = effective.Layout(head_size, storage_elem_type);
  if (layout.data_type != storage_elem_type) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "PagedAttention (CUDA): KV cache format '",
                           KvFormatToString(effective), "' stores element type ", layout.data_type,
                           " but the cache tensor has element type ", storage_elem_type);
  }
  out.codec = info.kind;
  out.rotate_hadamard = info.rotate_hadamard;
  out.static_per_channel = info.static_per_channel;
  out.data_extent = static_cast<int32_t>(layout.data_extent);
  out.side_extent = static_cast<int32_t>(layout.side_extent);
  out.data_elem_bytes = KvTensorDataTypeSize(layout.data_type);
  out.side_elem_bytes = layout.HasSidePlane() ? KvTensorDataTypeSize(layout.side_type) : 0;
  out.side_elem_type = layout.HasSidePlane() ? layout.side_type : 0;
  return Status::OK();
}

Status LaunchSanitizeTieredBlockTable(const int32_t* block_table,
                                      int32_t* sanitized_block_table,
                                      size_t element_count,
                                      int32_t total_blocks,
                                      cudaStream_t stream) {
  if (element_count == 0) return Status::OK();
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((element_count + kThreads - 1) / kThreads);
  SanitizeTieredBlockTableKernel<<<blocks, kThreads, 0, stream>>>(
      block_table, sanitized_block_table, element_count, total_blocks);
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchKvStageGather(const int32_t* block_table,
                           const int32_t* cumulative_seqlens_kv,
                           int32_t* rewritten_block_table,
                           int32_t* host_id_list,
                           int32_t* hash_table,
                           int32_t hash_capacity,
                           int32_t* ctl,
                           const KvTieredSet& host_pools,
                           uint8_t* stage_base,
                           int32_t stage_blocks,
                           int32_t batch_size,
                           int32_t max_num_blocks_per_seq,
                           int32_t block_size,
                           int32_t dev_blocks,
                           int32_t host_blocks,
                           KvTieredSet& out_staged_pools,
                           cudaStream_t stream) {
  ORT_RETURN_IF(stage_blocks <= 0 || host_blocks <= 0 || stage_base == nullptr,
                "LaunchKvStageGather requires a non-empty stage and host pool.");
  ORT_RETURN_IF(hash_capacity <= 0 || (hash_capacity & (hash_capacity - 1)) != 0 || hash_table == nullptr,
                "LaunchKvStageGather requires a power-of-two page table.");
  KvStageBuildPlanKernel<<<1, kKvStagePlanThreads, 0, stream>>>(
      block_table, cumulative_seqlens_kv, rewritten_block_table, host_id_list, hash_table, ctl, hash_capacity,
      batch_size, max_num_blocks_per_seq, block_size, dev_blocks, host_blocks, stage_blocks);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  // Partition stage_base into per-tensor slabs laid out exactly as KvStageBytes() sizes them.
  out_staged_pools = host_pools;
  const int copy_grid = std::min(stage_blocks, 256);
  constexpr int kCopyThreads = 256;
  size_t off = 0;
  for (KvTieredPools* t : {&out_staged_pools.k, &out_staged_pools.v, &out_staged_pools.k_side,
                           &out_staged_pools.v_side}) {
    if (t->host == nullptr || t->block_stride == 0) continue;
    uint8_t* slab = stage_base + off;
    off += (static_cast<size_t>(stage_blocks) * t->block_stride + 15U) & ~size_t{15U};
    KvStageCopyBlocksKernel<<<copy_grid, kCopyThreads, 0, stream>>>(
        host_id_list, ctl, t->host, slab, t->block_stride, stage_blocks);
    t->stage = slab;
    t->stage_blocks = stage_blocks;
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status LaunchKvFormatAppendOneSide(const T* src,
                                   void* cache_dev,
                                   void* side_dev,
                                   const float* static_scale,
                                   const int32_t* block_table,
                                   const int32_t* past_seqlens,
                                   const int32_t* cu_q,
                                   const int32_t* seq_valid,
                                   const int32_t* slot_mapping,
                                   int src_stride,
                                   const KvFormatSideRuntime& rt,
                                   const KvFormatPagedAttentionParams& p,
                                   int32_t* err_flag,
                                   cudaStream_t stream) {
  if (src == nullptr || cache_dev == nullptr || p.token_count <= 0) return Status::OK();
  constexpr int kWarpsPerBlock = 8;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int total_units = p.token_count * p.kv_num_heads;
  const int blocks = (total_units - 1) / kWarpsPerBlock + 1;
  const int64_t dev_num_slots = static_cast<int64_t>(p.num_device_blocks) * p.block_size;
  const size_t smem_bytes =
      (rt.codec == KvSideCodec::kNvfp4G16Fp8 || rt.codec == KvSideCodec::kInt4PerTokenHeadFp32 ||
       rt.codec == KvSideCodec::kInt4StaticFp32)
          ? static_cast<size_t>(kWarpsPerBlock) * static_cast<size_t>(p.head_size) * sizeof(float)
          : 0U;

  auto launch = [&](auto head_dim_tag) {
    constexpr int HD = decltype(head_dim_tag)::value;
    KvFormatAppendSideWarpKernel<T, HD><<<blocks, kThreads, smem_bytes, stream>>>(
        src, cache_dev, side_dev, static_scale, block_table, past_seqlens, cu_q, seq_valid, slot_mapping,
        p.batch_size, p.token_count, p.kv_num_heads, p.block_size, dev_num_slots,
        p.max_num_blocks_per_seq, src_stride, rt, err_flag);
  };
  switch (p.head_size) {
    case 32:
      launch(std::integral_constant<int, 32>{});
      break;
    case 64:
      launch(std::integral_constant<int, 64>{});
      break;
    case 96:
      launch(std::integral_constant<int, 96>{});
      break;
    case 128:
      launch(std::integral_constant<int, 128>{});
      break;
    case 160:
      launch(std::integral_constant<int, 160>{});
      break;
    case 192:
      launch(std::integral_constant<int, 192>{});
      break;
    case 224:
      launch(std::integral_constant<int, 224>{});
      break;
    case 256:
      launch(std::integral_constant<int, 256>{});
      break;
    default:
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "KvFormatAppend requires head_size to be a multiple of 32 up to 256, got ", p.head_size);
  }
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchKvFormatAppend(bool is_bf16,
                            const void* key,
                            const void* value,
                            void* key_cache_dev,
                            void* value_cache_dev,
                            void* k_side_dev,
                            void* v_side_dev,
                            const float* k_static_scale,
                            const float* v_static_scale,
                            const int32_t* block_table,
                            const int32_t* past_seqlens,
                            const int32_t* cumulative_seqlens_q,
                            const int32_t* sequence_validity,
                            const int32_t* slot_mapping,
                            const KvFormatPagedAttentionParams& params,
                            int32_t* err_flag,
                            cudaStream_t stream) {
  if (is_bf16) {
    ORT_RETURN_IF_ERROR(LaunchKvFormatAppendOneSide<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(key), key_cache_dev, k_side_dev, k_static_scale, block_table,
        past_seqlens, cumulative_seqlens_q, sequence_validity, slot_mapping, params.key_stride,
        params.k_rt, params, err_flag, stream));
    if (value_cache_dev != nullptr && value != nullptr) {
      ORT_RETURN_IF_ERROR(LaunchKvFormatAppendOneSide<__nv_bfloat16>(
          static_cast<const __nv_bfloat16*>(value), value_cache_dev, v_side_dev, v_static_scale, block_table,
          past_seqlens, cumulative_seqlens_q, sequence_validity, slot_mapping, params.value_stride,
          params.v_rt, params, err_flag, stream));
    }
    return Status::OK();
  }
  ORT_RETURN_IF_ERROR(LaunchKvFormatAppendOneSide<half>(
      static_cast<const half*>(key), key_cache_dev, k_side_dev, k_static_scale, block_table,
      past_seqlens, cumulative_seqlens_q, sequence_validity, slot_mapping, params.key_stride,
      params.k_rt, params, err_flag, stream));
  if (value_cache_dev != nullptr && value != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchKvFormatAppendOneSide<half>(
        static_cast<const half*>(value), value_cache_dev, v_side_dev, v_static_scale, block_table,
        past_seqlens, cumulative_seqlens_q, sequence_validity, slot_mapping, params.value_stride,
        params.v_rt, params, err_flag, stream));
  }
  return Status::OK();
}

template <typename T>
__global__ void KvPoisonOutputKernel(T* __restrict__ out, int64_t n, const int32_t* __restrict__ err_flag,
                                     int32_t* __restrict__ host_err_flag) {
  const int32_t code = *err_flag;
  if (code == 0) return;
  if (blockIdx.x == 0 && threadIdx.x == 0 && host_err_flag != nullptr) {
    *reinterpret_cast<volatile int32_t*>(host_err_flag) = code;
  }
  const T nan_v = static_cast<T>(NAN);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = nan_v;
  }
}

Status LaunchKvPoisonOutputIfFlagged(bool is_bf16, void* output, int64_t elements, const int32_t* err_flag,
                                     int32_t* host_err_flag, cudaStream_t stream) {
  if (elements <= 0 || err_flag == nullptr) return Status::OK();
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((elements + kThreads - 1) / kThreads, 1024));
  if (is_bf16) {
    KvPoisonOutputKernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(output), elements, err_flag, host_err_flag);
  } else {
    KvPoisonOutputKernel<half><<<blocks, kThreads, 0, stream>>>(
        static_cast<half*>(output), elements, err_flag, host_err_flag);
  }
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchKvFormatRotateHeads(bool is_bf16, const void* src, void* dst,
                                 int64_t total_heads, int32_t head_dim, cudaStream_t stream) {
  if (is_bf16) {
    return CUDA_CALL(LaunchKvRotateHeads<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst), total_heads, head_dim, stream));
  }
  return CUDA_CALL(LaunchKvRotateHeads<half>(
      static_cast<const half*>(src), static_cast<half*>(dst), total_heads, head_dim, stream));
}

template <typename T>
__global__ void KvFormatOutputGateKernel(T* output, const T* gate, int64_t elements) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < elements) {
    output[i] = static_cast<T>(static_cast<float>(output[i]) /
                               (1.0f + expf(-static_cast<float>(gate[i]))));
  }
}

Status LaunchKvFormatOutputGate(bool is_bf16, void* output, const void* gate,
                                int64_t elements, cudaStream_t stream) {
  if (elements == 0) return Status::OK();
  const int blocks = static_cast<int>((elements + 255) / 256);
  if (is_bf16) {
    KvFormatOutputGateKernel<<<blocks, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(output), static_cast<const __nv_bfloat16*>(gate), elements);
  } else {
    KvFormatOutputGateKernel<<<blocks, 256, 0, stream>>>(
        static_cast<half*>(output), static_cast<const half*>(gate), elements);
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status LaunchKvFormatPagedDecodeTyped(const T* query,
                                      const KvTieredSet& pools,
                                      const float* k_static_scale,
                                      const float* v_static_scale,
                                      const T* head_sink,
                                      const int32_t* block_table,
                                      const int32_t* cumulative_seqlens_q,
                                      const int32_t* cumulative_seqlens_kv,
                                      const int32_t* sequence_validity,
                                      const KvFormatPagedAttentionParams& params,
                                      int32_t num_splits,
                                      float* partial_out,
                                      float* partial_max,
                                      float* partial_sum,
                                      T* output,
                                      cudaStream_t stream) {
  ORT_RETURN_IF(params.head_size > 256,
                "KvFormatPagedDecode supports head_size <= 256, got ", params.head_size);
  // Tokens go on grid x (up to 2^31 - 1); grid y/z are capped at 65535, which a long prefill can exceed.
  const dim3 split_grid(params.token_count, params.num_heads, num_splits);
  const size_t smem_bytes = (4 * 2 + 4 * static_cast<size_t>(params.head_size)) * sizeof(float);
  KvFormatPagedDecodeSplitKernel<T><<<split_grid, 128, smem_bytes, stream>>>(
      query, pools, k_static_scale, v_static_scale, block_table, cumulative_seqlens_q,
      cumulative_seqlens_kv, sequence_validity, params, num_splits,
      partial_out, partial_max, partial_sum);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  const dim3 merge_grid(params.token_count, params.num_heads);
  const int merge_threads = std::min(256, ((params.head_size + 31) / 32) * 32);
  KvFormatPagedDecodeMergeKernel<T><<<merge_grid, merge_threads, 0, stream>>>(
      partial_out, partial_max, partial_sum, head_sink, output,
      params.token_count, params.num_heads, params.head_size, num_splits, params.sink_per_token,
      params.rotate_output);
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchKvFormatPagedDecode(bool is_bf16,
                                 const void* query,
                                 const KvTieredSet& pools,
                                 const float* k_static_scale,
                                 const float* v_static_scale,
                                 const void* head_sink,
                                 const int32_t* block_table,
                                 const int32_t* cumulative_seqlens_q,
                                 const int32_t* cumulative_seqlens_kv,
                                 const int32_t* sequence_validity,
                                 const KvFormatPagedAttentionParams& params,
                                 int32_t num_splits,
                                 float* partial_out,
                                 float* partial_max,
                                 float* partial_sum,
                                 void* output,
                                 cudaStream_t stream) {
  if (is_bf16) {
    return LaunchKvFormatPagedDecodeTyped<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(query), pools, k_static_scale, v_static_scale,
        static_cast<const __nv_bfloat16*>(head_sink), block_table, cumulative_seqlens_q,
        cumulative_seqlens_kv, sequence_validity, params, num_splits,
        partial_out, partial_max, partial_sum, static_cast<__nv_bfloat16*>(output), stream);
  }
  return LaunchKvFormatPagedDecodeTyped<half>(
      static_cast<const half*>(query), pools, k_static_scale, v_static_scale,
      static_cast<const half*>(head_sink), block_table, cumulative_seqlens_q,
      cumulative_seqlens_kv, sequence_validity, params, num_splits,
      partial_out, partial_max, partial_sum, static_cast<half*>(output), stream);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
