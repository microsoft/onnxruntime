// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// SealKV k4v4_cptc (arXiv:2612.02036v1) dynamic KV cache kernels for CUDA DynamicSparseAttention:
//   - Seed-0 Randomized Hadamard Transform (RHT): balanced +-1 signs + normalized Sylvester Hadamard
//   - Three-region cache: BF16 prefix sink [0, 128), sealed CPTC+BMS interior [128, sealed_end),
//     BF16 recent ring window [sealed_end, total_length) (256-slot ring, seal margin 224)
//   - 16-token Block-Mean Subtraction (BMS) with INT4 offset-binary mean records in block-structured side planes
//   - Warp-level L=10, b=4 centered-boundary tail-biting CPTC Viterbi encoder (codebook in registers)
//   - DynamicSparseAttentionCptcTcKernel: FP16 Tensor-Core (m16n8k16) prefill and split-K decode for head_dim=256
//   - DsaCptcReferenceKernel: exact FP32 reference fallback for head_dim in {32, 64, 128, 256} and parity testing.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

#include "contrib_ops/cuda/bert/dynamic_sparse_attention_dynamic_kv.cuh"
#include "contrib_ops/cuda/bert/dynamic_sparse_attention_impl.h"
#include "contrib_ops/cuda/bert/dynamic_sparse_attention_prefill.cuh"
#include "contrib_ops/cuda/bert/kv_cache_codecs.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace dsa_cptc {

constexpr int kCptcThreads = 128;
constexpr int kCptcDecodeCandTile = 32;
constexpr int kCptcPrefillCandTile = 64;
constexpr int kCptcHeadDim = 256;
constexpr int kCptcMaxGroup = 16;
constexpr int kCptcQStride = kCptcHeadDim + 8;  // 264 halfs
constexpr int kCptcCodeStride = 144;            // 128 bytes codes + 4 wrap bytes + 12 pad (9 * 16)
constexpr int kCptcMeanStride = 144;            // 128 bytes INT4 BMS means + 16 pad (9 * 16)
constexpr int kCptcWarmBridge = 8;

// Matches KvFormat::Layout(head_dim) for k4v4_cptc (B=16, mb=4).
constexpr int SealKvSideExtent(int head_dim) {
  const int block_bytes = kDsaCptcBlockSize * 2 + (head_dim / 2) + 4;
  const int per_row = (block_bytes + kDsaCptcBlockSize - 1) / kDsaCptcBlockSize;
  return (per_row + 3) & ~3;
}

constexpr int SealKvBlockSideBytes(int head_dim) {
  return kDsaCptcBlockSize * SealKvSideExtent(head_dim);
}

__device__ __forceinline__ int SealKvSealTarget(int total_length) {
  const int raw = total_length - kDsaCptcSealMargin;
  if (raw <= kDsaCptcSinkTokens) return kDsaCptcSinkTokens;
  return (raw / kDsaCptcBlockSize) * kDsaCptcBlockSize;
}

// IEEE BF16 0x4300 == 128.0f (ULP == 1.0), so (0x4300 | u) - 136.0bf == float(u - 8) bit-exactly for u in 0..15
// (SealKV Appendix G / Section 3.3).
__device__ __forceinline__ __nv_bfloat16 Int4OffsetNibbleToBf16(uint32_t u) {
  const uint16_t bits = static_cast<uint16_t>(0x4300u | (u & 0xFu));
  const uint16_t bias_bits = 0x4308u;  // 136.0bf
  return __hsub(*reinterpret_cast<const __nv_bfloat16*>(&bits),
                *reinterpret_cast<const __nv_bfloat16*>(&bias_bits));
}

__device__ __forceinline__ __nv_bfloat162 Int4OffsetByteToBf162(uint8_t byte) {
  const uint32_t packed = (0x4300u | (static_cast<uint32_t>(byte) & 0xFu)) |
                          ((0x4300u | ((static_cast<uint32_t>(byte) >> 4) & 0xFu)) << 16);
  const uint32_t bias_packed = 0x43084308u;  // (136.0bf, 136.0bf)
  return __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&packed),
                 *reinterpret_cast<const __nv_bfloat162*>(&bias_packed));
}

__device__ __forceinline__ uint32_t Bf162ToBits(__nv_bfloat162 v) {
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Pack two zero-extended 16-bit BF16 values into one 32-bit MMA operand via IMAD (offloads ALU/PRMT pipe).
__device__ __forceinline__ uint32_t PackBf16Imad(uint32_t lo, uint32_t hi) {
  uint32_t out;
  asm("mad.lo.u32 %0, %1, 65536, %2;\n" : "=r"(out) : "r"(hi), "r"(lo));
  return out;
}

__device__ __forceinline__ uint32_t WarpReduceMinU32(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_min_sync(0xffffffffu, v);
#else
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = min(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
#endif
}

// Pack two INT4 offset-binary nibbles as exact BF16 (128 + u) without subtracting 136 (cancelled after MMA).
__device__ __forceinline__ uint32_t Int4OffsetByteToBf162Plus128(uint8_t byte) {
  return (0x4300u | (static_cast<uint32_t>(byte) & 0xFu)) |
         ((0x4300u | ((static_cast<uint32_t>(byte) >> 4) & 0xFu)) << 16);
}

// Shared warp helper: loads one K or V row, applies optional K-RMSNorm/RoPE (warp 0), and applies forward RHT.
template <typename T, int kHeadDim>
__device__ __forceinline__ void LoadAndRhtRotateRowWarp(
    const T* __restrict__ query,
    const T* __restrict__ key,
    const T* __restrict__ value,
    const int64_t* __restrict__ position_ids,
    const T* __restrict__ cos_cache,
    const T* __restrict__ sin_cache,
    const T* __restrict__ k_norm_weight,
    float* __restrict__ row_s,
    int row,
    int kv_head,
    int write_pos,
    int query_hidden_size,
    int kv_hidden_size,
    int packed_stride,
    int rotary_dim,
    int rotary_max_position,
    int rotary_offset,
    bool rotary_interleaved,
    bool is_packed_qkv,
    float qk_norm_epsilon,
    bool query_fp16,
    bool key_fp16,
    bool value_fp16,
    bool rotary_fp32,
    bool norm_fp32,
    int warp,
    int lane,
    float (&vals)[kHeadDim / 32]) {
  constexpr int R = kHeadDim / 32;
  const T* src_ptr = nullptr;
  int64_t src_base = 0;
  bool src_fp16 = false;
  if (warp == 0) {
    src_ptr = is_packed_qkv ? query : key;
    src_base = is_packed_qkv
                   ? (static_cast<int64_t>(row) * packed_stride + query_hidden_size + kv_head * kHeadDim)
                   : (static_cast<int64_t>(row) * kv_hidden_size + kv_head * kHeadDim);
    src_fp16 = is_packed_qkv ? query_fp16 : key_fp16;
  } else {
    src_ptr = is_packed_qkv ? query : value;
    src_base = is_packed_qkv
                   ? (static_cast<int64_t>(row) * packed_stride + query_hidden_size + kv_hidden_size +
                      kv_head * kHeadDim)
                   : (static_cast<int64_t>(row) * kv_hidden_size + kv_head * kHeadDim);
    src_fp16 = is_packed_qkv ? query_fp16 : value_fp16;
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    vals[r] = dsa_dynamic_kv::LoadAsFloat(src_ptr, src_base + lane + 32 * r, src_fp16);
  }

  if (warp == 0 && (k_norm_weight != nullptr || rotary_dim > 0)) {
    if (k_norm_weight != nullptr) {
      float ss = 0.0f;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        ss += vals[r] * vals[r];
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, offset);
      }
      const float inv_rms = rsqrtf(ss / static_cast<float>(kHeadDim) + qk_norm_epsilon);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        const float w = norm_fp32 ? reinterpret_cast<const float*>(k_norm_weight)[d]
                                  : dsa_dynamic_kv::LoadAsFloat(k_norm_weight, d, false);
        vals[r] = vals[r] * inv_rms * w;
      }
    }
    if (rotary_dim > 0) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        row_s[lane + 32 * r] = vals[r];
      }
      __syncwarp();
      const int64_t pos = position_ids == nullptr ? static_cast<int64_t>(write_pos) : position_ids[row];
      if (pos >= 0 && pos < rotary_max_position) {
        const int half_rot = rotary_dim / 2;
        const int64_t rot_base = pos * half_rot;
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int d = lane + 32 * r;
          const int rel = d - rotary_offset;
          if (rel >= 0 && rel < rotary_dim) {
            if (rotary_interleaved) {
              const int pair = rel >> 1;
              const float c = rotary_fp32 ? reinterpret_cast<const float*>(cos_cache)[rot_base + pair]
                                          : dsa_dynamic_kv::LoadAsFloat(cos_cache, rot_base + pair, false);
              const float sn = rotary_fp32 ? reinterpret_cast<const float*>(sin_cache)[rot_base + pair]
                                           : dsa_dynamic_kv::LoadAsFloat(sin_cache, rot_base + pair, false);
              const float x0 = row_s[rotary_offset + 2 * pair];
              const float x1 = row_s[rotary_offset + 2 * pair + 1];
              vals[r] = (rel & 1) == 0 ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
            } else {
              const bool first_half = rel < half_rot;
              const int pair = first_half ? rel : (rel - half_rot);
              const float c = rotary_fp32 ? reinterpret_cast<const float*>(cos_cache)[rot_base + pair]
                                          : dsa_dynamic_kv::LoadAsFloat(cos_cache, rot_base + pair, false);
              const float sn = rotary_fp32 ? reinterpret_cast<const float*>(sin_cache)[rot_base + pair]
                                           : dsa_dynamic_kv::LoadAsFloat(sin_cache, rot_base + pair, false);
              const float x0 = row_s[rotary_offset + pair];
              const float x1 = row_s[rotary_offset + half_rot + pair];
              vals[r] = first_half ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
            }
          }
        }
      }
      __syncwarp();
    }
  }

  KvRhtForwardWarp<kHeadDim>(vals, lane);
}

// ---- Prefill Step 1: Rotate incoming chunk K/V -> chunk_rot (BF16) + Sink [0, P) ----
// Grid: (batch_size * sequence_length, kv_num_heads), Block: 64 (warp 0 = K, warp 1 = V).

template <typename T, int kHeadDim>
__global__ void DsaCptcRotateChunkKernel(
    const T* __restrict__ query,
    const T* __restrict__ key,
    const T* __restrict__ value,
    __nv_bfloat16* __restrict__ chunk_rot_k,
    __nv_bfloat16* __restrict__ chunk_rot_v,
    DsaCptcDenseCache dense,
    const int32_t* __restrict__ seqlens_k,
    const int64_t* __restrict__ position_ids,
    const T* __restrict__ cos_cache,
    const T* __restrict__ sin_cache,
    const T* __restrict__ k_norm_weight,
    int total_rows,
    int sequence_length,
    int kv_num_heads,
    int query_hidden_size,
    int kv_hidden_size,
    int packed_stride,
    int capacity,
    int rotary_dim,
    int rotary_max_position,
    int rotary_offset,
    bool rotary_interleaved,
    bool is_packed_qkv,
    float qk_norm_epsilon,
    bool query_fp16,
    bool key_fp16,
    bool value_fp16,
    bool rotary_fp32,
    bool norm_fp32) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= total_rows) return;
  const int kv_head = static_cast<int>(blockIdx.y);
  const int batch = row / sequence_length;
  const int s = row - batch * sequence_length;
  const int total_length = seqlens_k[batch] + 1;
  if (total_length < sequence_length || total_length > capacity) return;
  const int write_pos = total_length - sequence_length + s;
  if (write_pos < 0 || write_pos >= capacity) return;

  if (s == 0 && kv_head == 0 && threadIdx.x == 0 && write_pos == 0) {
    dense.sealed_end[batch] = kDsaCptcSinkTokens;
  }

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int R = kHeadDim / 32;
  __shared__ float smem_rows[2][kHeadDim];
  float vals[R];
  LoadAndRhtRotateRowWarp<T, kHeadDim>(
      query, key, value, position_ids, cos_cache, sin_cache, k_norm_weight, smem_rows[warp],
      row, kv_head, write_pos, query_hidden_size, kv_hidden_size, packed_stride,
      rotary_dim, rotary_max_position, rotary_offset, rotary_interleaved, is_packed_qkv,
      qk_norm_epsilon, query_fp16, key_fp16, value_fp16, rotary_fp32, norm_fp32, warp, lane, vals);

  const int64_t chunk_slot = (static_cast<int64_t>(batch) * kv_num_heads + kv_head) * sequence_length + s;
  __nv_bfloat16* chunk_dst = (warp == 0 ? chunk_rot_k : chunk_rot_v) + chunk_slot * kHeadDim;
  __nv_bfloat16* sink_dst =
      write_pos < kDsaCptcSinkTokens
          ? (reinterpret_cast<__nv_bfloat16*>(warp == 0 ? dense.sink_key : dense.sink_value) +
             ((static_cast<int64_t>(batch) * kv_num_heads + kv_head) * kDsaCptcSinkTokens + write_pos) * kHeadDim)
          : nullptr;

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const __nv_bfloat16 bf = __float2bfloat16(vals[r]);
    const int d = lane + 32 * r;
    chunk_dst[d] = bf;
    if (sink_dst != nullptr) {
      sink_dst[d] = bf;
    }
  }
}

// ---- Fused SealKV Block Sealer: BMS INT4 Mean + Residual Std + L=10 b=4 Tail-Biting Viterbi ----
// One CTA (128 threads = 4 warps) seals one 16-token block for one (batch, kv_head, role in {K, V}).
// Dynamic shared memory layout (46,208 B at head_dim=256).

template <int kHeadDim>
constexpr size_t SealBlocksSharedBytes() {
  return static_cast<size_t>(kDsaCptcBlockSize) * kHeadDim * sizeof(__nv_bfloat16) +  // sBlock
         static_cast<size_t>(kHeadDim) * sizeof(float) +                              // sMuHat
         static_cast<size_t>(4) * kHeadDim * sizeof(__half) +                         // sNorm
         static_cast<size_t>(4) * 64 * sizeof(__half) +                               // sCost (FP16)
         static_cast<size_t>(4) * kCptcWarmBridge * 32 * sizeof(uint8_t) +            // sWarmBp
         static_cast<size_t>(4) * kHeadDim * 32 * sizeof(uint8_t) +                   // sBp
         static_cast<size_t>(4) * (kHeadDim / 2) * sizeof(uint8_t);                   // sPack
}

template <int kHeadDim, bool kFromPrefill, bool kKeyOnly = false>
__global__ void __launch_bounds__(128, 2) DsaCptcSealBlocksKernel(
    const __nv_bfloat16* __restrict__ chunk_rot_k,
    const __nv_bfloat16* __restrict__ chunk_rot_v,
    DsaCptcDenseCache dense,
    uint8_t* __restrict__ present_key,
    uint8_t* __restrict__ present_value,
    uint8_t* __restrict__ key_side,
    uint8_t* __restrict__ value_side,
    const int32_t* __restrict__ seqlens_k,
    int sequence_length,
    int kv_num_heads,
    int capacity) {
  const int batch = static_cast<int>(blockIdx.z);
  const int kv_head = kKeyOnly ? static_cast<int>(blockIdx.y) : (static_cast<int>(blockIdx.y) >> 1);
  const int is_val = kKeyOnly ? 0 : (static_cast<int>(blockIdx.y) & 1);

  const int total_length = seqlens_k[batch] + 1;
  if (total_length < sequence_length || total_length > capacity) return;
  const int chunk_start = total_length - sequence_length;
  if constexpr (!kFromPrefill) {
    if (chunk_start <= 0) return;
  }

  const int seal_target = SealKvSealTarget(total_length);
  const int cur_sealed = (kFromPrefill && chunk_start == 0)
                             ? kDsaCptcSinkTokens
                             : max(kDsaCptcSinkTokens, dense.sealed_end[batch]);
  const int b_start = cur_sealed + static_cast<int>(blockIdx.x) * kDsaCptcBlockSize;
  if (b_start + kDsaCptcBlockSize > seal_target || b_start + kDsaCptcBlockSize > capacity) return;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* sBlock = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  float* sMuHat = reinterpret_cast<float*>(sBlock + kDsaCptcBlockSize * kHeadDim);
  __half* sNorm = reinterpret_cast<__half*>(sMuHat + kHeadDim);
  __half* sCost = reinterpret_cast<__half*>(sNorm + 4 * kHeadDim);
  uint8_t* sWarmBp = reinterpret_cast<uint8_t*>(sCost + 4 * 64);
  uint8_t* sBp = sWarmBp + 4 * kCptcWarmBridge * 32;
  uint8_t* sPack = sBp + 4 * kHeadDim * 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t bh = static_cast<int64_t>(batch) * kv_num_heads + kv_head;
  const __nv_bfloat16* ring_base =
      reinterpret_cast<const __nv_bfloat16*>(is_val ? dense.ring_value : dense.ring_key) +
      bh * kDsaCptcRingTokens * kHeadDim;
  const __nv_bfloat16* chunk_base =
      kFromPrefill ? ((is_val ? chunk_rot_v : chunk_rot_k) + bh * sequence_length * kHeadDim) : nullptr;

  // Step 1: Gather 16 rotated BF16 rows into sBlock.
  for (int i = tid; i < kDsaCptcBlockSize * kHeadDim; i += 128) {
    const int t = i / kHeadDim;
    const int d = i - t * kHeadDim;
    const int pos = b_start + t;
    if constexpr (kFromPrefill) {
      if (pos >= chunk_start) {
        sBlock[i] = chunk_base[static_cast<int64_t>(pos - chunk_start) * kHeadDim + d];
      } else {
        sBlock[i] = ring_base[static_cast<int64_t>(pos & (kDsaCptcRingTokens - 1)) * kHeadDim + d];
      }
    } else {
      sBlock[i] = ring_base[static_cast<int64_t>(pos & (kDsaCptcRingTokens - 1)) * kHeadDim + d];
    }
  }
  __syncthreads();

  // Step 2: Compute exact FP32 per-channel block mean mu_j, quantize to INT4 offset-binary (m_j, u_j), store BMS record.
  constexpr int kSideExt = SealKvSideExtent(kHeadDim);
  constexpr int kBlockSideBytes = SealKvBlockSideBytes(kHeadDim);
  const int64_t kv_head_slots = bh * capacity;
  const int blk_idx = b_start >> 4;
  uint8_t* blk_side = (is_val ? value_side : key_side) + kv_head_slots * kSideExt +
                      static_cast<int64_t>(blk_idx) * kBlockSideBytes;

  float local_max = 0.0f;
  for (int d = tid; d < kHeadDim; d += 128) {
    // Fixed pairwise FP32 summation tree over 16 rows (SealKV Appendix G).
    float s0 = __bfloat162float(sBlock[0 * kHeadDim + d]) + __bfloat162float(sBlock[1 * kHeadDim + d]);
    float s1 = __bfloat162float(sBlock[2 * kHeadDim + d]) + __bfloat162float(sBlock[3 * kHeadDim + d]);
    float s2 = __bfloat162float(sBlock[4 * kHeadDim + d]) + __bfloat162float(sBlock[5 * kHeadDim + d]);
    float s3 = __bfloat162float(sBlock[6 * kHeadDim + d]) + __bfloat162float(sBlock[7 * kHeadDim + d]);
    float s4 = __bfloat162float(sBlock[8 * kHeadDim + d]) + __bfloat162float(sBlock[9 * kHeadDim + d]);
    float s5 = __bfloat162float(sBlock[10 * kHeadDim + d]) + __bfloat162float(sBlock[11 * kHeadDim + d]);
    float s6 = __bfloat162float(sBlock[12 * kHeadDim + d]) + __bfloat162float(sBlock[13 * kHeadDim + d]);
    float s7 = __bfloat162float(sBlock[14 * kHeadDim + d]) + __bfloat162float(sBlock[15 * kHeadDim + d]);
    const float mu = (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) * (1.0f / 16.0f);
    sMuHat[d] = mu;
    local_max = fmaxf(local_max, fabsf(mu));
  }
  local_max = KvWarpMax(local_max);
  __shared__ float sWarpMax[4];
  if (lane == 0) sWarpMax[warp] = local_max;
  __syncthreads();
  const float max_abs = fmaxf(fmaxf(sWarpMax[0], sWarpMax[1]), fmaxf(sWarpMax[2], sWarpMax[3]));
  const __half m_h = __float2half_rn(max_abs > 0.0f ? (max_abs / 7.0f) : 0.0f);
  const float m_rep = __half2float(m_h);
  const float inv_m = m_rep > 0.0f ? (1.0f / m_rep) : 0.0f;

  // Quantize pairs (2*b, 2*b+1) into packed INT4 offset-binary codes and overwrite sMuHat with stored mu_hat.
  uint8_t* u_dst = blk_side + kDsaCptcBlockSize * 2;
  for (int b = tid; b < kHeadDim / 2; b += 128) {
    const float mu0 = sMuHat[2 * b];
    const float mu1 = sMuHat[2 * b + 1];
    const int u0 = inv_m > 0.0f ? max(0, min(15, __float2int_rn(mu0 * inv_m) + 8)) : 8;
    const int u1 = inv_m > 0.0f ? max(0, min(15, __float2int_rn(mu1 * inv_m) + 8)) : 8;
    u_dst[b] = static_cast<uint8_t>((u0 & 0xFu) | ((u1 & 0xFu) << 4));
    sMuHat[2 * b] = m_rep * static_cast<float>(u0 - 8);
    sMuHat[2 * b + 1] = m_rep * static_cast<float>(u1 - 8);
  }
  if (tid == 0) {
    *reinterpret_cast<__half*>(u_dst + kHeadDim / 2) = m_h;
    *reinterpret_cast<uint16_t*>(u_dst + kHeadDim / 2 + 2) = 1u;
  }
  __syncthreads();

  // Step 3: Load this lane's 32 L=10 CPTC codebook entries into 16 half2 registers (zero SMEM loads during Viterbi).
  __half2 cb_h2[16];
#pragma unroll
  for (int p = 0; p < 16; ++p) {
    const float v0 = KvSealKvCptcL10Value(static_cast<uint32_t>((lane << 4) | p));
    const float v1 = KvSealKvCptcL10Value(static_cast<uint32_t>(((lane + 32) << 4) | p));
    cb_h2[p] = __floats2half2_rn(v0, v1);
  }

  __half* w_cost = sCost + warp * 64;
  __half* w_norm = sNorm + warp * kHeadDim;
  uint8_t* w_warm_bp = sWarmBp + warp * kCptcWarmBridge * 32;
  uint8_t* w_bp = sBp + warp * kHeadDim * 32;
  uint8_t* w_pack = sPack + warp * (kHeadDim / 2);
  uint8_t* kv_dst_base = (is_val ? present_value : present_key) + kv_head_slots * (kHeadDim / 2);
  __half* a_dst = reinterpret_cast<__half*>(blk_side);

  const int quad_base = (lane & 3) * 16;
  constexpr int R = kHeadDim / 32;
  const __half h_zero = __ushort_as_half(0u);
  const __half h_inf = __ushort_as_half(0x7C00u);

  // FP16 SIMD __half2 Viterbi forward step (2 states/instruction + branchless IMNMX.U32 argmin).
  auto viterbi_step = [&](__half x_h, uint8_t* bp_row) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(w_cost + quad_base);
    const uint4 v1 = *reinterpret_cast<const uint4*>(w_cost + quad_base + 8);
    const uint32_t A[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const __half2 x_h2 = __half2half2(x_h);
    uint32_t best0 = 0xFFFFFFFFu;
    uint32_t best1 = 0xFFFFFFFFu;
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      const __half2 a_pair = *reinterpret_cast<const __half2*>(&A[p >> 1]);
      const __half2 prev_h2 = (p & 1) ? __high2half2(a_pair) : __low2half2(a_pair);
      const __half2 d = __hsub2(x_h2, cb_h2[p]);
      const __half2 tot = __hfma2(d, d, prev_h2);
      const uint32_t bits = *reinterpret_cast<const uint32_t*>(&tot);
      // Cumulative squared errors are non-negative IEEE FP16, so unsigned integer order == FP16 order.
      best0 = min(best0, ((bits & 0xFFFFu) << 4) | static_cast<uint32_t>(p));
      best1 = min(best1, ((bits >> 16) << 4) | static_cast<uint32_t>(p));
    }
    if (bp_row != nullptr) {
      bp_row[lane] = static_cast<uint8_t>(((best1 & 0xFu) << 4) | (best0 & 0xFu));
    }
    __syncwarp();
    w_cost[lane] = __ushort_as_half(static_cast<uint16_t>(best0 >> 4));
    w_cost[lane + 32] = __ushort_as_half(static_cast<uint16_t>(best1 >> 4));
    __syncwarp();
  };

  // Each of the 4 warps encodes 4 of the 16 rows in the block.
  for (int t = warp; t < kDsaCptcBlockSize; t += 4) {
    const __nv_bfloat16* row_bf = sBlock + t * kHeadDim;
    float e[R];
    float sum_e = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int d = lane + 32 * r;
      e[r] = __bfloat162float(row_bf[d]) - sMuHat[d];
      sum_e += e[r];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
    const float mean_e = sum_e * (1.0f / static_cast<float>(kHeadDim));

    float var_e = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float diff = e[r] - mean_e;
      var_e = fmaf(diff, diff, var_e);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) var_e += __shfl_xor_sync(0xffffffffu, var_e, off);
    const float rho = fmaxf(sqrtf(var_e * (1.0f / static_cast<float>(kHeadDim))), 1e-12f);
    const __half a_h = __float2half_rn(rho * 0.5f);
    const float a_rep = __half2float(a_h);
    const float inv_a = a_rep > 0.0f ? (1.0f / a_rep) : 0.0f;
    if (lane == 0) {
      a_dst[t] = a_h;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
      w_norm[lane + 32 * r] = __float2half_rn(inv_a > 0.0f ? (e[r] * inv_a) : 0.0f);
    }
    __syncwarp();

    // Centered-boundary tail-biting Viterbi:
    // 1) Bridge warm-up across d = [kHeadDim - 8 .. kHeadDim - 1] then [0 .. 7] to find optimal s_0 = s_T.
    w_cost[lane] = h_zero;
    w_cost[lane + 32] = h_zero;
    __syncwarp();
    for (int d = kHeadDim - kCptcWarmBridge; d < kHeadDim; ++d) {
      viterbi_step(w_norm[d], nullptr);
    }
    for (int d = 0; d < kCptcWarmBridge; ++d) {
      viterbi_step(w_norm[d], w_warm_bp + d * 32);
    }

    // Warp-parallel argmin over all 64 states.
    const uint32_t k0 = (static_cast<uint32_t>(__half_as_ushort(w_cost[lane])) << 6) | static_cast<uint32_t>(lane);
    const uint32_t k1 =
        (static_cast<uint32_t>(__half_as_ushort(w_cost[lane + 32])) << 6) | static_cast<uint32_t>(lane + 32);
    const int best_s = static_cast<int>(WarpReduceMinU32(min(k0, k1)) & 63u);

    int s_star = 0;
    if (lane == 0) {
      int s = best_s;
      for (int d = kCptcWarmBridge - 1; d >= 0; --d) {
        const uint8_t packed_bp = w_warm_bp[d * 32 + (s & 31)];
        const int p = (s >= 32) ? (packed_bp >> 4) : (packed_bp & 0xF);
        s = ((s & 3) << 4) | p;
      }
      s_star = s;
    }
    s_star = __shfl_sync(0xffffffffu, s_star, 0);

    // 2) Main pass with exact tail-biting constraint s_0 = s_T = s_star.
    w_cost[lane] = (lane == s_star) ? h_zero : h_inf;
    w_cost[lane + 32] = ((lane + 32) == s_star) ? h_zero : h_inf;
    __syncwarp();
    for (int d = 0; d < kHeadDim; ++d) {
      viterbi_step(w_norm[d], w_bp + d * 32);
    }

    // 3) Traceback from s_T = s_star and pack nibbles (even in low nibble, odd in high nibble).
    if (lane == 0) {
      int s = s_star;
      for (int b = (kHeadDim / 2) - 1; b >= 0; --b) {
        const int d1 = 2 * b + 1;
        const uint8_t pb1 = w_bp[d1 * 32 + (s & 31)];
        const int p1 = (s >= 32) ? (pb1 >> 4) : (pb1 & 0xF);
        s = ((s & 3) << 4) | p1;

        const int d0 = 2 * b;
        const uint8_t pb0 = w_bp[d0 * 32 + (s & 31)];
        const int p0 = (s >= 32) ? (pb0 >> 4) : (pb0 & 0xF);
        s = ((s & 3) << 4) | p0;

        w_pack[b] = static_cast<uint8_t>((p0 & 0xF) | ((p1 & 0xF) << 4));
      }
    }
    __syncwarp();

    uint8_t* dst_row = kv_dst_base + static_cast<int64_t>(b_start + t) * (kHeadDim / 2);
    for (int b = lane; b < kHeadDim / 2; b += 32) {
      dst_row[b] = w_pack[b];
    }
    __syncwarp();
  }
}

// ---- Fused SealKV 2-Bit V Block Sealer: BMS INT4 Mean + Residual Std + L=10 b=2 Tail-Biting Viterbi ----
// One CTA (32 * kWarps threads; kWarps=4 on SM80+ opt-in SMEM, kWarps=2 fallback on SM75 64 KiB SMEM)
// seals one 16-token V block for one (batch, kv_head).
// 256 trellis states x 4 predecessors = 1024 transitions/dim (same work as 4-bit, 8 states/lane in 4 half2 pairs).
// Dynamic shared memory layout: 79,104 B for kWarps=4 (44,160 B for kWarps=2) at head_dim=256 (sWarmBp aliases sBp).

template <int kHeadDim, int kWarps = 4>
constexpr size_t SealBlocks2BitSharedBytes() {
  static_assert(kWarps == 2 || kWarps == 4, "kWarps must be 2 or 4");
  return static_cast<size_t>(kDsaCptcBlockSize) * kHeadDim * sizeof(__nv_bfloat16) +  // sBlock (8192 B)
         static_cast<size_t>(kHeadDim) * sizeof(float) +                              // sMuHat (1024 B)
         static_cast<size_t>(kWarps) * kHeadDim * sizeof(__half) +                    // sNorm
         static_cast<size_t>(kWarps) * 256 * sizeof(__half) +                         // sCost
         static_cast<size_t>(kWarps) * kHeadDim * 64 * sizeof(uint8_t) +              // sBp / sWarmBp alias
         static_cast<size_t>(kWarps) * (kHeadDim / 4) * sizeof(uint8_t);              // sPack
}

template <int kHeadDim, bool kFromPrefill, int kWarps = 4, bool kDualRole = false>
__global__ void __launch_bounds__(32 * kWarps, 1) DsaCptcSealBlocks2BitKernel(
    const __nv_bfloat16* __restrict__ chunk_rot_k,
    const __nv_bfloat16* __restrict__ chunk_rot_v,
    DsaCptcDenseCache dense,
    uint8_t* __restrict__ present_key,
    uint8_t* __restrict__ present_value,
    uint8_t* __restrict__ key_side,
    uint8_t* __restrict__ value_side,
    const int32_t* __restrict__ seqlens_k,
    int sequence_length,
    int kv_num_heads,
    int capacity) {
  static_assert(kWarps == 2 || kWarps == 4, "kWarps must be 2 or 4");
  constexpr int kThreads = 32 * kWarps;
  const int batch = static_cast<int>(blockIdx.z);
  const int kv_head = kDualRole ? (static_cast<int>(blockIdx.y) >> 1) : static_cast<int>(blockIdx.y);
  const int is_val = kDualRole ? (static_cast<int>(blockIdx.y) & 1) : 1;

  const int total_length = seqlens_k[batch] + 1;
  if (total_length < sequence_length || total_length > capacity) return;
  const int chunk_start = total_length - sequence_length;
  if constexpr (!kFromPrefill) {
    if (chunk_start <= 0) return;
  }

  const int seal_target = SealKvSealTarget(total_length);
  const int cur_sealed = (kFromPrefill && chunk_start == 0)
                             ? kDsaCptcSinkTokens
                             : max(kDsaCptcSinkTokens, dense.sealed_end[batch]);
  const int b_start = cur_sealed + static_cast<int>(blockIdx.x) * kDsaCptcBlockSize;
  if (b_start + kDsaCptcBlockSize > seal_target || b_start + kDsaCptcBlockSize > capacity) return;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* sBlock = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  float* sMuHat = reinterpret_cast<float*>(sBlock + kDsaCptcBlockSize * kHeadDim);
  __half* sNorm = reinterpret_cast<__half*>(sMuHat + kHeadDim);
  __half* sCost = reinterpret_cast<__half*>(sNorm + kWarps * kHeadDim);
  uint8_t* sBp = reinterpret_cast<uint8_t*>(sCost + kWarps * 256);
  uint8_t* sPack = sBp + kWarps * kHeadDim * 64;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t bh = static_cast<int64_t>(batch) * kv_num_heads + kv_head;
  const __nv_bfloat16* ring_base =
      reinterpret_cast<const __nv_bfloat16*>(is_val ? dense.ring_value : dense.ring_key) +
      bh * kDsaCptcRingTokens * kHeadDim;
  const __nv_bfloat16* chunk_base =
      kFromPrefill ? ((is_val ? chunk_rot_v : chunk_rot_k) + bh * sequence_length * kHeadDim) : nullptr;

  // Step 1: Gather 16 rotated BF16 rows into sBlock.
  for (int i = tid; i < kDsaCptcBlockSize * kHeadDim; i += kThreads) {
    const int t = i / kHeadDim;
    const int d = i - t * kHeadDim;
    const int pos = b_start + t;
    if constexpr (kFromPrefill) {
      if (pos >= chunk_start) {
        sBlock[i] = chunk_base[static_cast<int64_t>(pos - chunk_start) * kHeadDim + d];
      } else {
        sBlock[i] = ring_base[static_cast<int64_t>(pos & (kDsaCptcRingTokens - 1)) * kHeadDim + d];
      }
    } else {
      sBlock[i] = ring_base[static_cast<int64_t>(pos & (kDsaCptcRingTokens - 1)) * kHeadDim + d];
    }
  }
  __syncthreads();

  // Step 2: Identical BMS INT4 per-channel block mean record (192 B per 16-token block at D=256).
  constexpr int kSideExt = SealKvSideExtent(kHeadDim);
  constexpr int kBlockSideBytes = SealKvBlockSideBytes(kHeadDim);
  const int64_t kv_head_slots = bh * capacity;
  const int blk_idx = b_start >> 4;
  uint8_t* blk_side =
      (is_val ? value_side : key_side) + kv_head_slots * kSideExt + static_cast<int64_t>(blk_idx) * kBlockSideBytes;

  float local_max = 0.0f;
  for (int d = tid; d < kHeadDim; d += kThreads) {
    float s0 = __bfloat162float(sBlock[0 * kHeadDim + d]) + __bfloat162float(sBlock[1 * kHeadDim + d]);
    float s1 = __bfloat162float(sBlock[2 * kHeadDim + d]) + __bfloat162float(sBlock[3 * kHeadDim + d]);
    float s2 = __bfloat162float(sBlock[4 * kHeadDim + d]) + __bfloat162float(sBlock[5 * kHeadDim + d]);
    float s3 = __bfloat162float(sBlock[6 * kHeadDim + d]) + __bfloat162float(sBlock[7 * kHeadDim + d]);
    float s4 = __bfloat162float(sBlock[8 * kHeadDim + d]) + __bfloat162float(sBlock[9 * kHeadDim + d]);
    float s5 = __bfloat162float(sBlock[10 * kHeadDim + d]) + __bfloat162float(sBlock[11 * kHeadDim + d]);
    float s6 = __bfloat162float(sBlock[12 * kHeadDim + d]) + __bfloat162float(sBlock[13 * kHeadDim + d]);
    float s7 = __bfloat162float(sBlock[14 * kHeadDim + d]) + __bfloat162float(sBlock[15 * kHeadDim + d]);
    const float mu = (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) * (1.0f / 16.0f);
    sMuHat[d] = mu;
    local_max = fmaxf(local_max, fabsf(mu));
  }
  local_max = KvWarpMax(local_max);
  __shared__ float sWarpMax[kWarps];
  if (lane == 0) sWarpMax[warp] = local_max;
  __syncthreads();
  float max_abs = fmaxf(sWarpMax[0], sWarpMax[1]);
  if constexpr (kWarps == 4) {
    max_abs = fmaxf(max_abs, fmaxf(sWarpMax[2], sWarpMax[3]));
  }
  const __half m_h = __float2half_rn(max_abs > 0.0f ? (max_abs / 7.0f) : 0.0f);
  const float m_rep = __half2float(m_h);
  const float inv_m = m_rep > 0.0f ? (1.0f / m_rep) : 0.0f;

  uint8_t* u_dst = blk_side + kDsaCptcBlockSize * 2;
  for (int b = tid; b < kHeadDim / 2; b += kThreads) {
    const float mu0 = sMuHat[2 * b];
    const float mu1 = sMuHat[2 * b + 1];
    const int u0 = inv_m > 0.0f ? max(0, min(15, __float2int_rn(mu0 * inv_m) + 8)) : 8;
    const int u1 = inv_m > 0.0f ? max(0, min(15, __float2int_rn(mu1 * inv_m) + 8)) : 8;
    u_dst[b] = static_cast<uint8_t>((u0 & 0xFu) | ((u1 & 0xFu) << 4));
    sMuHat[2 * b] = m_rep * static_cast<float>(u0 - 8);
    sMuHat[2 * b + 1] = m_rep * static_cast<float>(u1 - 8);
  }
  if (tid == 0) {
    *reinterpret_cast<__half*>(u_dst + kHeadDim / 2) = m_h;
    *reinterpret_cast<uint16_t*>(u_dst + kHeadDim / 2 + 2) = 1u;
  }
  __syncthreads();

  // Step 3: Preload this lane's 32 L=10 CPTC codebook entries into 16 half2 registers.
  // Lane owns k0 = 2*lane and k1 = 2*lane + 1 (s & 63), updating 8 states {k, k+64, k+128, k+192}.
  const int k0 = 2 * lane;
  const int k1 = k0 + 1;
  __half2 cb_lo[2][4];
  __half2 cb_hi[2][4];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int k = k0 + m;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      cb_lo[m][p] = __floats2half2_rn(
          KvSealKvCptcL10Value(static_cast<uint32_t>((k << 2) | p)),
          KvSealKvCptcL10Value(static_cast<uint32_t>(((k + 64) << 2) | p)));
      cb_hi[m][p] = __floats2half2_rn(
          KvSealKvCptcL10Value(static_cast<uint32_t>(((k + 128) << 2) | p)),
          KvSealKvCptcL10Value(static_cast<uint32_t>(((k + 192) << 2) | p)));
    }
  }

  __half* w_cost = sCost + warp * 256;
  __half* w_norm = sNorm + warp * kHeadDim;
  uint8_t* w_bp = sBp + warp * kHeadDim * 64;
  uint8_t* w_pack = sPack + warp * (kHeadDim / 4);
  uint8_t* v_dst_base = (is_val ? present_value : present_key) + kv_head_slots * (kHeadDim / 4);
  __half* a_dst = reinterpret_cast<__half*>(blk_side);

  constexpr int R = kHeadDim / 32;
  constexpr int kWarm2 = 16;
  const __half h_zero = __ushort_as_half(0u);
  const __half h_inf = __ushort_as_half(0x7C00u);

  auto viterbi_step2 = [&](__half x_h, uint8_t* bp_row) {
    const uint4 av4 = *reinterpret_cast<const uint4*>(w_cost + 4 * k0);
    const uint2 av[2] = {make_uint2(av4.x, av4.y), make_uint2(av4.z, av4.w)};
    const __half2 x_h2 = __half2half2(x_h);
    uint32_t out_a[2], out_b[2], out_c[2], out_d[2];
    uint8_t bp_pair[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      uint32_t ba = 0xFFFFFFFFu;
      uint32_t bb = 0xFFFFFFFFu;
      uint32_t bc = 0xFFFFFFFFu;
      uint32_t bd = 0xFFFFFFFFu;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t pair_u = (p < 2) ? av[m].x : av[m].y;
        const __half2 pair_h2 = *reinterpret_cast<const __half2*>(&pair_u);
        const __half2 prev_h2 = (p & 1) ? __high2half2(pair_h2) : __low2half2(pair_h2);
        const __half2 d0 = __hsub2(x_h2, cb_lo[m][p]);
        const __half2 t0 = __hfma2(d0, d0, prev_h2);
        const __half2 d1 = __hsub2(x_h2, cb_hi[m][p]);
        const __half2 t1 = __hfma2(d1, d1, prev_h2);
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&t0);
        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&t1);
        ba = min(ba, ((u0 & 0xFFFFu) << 2) | static_cast<uint32_t>(p));
        bb = min(bb, ((u0 >> 16) << 2) | static_cast<uint32_t>(p));
        bc = min(bc, ((u1 & 0xFFFFu) << 2) | static_cast<uint32_t>(p));
        bd = min(bd, ((u1 >> 16) << 2) | static_cast<uint32_t>(p));
      }
      out_a[m] = ba >> 2;
      out_b[m] = bb >> 2;
      out_c[m] = bc >> 2;
      out_d[m] = bd >> 2;
      bp_pair[m] = static_cast<uint8_t>((ba & 3u) | ((bb & 3u) << 2) | ((bc & 3u) << 4) | ((bd & 3u) << 6));
    }
    if (bp_row != nullptr) {
      *reinterpret_cast<uint16_t*>(bp_row + k0) =
          static_cast<uint16_t>(static_cast<uint32_t>(bp_pair[0]) | (static_cast<uint32_t>(bp_pair[1]) << 8));
    }
    __syncwarp();
    // Pack adjacent (k0, k1) half costs into 4 bank-conflict-free 32-bit STS.32 stores.
    *reinterpret_cast<uint32_t*>(w_cost + k0) = out_a[0] | (out_a[1] << 16);
    *reinterpret_cast<uint32_t*>(w_cost + k0 + 64) = out_b[0] | (out_b[1] << 16);
    *reinterpret_cast<uint32_t*>(w_cost + k0 + 128) = out_c[0] | (out_c[1] << 16);
    *reinterpret_cast<uint32_t*>(w_cost + k0 + 192) = out_d[0] | (out_d[1] << 16);
    __syncwarp();
  };

  for (int t = warp; t < kDsaCptcBlockSize; t += kWarps) {
    const __nv_bfloat16* row_bf = sBlock + t * kHeadDim;
    float e[R];
    float sum_e = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int d = lane + 32 * r;
      e[r] = __bfloat162float(row_bf[d]) - sMuHat[d];
      sum_e += e[r];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
    const float mean_e = sum_e * (1.0f / static_cast<float>(kHeadDim));

    float var_e = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float diff = e[r] - mean_e;
      var_e = fmaf(diff, diff, var_e);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) var_e += __shfl_xor_sync(0xffffffffu, var_e, off);
    const float rho = fmaxf(sqrtf(var_e * (1.0f / static_cast<float>(kHeadDim))), 1e-12f);
    const __half a_h = __float2half_rn(rho * 0.5f);
    const float a_rep = __half2float(a_h);
    const float inv_a = a_rep > 0.0f ? (1.0f / a_rep) : 0.0f;
    if (lane == 0) {
      a_dst[t] = a_h;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
      w_norm[lane + 32 * r] = __float2half_rn(inv_a > 0.0f ? (e[r] * inv_a) : 0.0f);
    }
    __syncwarp();

    // 1) Centered-boundary bridge warm-up (kWarm2 + kWarm2, reusing w_bp for warm backpointers).
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      w_cost[k0 + 64 * q] = h_zero;
      w_cost[k1 + 64 * q] = h_zero;
    }
    __syncwarp();
    for (int d = kHeadDim - kWarm2; d < kHeadDim; ++d) {
      viterbi_step2(w_norm[d], nullptr);
    }
    for (int d = 0; d < kWarm2; ++d) {
      viterbi_step2(w_norm[d], w_bp + d * 64);
    }

    uint32_t local_best = 0xFFFFFFFFu;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int sa = k0 + 64 * q;
      const int sb = k1 + 64 * q;
      local_best = min(local_best, (static_cast<uint32_t>(__half_as_ushort(w_cost[sa])) << 8) | static_cast<uint32_t>(sa));
      local_best = min(local_best, (static_cast<uint32_t>(__half_as_ushort(w_cost[sb])) << 8) | static_cast<uint32_t>(sb));
    }
    const int best_s = static_cast<int>(WarpReduceMinU32(local_best) & 255u);

    int s_star = 0;
    if (lane == 0) {
      int s = best_s;
      for (int d = kWarm2 - 1; d >= 0; --d) {
        const int p = (w_bp[d * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p;
      }
      s_star = s;
    }
    s_star = __shfl_sync(0xffffffffu, s_star, 0);

    // 2) Main constrained pass s_0 = s_T = s_star.
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int sa = k0 + 64 * q;
      const int sb = k1 + 64 * q;
      w_cost[sa] = (sa == s_star) ? h_zero : h_inf;
      w_cost[sb] = (sb == s_star) ? h_zero : h_inf;
    }
    __syncwarp();
    for (int d = 0; d < kHeadDim; ++d) {
      viterbi_step2(w_norm[d], w_bp + d * 64);
    }

    // 3) Traceback from s_T = s_star and pack 4 x 2-bit symbols per byte in natural dim order.
    if (lane == 0) {
      int s = s_star;
      for (int b = (kHeadDim / 4) - 1; b >= 0; --b) {
        const int p3 = (w_bp[(4 * b + 3) * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p3;
        const int p2 = (w_bp[(4 * b + 2) * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p2;
        const int p1 = (w_bp[(4 * b + 1) * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p1;
        const int p0 = (w_bp[(4 * b + 0) * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p0;
        w_pack[b] = static_cast<uint8_t>(p0 | (p1 << 2) | (p2 << 4) | (p3 << 6));
      }
    }
    __syncwarp();

    uint8_t* dst_row = v_dst_base + static_cast<int64_t>(b_start + t) * (kHeadDim / 4);
    for (int b = lane; b < kHeadDim / 4; b += 32) {
      dst_row[b] = w_pack[b];
    }
    __syncwarp();
  }
}

// ---- Prefill Step 3: Copy last min(S, W) rotated chunk rows into BF16 ring and advance sealed_end ----
// Grid: (min(sequence_length, kDsaCptcRingTokens) * batch_size, kv_num_heads), Block: 64.

template <int kHeadDim>
__global__ void DsaCptcUpdateRingKernel(
    const __nv_bfloat16* __restrict__ chunk_rot_k,
    const __nv_bfloat16* __restrict__ chunk_rot_v,
    DsaCptcDenseCache dense,
    const int32_t* __restrict__ seqlens_k,
    int sequence_length,
    int copy_count,
    int kv_num_heads,
    int capacity) {
  const int idx = static_cast<int>(blockIdx.x);
  const int batch = idx / copy_count;
  const int local = idx - batch * copy_count;
  const int kv_head = static_cast<int>(blockIdx.y);
  const int total_length = seqlens_k[batch] + 1;
  if (total_length < sequence_length || total_length > capacity) return;

  if (local == 0 && kv_head == 0 && threadIdx.x == 0) {
    const int seal_target = SealKvSealTarget(total_length);
    const int chunk_start = total_length - sequence_length;
    dense.sealed_end[batch] = (chunk_start == 0) ? seal_target : max(dense.sealed_end[batch], seal_target);
  }

  const int s = sequence_length - copy_count + local;
  const int write_pos = total_length - sequence_length + s;
  if (write_pos < 0 || write_pos >= capacity) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t bh = static_cast<int64_t>(batch) * kv_num_heads + kv_head;
  const __nv_bfloat16* src =
      (warp == 0 ? chunk_rot_k : chunk_rot_v) + (bh * sequence_length + s) * kHeadDim;
  __nv_bfloat16* dst =
      reinterpret_cast<__nv_bfloat16*>(warp == 0 ? dense.ring_key : dense.ring_value) +
      (bh * kDsaCptcRingTokens + (write_pos & (kDsaCptcRingTokens - 1))) * kHeadDim;

  constexpr int R = kHeadDim / 32;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int d = lane + 32 * r;
    dst[d] = src[d];
  }
}

// ---- Decode Step 2 (CUDA-Graph safe): Rotate incoming S <= 8 rows -> BF16 Ring + Sink, advance sealed_end ----
// Grid: (batch_size * sequence_length, kv_num_heads), Block: 64.

template <typename T, int kHeadDim>
__global__ void DsaCptcAppendRingSinkKernel(
    const T* __restrict__ query,
    const T* __restrict__ key,
    const T* __restrict__ value,
    DsaCptcDenseCache dense,
    const int32_t* __restrict__ seqlens_k,
    const int64_t* __restrict__ position_ids,
    const T* __restrict__ cos_cache,
    const T* __restrict__ sin_cache,
    const T* __restrict__ k_norm_weight,
    int total_rows,
    int sequence_length,
    int kv_num_heads,
    int query_hidden_size,
    int kv_hidden_size,
    int packed_stride,
    int capacity,
    int rotary_dim,
    int rotary_max_position,
    int rotary_offset,
    bool rotary_interleaved,
    bool is_packed_qkv,
    float qk_norm_epsilon,
    bool query_fp16,
    bool key_fp16,
    bool value_fp16,
    bool rotary_fp32,
    bool norm_fp32,
    const int64_t* __restrict__ active_rows) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= dsa_prefill::ActiveRows(active_rows, total_rows)) return;
  const int kv_head = static_cast<int>(blockIdx.y);
  const int batch = row / sequence_length;
  const int s = row - batch * sequence_length;
  const int total_length = seqlens_k[batch] + 1;
  if (total_length < sequence_length || total_length > capacity) return;
  const int write_pos = total_length - sequence_length + s;
  if (write_pos < 0 || write_pos >= capacity) return;

  if (s == 0 && kv_head == 0 && threadIdx.x == 0) {
    const int seal_target = SealKvSealTarget(total_length);
    dense.sealed_end[batch] = (write_pos == 0) ? kDsaCptcSinkTokens : max(dense.sealed_end[batch], seal_target);
  }

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int R = kHeadDim / 32;
  __shared__ float smem_rows[2][kHeadDim];
  float vals[R];
  LoadAndRhtRotateRowWarp<T, kHeadDim>(
      query, key, value, position_ids, cos_cache, sin_cache, k_norm_weight, smem_rows[warp],
      row, kv_head, write_pos, query_hidden_size, kv_hidden_size, packed_stride,
      rotary_dim, rotary_max_position, rotary_offset, rotary_interleaved, is_packed_qkv,
      qk_norm_epsilon, query_fp16, key_fp16, value_fp16, rotary_fp32, norm_fp32, warp, lane, vals);

  const int64_t bh = static_cast<int64_t>(batch) * kv_num_heads + kv_head;
  __nv_bfloat16* ring_dst =
      reinterpret_cast<__nv_bfloat16*>(warp == 0 ? dense.ring_key : dense.ring_value) +
      (bh * kDsaCptcRingTokens + (write_pos & (kDsaCptcRingTokens - 1))) * kHeadDim;
  __nv_bfloat16* sink_dst =
      write_pos < kDsaCptcSinkTokens
          ? (reinterpret_cast<__nv_bfloat16*>(warp == 0 ? dense.sink_key : dense.sink_value) +
             (bh * kDsaCptcSinkTokens + write_pos) * kHeadDim)
          : nullptr;

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const __nv_bfloat16 bf = __float2bfloat16(vals[r]);
    const int d = lane + 32 * r;
    ring_dst[d] = bf;
    if (sink_dst != nullptr) {
      sink_dst[d] = bf;
    }
  }
}

// ---- Tensor-Core (BF16 m16n8k16) SealKV k4v4/k4v2/k2v2_cptc Prefill & Split-K Decode Kernel (head_dim == 256) ----
// Factored BMS means (run-length deduped per tile, zero sKMean/sVMean SMEM staging), fused K/V residual scales,
// 4x bank-replicated 32-bit LUT + IMAD BF16 packing, single-pass BF16 P*V MMA, and carried w_lo in K & V
// (inspired by Dao-AILab sealkv/csrc/{k4v4,k4v2,k2v2}_decode.cu).

template <bool kSplitK, int kKBits = 4, int kVBits = 4, int kCandTile = kSplitK ? kCptcDecodeCandTile : kCptcPrefillCandTile>
constexpr size_t CptcTcSharedBytes() {
  static_assert(kKBits == 4 || kKBits == 2, "kKBits must be 4 or 2");
  static_assert(kVBits == 4 || kVBits == 2, "kVBits must be 4 or 2");
  constexpr int kPStride = kCandTile + 8;
  constexpr int kKCodeStride = kKBits == 4 ? kCptcCodeStride : 80;
  constexpr int kVCodeStride = kVBits == 4 ? kCptcCodeStride : 80;
  constexpr size_t kKCodeBytes = static_cast<size_t>(kCandTile) * kKCodeStride;
  constexpr size_t kVCodeBytes = static_cast<size_t>(kCandTile) * kVCodeStride;
  constexpr size_t kScaleBytes = 2 * static_cast<size_t>(kCandTile) * sizeof(float);  // sKA, sVA
  constexpr size_t kIdxBytes = 3 * static_cast<size_t>(kCandTile) * sizeof(int32_t);  // sIdx
  constexpr size_t kRunMetaBytes = static_cast<size_t>(kCandTile) * (2 * sizeof(int32_t) + 2 * sizeof(float) + 2);
  constexpr size_t kRunMetaAligned = (kRunMetaBytes + 15u) & ~size_t{15u};
  constexpr size_t kDotAliasBytes = static_cast<size_t>(kCptcMaxGroup) * kCandTile * sizeof(float);  // sKMeanDot/sPRaw
  constexpr size_t kMBytes = kCptcMaxGroup * 4 * sizeof(float);
  constexpr size_t kPBytes = kCptcMaxGroup * kPStride * sizeof(__nv_bfloat16);
  constexpr size_t kMainBytes =
      kKCodeBytes + kVCodeBytes + kScaleBytes + kIdxBytes + kRunMetaAligned + kDotAliasBytes + kMBytes + 2 * kPBytes;
  constexpr size_t kQAliasBytes = kCptcMaxGroup * kCptcQStride * sizeof(__nv_bfloat16);
  constexpr size_t kOAliasBytes = kSplitK ? 0 : (kCptcMaxGroup * kCptcHeadDim * sizeof(float));
  const size_t q_or_o = kQAliasBytes >= kOAliasBytes ? kQAliasBytes : kOAliasBytes;
  return kMainBytes >= q_or_o ? kMainBytes : q_or_o;
}

template <bool kSplitK, int kKBits = 4, int kVBits = 4, int kCandTile = kSplitK ? kCptcDecodeCandTile : kCptcPrefillCandTile>
__global__ void __launch_bounds__(kCptcThreads, 2) DynamicSparseAttentionCptcTcKernel(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key,
    const uint8_t* __restrict__ value,
    const uint8_t* __restrict__ key_side,
    const uint8_t* __restrict__ value_side,
    DsaCptcDenseCache dense,
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ seqlens_k,
    __nv_bfloat16* __restrict__ output,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_output,
    int split_count,
    int sequence_length,
    int num_heads,
    int kv_num_heads,
    int capacity,
    int max_selected,
    float scale,
    bool query_fp16,
    const int64_t* __restrict__ active_rows = nullptr,
    dsa_prefill::DecodeSplitPlan plan = {},
    const __nv_bfloat16* __restrict__ output_gate = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(kCandTile == 32 || kCandTile == 64, "kCandTile must be 32 or 64");
  static_assert(kKBits == 4 || kKBits == 2, "kKBits must be 4 or 2");
  static_assert(kVBits == 4 || kVBits == 2, "kVBits must be 4 or 2");
  constexpr int kPStride = kCandTile + 8;
  constexpr int kKCodeBytesRow = (kCptcHeadDim * kKBits) / 8;       // 128 (4-bit) or 64 (2-bit)
  constexpr int kKCodeStride = kKBits == 4 ? kCptcCodeStride : 80;  // 16-byte aligned + 4 wrap bytes
  constexpr int kVCodeBytesRow = (kCptcHeadDim * kVBits) / 8;       // 128 (4-bit) or 64 (2-bit)
  constexpr int kVCodeStride = kVBits == 4 ? kCptcCodeStride : 80;  // 16-byte aligned + 4 wrap bytes
  constexpr size_t kKCodeBytes = static_cast<size_t>(kCandTile) * kKCodeStride;
  constexpr size_t kVCodeBytes = static_cast<size_t>(kCandTile) * kVCodeStride;
  constexpr int kSideExt = SealKvSideExtent(kCptcHeadDim);             // 12
  constexpr int kBlockSideBytes = SealKvBlockSideBytes(kCptcHeadDim);  // 192
  constexpr int kLutRep = 4;

  // 4x bank-replicated zero-extended 32-bit BF16 codebook (16 KiB) for low-conflict lookups and IMAD pack16.
  __shared__ uint32_t sLut[1024][kLutRep];
  for (int w = static_cast<int>(threadIdx.x); w < 1024; w += kCptcThreads) {
    const __nv_bfloat16 bf = __float2bfloat16_rn(KvSealKvCptcL10Value(static_cast<uint32_t>(w)));
    const uint32_t bits = static_cast<uint32_t>(__bfloat16_as_ushort(bf));
    *reinterpret_cast<uint4*>(sLut[w]) = make_uint4(bits, bits, bits, bits);
  }

  extern __shared__ __align__(16) unsigned char smem_raw[];
  constexpr size_t kRunMetaBytes = static_cast<size_t>(kCandTile) * (2 * sizeof(int32_t) + 2 * sizeof(float) + 2);
  constexpr size_t kRunMetaAligned = (kRunMetaBytes + 15u) & ~size_t{15u};
  uint8_t* sKCode = smem_raw;
  uint8_t* sVCode = sKCode + kKCodeBytes;
  float* sKA = reinterpret_cast<float*>(sVCode + kVCodeBytes);
  float* sVA = sKA + kCandTile;
  int32_t* sIdx = reinterpret_cast<int32_t*>(sVA + kCandTile);
  uint8_t* sRunMeta = reinterpret_cast<uint8_t*>(sIdx + 3 * kCandTile);
  int32_t* sRunBlk = reinterpret_cast<int32_t*>(sRunMeta);
  int32_t* sCandRun = sRunBlk + kCandTile;
  float* sRunKM = reinterpret_cast<float*>(sCandRun + kCandTile);
  float* sRunVM = sRunKM + kCandTile;
  uint8_t* sRunStart = reinterpret_cast<uint8_t*>(sRunVM + kCandTile);
  uint8_t* sRunEnd = sRunStart + kCandTile;
  float* sKMeanDot = reinterpret_cast<float*>(sRunMeta + kRunMetaAligned);
  float* sPRaw = sKMeanDot;  // aliases sKMeanDot after softmax s0/s1 consumption
  float* sM = sKMeanDot + kCptcMaxGroup * kCandTile;
  __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(sM + kCptcMaxGroup * 4);
  __nv_bfloat16* sRunP = sP + kCptcMaxGroup * kPStride;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int r0 = lane >> 2;
  const int t = lane & 3;
  const int lut_bank = lane & (kLutRep - 1);

  int row = static_cast<int>(blockIdx.x);
  int split = static_cast<int>(blockIdx.z);
  if constexpr (kSplitK) {
    if (plan.enabled) {
      const int active = dsa_prefill::ActiveRows(active_rows, static_cast<int>(gridDim.x));
      split_count = plan.splits[active];
      const int linear = static_cast<int>(blockIdx.x * gridDim.z + blockIdx.z);
      row = linear / split_count;
      split = linear - row * split_count;
      if (row >= active) return;
    }
  }
  const int kv_head = static_cast<int>(blockIdx.y);
  const int batch = row / sequence_length;
  const int s = row - batch * sequence_length;
  const int group = num_heads / kv_num_heads;

  const int64_t total_length = static_cast<int64_t>(seqlens_k[batch]) + 1;
  const bool valid_length = total_length >= sequence_length && total_length <= capacity;
  const int query_position = valid_length ? static_cast<int>(total_length) - sequence_length + s : -1;
  const int total = valid_length ? static_cast<int>(total_length) : 0;
  const int count = valid_length ? max(0, min(selected_counts[row], max_selected)) : 0;
  const int sealed_end = valid_length ? dense.sealed_end[batch] : kDsaCptcSinkTokens;
  const int32_t* row_indices = selected_indices + static_cast<int64_t>(row) * max_selected;

  const int64_t bh = static_cast<int64_t>(batch) * kv_num_heads + kv_head;
  const int64_t kv_head_slots = bh * capacity;
  const uint8_t* key_base = key + kv_head_slots * kKCodeBytesRow;
  const uint8_t* value_base = value + kv_head_slots * kVCodeBytesRow;
  const uint8_t* key_side_base = key_side + kv_head_slots * kSideExt;
  const uint8_t* value_side_base = value_side + kv_head_slots * kSideExt;
  const __nv_bfloat16* sink_k_base =
      reinterpret_cast<const __nv_bfloat16*>(dense.sink_key) + bh * kDsaCptcSinkTokens * kCptcHeadDim;
  const __nv_bfloat16* sink_v_base =
      reinterpret_cast<const __nv_bfloat16*>(dense.sink_value) + bh * kDsaCptcSinkTokens * kCptcHeadDim;
  const __nv_bfloat16* ring_k_base =
      reinterpret_cast<const __nv_bfloat16*>(dense.ring_key) + bh * kDsaCptcRingTokens * kCptcHeadDim;
  const __nv_bfloat16* ring_v_base =
      reinterpret_cast<const __nv_bfloat16*>(dense.ring_value) + bh * kDsaCptcRingTokens * kCptcHeadDim;

  int tile_begin = 0;
  int tiles = (count + kCandTile - 1) / kCandTile;
  if constexpr (kSplitK) {
    const int tiles_per_split = (tiles + split_count - 1) / split_count;
    const int first = min(tiles, split * tiles_per_split);
    tiles = min(tiles, first + tiles_per_split) - first;
    tile_begin = first;
    if (tiles == 0) {
      if (tid < group) {
        const int partial_block = (row * num_heads + kv_head * group + tid) * split_count + split;
        partial_max[partial_block] = -FLT_MAX;
        partial_sum[partial_block] = 0.0f;
      }
      return;
    }
  }

  // Stage Q into sQ (aliased at smem_raw) as BF16 with forward RHT and precompute 136 * sum(q_bf16) per head.
  __shared__ float sQSum136[kCptcMaxGroup];
  __shared__ int sNumRuns;
  __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  const int64_t q_group_base = (static_cast<int64_t>(row) * num_heads + kv_head * group) * kCptcHeadDim;
  for (int h = warp; h < kCptcMaxGroup; h += 4) {
    if (h < group) {
      float qv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        qv[r] = dsa_dynamic_kv::LoadAsFloat(
            query, q_group_base + static_cast<int64_t>(h) * kCptcHeadDim + lane + 32 * r, query_fp16);
      }
      KvRhtForwardWarp<kCptcHeadDim>(qv, lane);
      float qsum = 0.0f;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const __nv_bfloat16 qbf = __float2bfloat16_rn(qv[r]);
        sQ[h * kCptcQStride + lane + 32 * r] = qbf;
        qsum += __bfloat162float(qbf);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
      if (lane == 0) sQSum136[h] = 136.0f * qsum;
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) sQ[h * kCptcQStride + lane + 32 * r] = __float2bfloat16_rn(0.0f);
      if (lane == 0) sQSum136[h] = 0.0f;
    }
  }
  __syncthreads();
  const float q_sum136_0 = sQSum136[r0];
  const float q_sum136_1 = sQSum136[r0 + 8];

  uint32_t qf[16][4];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    dsa_prefill::LdmatrixX4(qf[k], sQ + (lane & 15) * kCptcQStride + k * 16 + (lane >> 4) * 8);
  }
  __syncthreads();

  auto resolve_index = [&](int raw) -> int {
    return (raw >= 0 && raw < total && raw <= query_position && raw < capacity) ? raw : -1;
  };
  auto is_sealed_pos = [&](int phys) -> bool {
    return phys >= kDsaCptcSinkTokens && phys < sealed_end;
  };

  const int first_candidate = tile_begin * kCandTile;
  const int init_tile = tid / kCandTile;
  const int init_col = tid % kCandTile;
  if (init_tile < 2 && init_tile < tiles) {
    const int candidate = first_candidate + init_tile * kCandTile + init_col;
    sIdx[init_tile * kCandTile + init_col] = candidate < count ? resolve_index(row_indices[candidate]) : -1;
  }
  __syncthreads();

  const uint32_t kc_smem_base = dsa_prefill::SmemAddr(sKCode);
  const uint32_t vc_smem_base = dsa_prefill::SmemAddr(sVCode);

  auto issue_k = [&](int idx_buf) {
    constexpr int kKChunks = kKCodeBytesRow / 16;  // 8 (4-bit) or 4 (2-bit)
    constexpr int kKChunkShift = kKBits == 4 ? 3 : 2;
    constexpr int kKChunkMask = kKChunks - 1;
    constexpr int kSteps = (kCandTile * kKChunks) / kCptcThreads;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int i = tid + step * kCptcThreads;
      const int cand = i >> kKChunkShift;
      const int chunk = i & kKChunkMask;
      const int phys = sIdx[idx_buf * kCandTile + cand];
      const bool sealed = is_sealed_pos(phys);
      const int row_idx = sealed ? phys : 0;
      dsa_dynamic_kv::CpAsync16DynZfill(
          kc_smem_base + static_cast<uint32_t>(cand * kKCodeStride + chunk * 16),
          key_base + static_cast<int64_t>(row_idx) * kKCodeBytesRow + chunk * 16, sealed);
    }
    if (tid < kCandTile) {
      const int phys = sIdx[idx_buf * kCandTile + tid];
      if (is_sealed_pos(phys)) {
        const uint8_t* blk = key_side_base + static_cast<int64_t>(phys >> 4) * kBlockSideBytes;
        sKA[tid] = __half2float(reinterpret_cast<const __half*>(blk)[phys & 15]);
      } else {
        sKA[tid] = 1.0f;
      }
    }
  };

  auto issue_v = [&](int idx_buf) {
    constexpr int kVChunks = kVCodeBytesRow / 16;  // 8 (4-bit) or 4 (2-bit)
    constexpr int kVChunkShift = kVBits == 4 ? 3 : 2;
    constexpr int kVChunkMask = kVChunks - 1;
    constexpr int kSteps = (kCandTile * kVChunks) / kCptcThreads;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int i = tid + step * kCptcThreads;
      const int cand = i >> kVChunkShift;
      const int chunk = i & kVChunkMask;
      const int phys = sIdx[idx_buf * kCandTile + cand];
      const bool sealed = is_sealed_pos(phys);
      const int row_idx = sealed ? phys : 0;
      dsa_dynamic_kv::CpAsync16DynZfill(
          vc_smem_base + static_cast<uint32_t>(cand * kVCodeStride + chunk * 16),
          value_base + static_cast<int64_t>(row_idx) * kVCodeBytesRow + chunk * 16, sealed);
    }
    if (tid < kCandTile) {
      const int phys = sIdx[idx_buf * kCandTile + tid];
      if (is_sealed_pos(phys)) {
        const uint8_t* blk = value_side_base + static_cast<int64_t>(phys >> 4) * kBlockSideBytes;
        sVA[tid] = __half2float(reinterpret_cast<const __half*>(blk)[phys & 15]);
      } else {
        sVA[tid] = 1.0f;
      }
    }
  };

  if (tiles > 0) {
    issue_k(0);
  }
  dsa_prefill::CpAsyncCommit();

  float acc_o[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    acc_o[n][0] = acc_o[n][1] = acc_o[n][2] = acc_o[n][3] = 0.0f;
  }
  float run_max0 = -FLT_MAX;
  float run_max1 = -FLT_MAX;
  float run_sum0 = 0.0f;
  float run_sum1 = 0.0f;

  int idx_cur = 0;
  int idx_next = 1;
  int idx_next2 = 2;

  constexpr int kSubTiles = kCandTile / 32;

  for (int tile = 0; tile < tiles; ++tile) {
    dsa_prefill::CpAsyncWait<0>();
    __syncthreads();
    if (tid < kCandTile) {
      uint8_t* kr = sKCode + tid * kKCodeStride;
      *reinterpret_cast<uint32_t*>(kr + kKCodeBytesRow) = *reinterpret_cast<const uint32_t*>(kr);
    }
    if (warp == 0) {
      int total_runs = 0;
      int prev_tail_blk = -1;
#pragma unroll
      for (int st = 0; st < kSubTiles; ++st) {
        const int c = st * 32 + lane;
        const int ph = sIdx[idx_cur * kCandTile + c];
        const int b = is_sealed_pos(ph) ? (ph >> 4) : -1;
        const int shfl_prev_b = __shfl_up_sync(0xffffffffu, b, 1);
        const int prev_b = (lane == 0) ? prev_tail_blk : shfl_prev_b;
        const bool is_head = (b >= 0) && (b != prev_b);
        const uint32_t head_mask = __ballot_sync(0xffffffffu, is_head);
        const uint32_t before_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const uint32_t incl_mask = (lane == 31) ? 0xFFFFFFFFu : ((2u << lane) - 1u);
        const int r_id = total_runs + __popc(head_mask & incl_mask) - 1;
        sCandRun[c] = (b >= 0) ? r_id : -1;
        if (is_head) {
          const int r_new = total_runs + __popc(head_mask & before_mask);
          sRunBlk[r_new] = b;
          sRunStart[r_new] = static_cast<uint8_t>(c);
          const uint8_t* kblk = key_side_base + static_cast<int64_t>(b) * kBlockSideBytes;
          const uint8_t* vblk = value_side_base + static_cast<int64_t>(b) * kBlockSideBytes;
          sRunKM[r_new] = __half2float(*reinterpret_cast<const __half*>(kblk + 32 + kCptcHeadDim / 2));
          sRunVM[r_new] = __half2float(*reinterpret_cast<const __half*>(vblk + 32 + kCptcHeadDim / 2));
        }
        const int next_b = __shfl_down_sync(0xffffffffu, b, 1);
        const int next_st_b =
            (st + 1 < kSubTiles)
                ? (is_sealed_pos(sIdx[idx_cur * kCandTile + (st + 1) * 32])
                       ? (sIdx[idx_cur * kCandTile + (st + 1) * 32] >> 4)
                       : -1)
                : -1;
        const int after_b = (lane == 31) ? next_st_b : next_b;
        if (b >= 0 && after_b != b) {
          sRunEnd[r_id] = static_cast<uint8_t>(c + 1);
        }
        total_runs += __popc(head_mask);
        prev_tail_blk = __shfl_sync(0xffffffffu, b, 31);
      }
      if (lane == 0) sNumRuns = total_runs;
    }
    __syncthreads();
    const int num_runs = sNumRuns;

    issue_v(idx_cur);
    dsa_prefill::CpAsyncCommit();

    int raw_next2 = -1;
    const bool stage_next2 = (tile + 2 < tiles) && tid < kCandTile;
    if (stage_next2) {
      const int candidate = first_candidate + (tile + 2) * kCandTile + tid;
      raw_next2 = candidate < count ? row_indices[candidate] : -1;
    }

    // Factored BMS K-mean contraction: compute m_k * (q . (128 + u_k) - 136 * sum(q)) once per unique run.
    for (int rb = warp * 8; rb < num_runs; rb += 32) {
      const int r_idx = rb + r0;
      const int blk = (r_idx < num_runs) ? sRunBlk[r_idx] : -1;
      const uint8_t* u_row = (blk >= 0) ? (key_side_base + static_cast<int64_t>(blk) * kBlockSideBytes + 32) : nullptr;
      float acc_km[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        if (u_row != nullptr) {
          b0 = Int4OffsetByteToBf162Plus128(__ldg(u_row + k * 8 + t));
          b1 = Int4OffsetByteToBf162Plus128(__ldg(u_row + k * 8 + 4 + t));
        }
        dsa_prefill::MmaBf16(acc_km, qf[k], b0, b1);
      }
      const int ra = rb + 2 * t;
      const int rbb = ra + 1;
      if (ra < num_runs) {
        const float mk = sRunKM[ra];
        sKMeanDot[r0 * kCandTile + ra] = (acc_km[0] - q_sum136_0) * mk;
        sKMeanDot[(r0 + 8) * kCandTile + ra] = (acc_km[2] - q_sum136_1) * mk;
      }
      if (rbb < num_runs) {
        const float mk = sRunKM[rbb];
        sKMeanDot[r0 * kCandTile + rbb] = (acc_km[1] - q_sum136_0) * mk;
        sKMeanDot[(r0 + 8) * kCandTile + rbb] = (acc_km[3] - q_sum136_1) * mk;
      }
    }

    // Pure CPTC Q * bar_K^T (zero scale/mean ops inside the 16-step MMA loop; 1 word/step for b=2).
    float acc_s[kSubTiles][4];
#pragma unroll
    for (int st = 0; st < kSubTiles; ++st) {
      acc_s[st][0] = acc_s[st][1] = acc_s[st][2] = acc_s[st][3] = 0.0f;
      const int k_cand = warp * (8 * kSubTiles) + st * 8 + r0;
      const int phys = sIdx[idx_cur * kCandTile + k_cand];
      const bool sealed = is_sealed_pos(phys);
      const bool dense = phys >= 0 && !sealed;
      const uint8_t* kr = sKCode + k_cand * kKCodeStride;
      const __nv_bfloat16* dense_row =
          dense ? ((phys < kDsaCptcSinkTokens)
                       ? (sink_k_base + static_cast<int64_t>(phys) * kCptcHeadDim)
                       : (ring_k_base + static_cast<int64_t>(phys & (kDsaCptcRingTokens - 1)) * kCptcHeadDim))
                : nullptr;
      uint32_t w_lo = sealed ? *reinterpret_cast<const uint32_t*>(kr) : 0u;
      const int shift_bits = t * 8;
      const int k2_shift0 = t * 4;
      const int k2_shift1 = k2_shift0 + 16;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        if (sealed) {
          if constexpr (kKBits == 4) {
            const uint32_t w_hi = *reinterpret_cast<const uint32_t*>(kr + k * 8 + 4);
            const uint32_t w_nx = *reinterpret_cast<const uint32_t*>(kr + k * 8 + 8);
            const uint32_t bits0 = __funnelshift_r(w_lo, w_hi, shift_bits);
            const uint32_t bits1 = __funnelshift_r(w_hi, w_nx, shift_bits);
            b0 = PackBf16Imad(sLut[bits0 & 0x3FFu][lut_bank], sLut[(bits0 >> 4) & 0x3FFu][lut_bank]);
            b1 = PackBf16Imad(sLut[bits1 & 0x3FFu][lut_bank], sLut[(bits1 >> 4) & 0x3FFu][lut_bank]);
            w_lo = w_nx;
          } else {
            const uint32_t w_hi = *reinterpret_cast<const uint32_t*>(kr + k * 4 + 4);
            const uint32_t bits0 = __funnelshift_r(w_lo, w_hi, k2_shift0);
            const uint32_t bits1 = __funnelshift_r(w_lo, w_hi, k2_shift1);
            b0 = PackBf16Imad(sLut[bits0 & 0x3FFu][lut_bank], sLut[(bits0 >> 2) & 0x3FFu][lut_bank]);
            b1 = PackBf16Imad(sLut[bits1 & 0x3FFu][lut_bank], sLut[(bits1 >> 2) & 0x3FFu][lut_bank]);
            w_lo = w_hi;
          }
        } else if (dense) {
          const int d0 = k * 16 + 2 * t;
          const int d1 = d0 + 8;
          b0 = __ldg(reinterpret_cast<const uint32_t*>(dense_row + d0));
          b1 = __ldg(reinterpret_cast<const uint32_t*>(dense_row + d1));
        }
        dsa_prefill::MmaBf16(acc_s[st], qf[k], b0, b1);
      }
    }
    __syncthreads();  // Ensure sKMeanDot writes from all warps are visible.

    const int cbase = warp * (8 * kSubTiles) + 2 * t;
    float s0[kSubTiles * 2];
    float s1[kSubTiles * 2];
    bool va[kSubTiles * 2];
    float m0 = -FLT_MAX;
    float m1 = -FLT_MAX;
#pragma unroll
    for (int st = 0; st < kSubTiles; ++st) {
      const int cb = cbase + st * 8;
      const int2 ia = *reinterpret_cast<const int2*>(sIdx + idx_cur * kCandTile + cb);
      va[st * 2] = ia.x != -1;
      va[st * 2 + 1] = ia.y != -1;
      const int run0 = sCandRun[cb];
      const int run1 = sCandRun[cb + 1];
      const float md00 = run0 >= 0 ? sKMeanDot[r0 * kCandTile + run0] : 0.0f;
      const float md01 = run1 >= 0 ? sKMeanDot[r0 * kCandTile + run1] : 0.0f;
      const float md10 = run0 >= 0 ? sKMeanDot[(r0 + 8) * kCandTile + run0] : 0.0f;
      const float md11 = run1 >= 0 ? sKMeanDot[(r0 + 8) * kCandTile + run1] : 0.0f;
      const float ka0 = sKA[cb];
      const float ka1 = sKA[cb + 1];
      s0[st * 2] = va[st * 2] ? fmaf(acc_s[st][0], ka0, md00) * scale : -FLT_MAX;
      s0[st * 2 + 1] = va[st * 2 + 1] ? fmaf(acc_s[st][1], ka1, md01) * scale : -FLT_MAX;
      s1[st * 2] = va[st * 2] ? fmaf(acc_s[st][2], ka0, md10) * scale : -FLT_MAX;
      s1[st * 2 + 1] = va[st * 2 + 1] ? fmaf(acc_s[st][3], ka1, md11) * scale : -FLT_MAX;
      m0 = fmaxf(m0, fmaxf(s0[st * 2], s0[st * 2 + 1]));
      m1 = fmaxf(m1, fmaxf(s1[st * 2], s1[st * 2 + 1]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    if (t == 0) {
      sM[r0 * 4 + warp] = m0;
      sM[(r0 + 8) * 4 + warp] = m1;
    }
    __syncthreads();  // sKMeanDot is now dead and safely aliased by sPRaw.

    const float4 mx0 = *reinterpret_cast<const float4*>(sM + r0 * 4);
    const float4 mx1 = *reinterpret_cast<const float4*>(sM + (r0 + 8) * 4);
    const float new_max0 = fmaxf(run_max0, fmaxf(fmaxf(mx0.x, mx0.y), fmaxf(mx0.z, mx0.w)));
    const float new_max1 = fmaxf(run_max1, fmaxf(fmaxf(mx1.x, mx1.y), fmaxf(mx1.z, mx1.w)));
    const float alpha0 = run_max0 == -FLT_MAX ? 0.0f : expf(run_max0 - new_max0);
    const float alpha1 = run_max1 == -FLT_MAX ? 0.0f : expf(run_max1 - new_max1);
    float tile_sum0 = 0.0f;
    float tile_sum1 = 0.0f;
#pragma unroll
    for (int st = 0; st < kSubTiles; ++st) {
      const int cb = cbase + st * 8;
      const float p00 = va[st * 2] ? expf(s0[st * 2] - new_max0) : 0.0f;
      const float p01 = va[st * 2 + 1] ? expf(s0[st * 2 + 1] - new_max0) : 0.0f;
      const float p10 = va[st * 2] ? expf(s1[st * 2] - new_max1) : 0.0f;
      const float p11 = va[st * 2 + 1] ? expf(s1[st * 2 + 1] - new_max1) : 0.0f;
      tile_sum0 += p00 + p01;
      tile_sum1 += p10 + p11;
      if (num_runs > 0) {
        *reinterpret_cast<float2*>(sPRaw + r0 * kCandTile + cb) = make_float2(p00, p01);
        *reinterpret_cast<float2*>(sPRaw + (r0 + 8) * kCandTile + cb) = make_float2(p10, p11);
      }
      const float va0 = sVA[cb];
      const float va1 = sVA[cb + 1];
      *reinterpret_cast<__nv_bfloat162*>(sP + r0 * kPStride + cb) = __floats2bfloat162_rn(p00 * va0, p01 * va1);
      *reinterpret_cast<__nv_bfloat162*>(sP + (r0 + 8) * kPStride + cb) = __floats2bfloat162_rn(p10 * va0, p11 * va1);
    }
    run_sum0 = run_sum0 * alpha0 + tile_sum0;
    run_sum1 = run_sum1 * alpha1 + tile_sum1;
    run_max0 = new_max0;
    run_max1 = new_max1;

    dsa_prefill::CpAsyncWait<0>();
    __syncthreads();
    if (tid < kCandTile) {
      uint8_t* vr = sVCode + tid * kVCodeStride;
      *reinterpret_cast<uint32_t*>(vr + kVCodeBytesRow) = *reinterpret_cast<const uint32_t*>(vr);
    }
    if (num_runs > 0) {
      const int run_cols = (num_runs + 15) & ~15;
      for (int idx = tid; idx < kCptcMaxGroup * run_cols; idx += kCptcThreads) {
        const int h = idx / run_cols;
        const int r = idx - h * run_cols;
        __nv_bfloat16 val = __float2bfloat16_rn(0.0f);
        if (h < group && r < num_runs) {
          float sp = 0.0f;
          const int c_beg = static_cast<int>(sRunStart[r]);
          const int c_end = static_cast<int>(sRunEnd[r]);
          const float* pr = sPRaw + h * kCandTile;
          for (int c = c_beg; c < c_end; ++c) sp += pr[c];
          val = __float2bfloat16_rn(sp * sRunVM[r]);
        }
        sRunP[h * kPStride + r] = val;
      }
    }
    __syncthreads();
    if (tile + 1 < tiles) {
      issue_k(idx_next);
    }
    dsa_prefill::CpAsyncCommit();

    if (__any_sync(0xffffffffu, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        acc_o[n][0] *= alpha0;
        acc_o[n][1] *= alpha0;
        acc_o[n][2] *= alpha1;
        acc_o[n][3] *= alpha1;
      }
    }

    // Pure CPTC P * bar_V: carry w_lo across pair=0..3 (halves sVCode SMEM loads for b=4; 1 word/pair for b=2).
    constexpr int kVBytesPerGroup = kVBits == 4 ? 8 : 4;
    const int v_shift_bits = r0 * 4;
    const int v2_shift0 = r0 * 2;
    const int v2_shift1 = v2_shift0 + 16;
    const int base_g = warp * 4;
    const int base_byte = base_g * kVBytesPerGroup;
#pragma unroll
    for (int kk = 0; kk < kCandTile / 16; ++kk) {
      uint32_t a[4];
      dsa_prefill::LdmatrixX4(a, sP + (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8);
      const int c0 = kk * 16 + 2 * t;
      const int c1 = c0 + 1;
      const int c2 = c0 + 8;
      const int c3 = c0 + 9;
      const int ph0 = sIdx[idx_cur * kCandTile + c0];
      const int ph1 = sIdx[idx_cur * kCandTile + c1];
      const int ph2 = sIdx[idx_cur * kCandTile + c2];
      const int ph3 = sIdx[idx_cur * kCandTile + c3];
      const bool s_c0 = is_sealed_pos(ph0);
      const bool s_c1 = is_sealed_pos(ph1);
      const bool s_c2 = is_sealed_pos(ph2);
      const bool s_c3 = is_sealed_pos(ph3);
      const uint8_t* vc0 = sVCode + c0 * kVCodeStride + base_byte;
      const uint8_t* vc1 = sVCode + c1 * kVCodeStride + base_byte;
      const uint8_t* vc2 = sVCode + c2 * kVCodeStride + base_byte;
      const uint8_t* vc3 = sVCode + c3 * kVCodeStride + base_byte;
      const __nv_bfloat16* dv0 =
          (ph0 >= 0 && !s_c0)
              ? ((ph0 < kDsaCptcSinkTokens)
                     ? (sink_v_base + static_cast<int64_t>(ph0) * kCptcHeadDim)
                     : (ring_v_base + static_cast<int64_t>(ph0 & (kDsaCptcRingTokens - 1)) * kCptcHeadDim))
              : nullptr;
      const __nv_bfloat16* dv1 =
          (ph1 >= 0 && !s_c1)
              ? ((ph1 < kDsaCptcSinkTokens)
                     ? (sink_v_base + static_cast<int64_t>(ph1) * kCptcHeadDim)
                     : (ring_v_base + static_cast<int64_t>(ph1 & (kDsaCptcRingTokens - 1)) * kCptcHeadDim))
              : nullptr;
      const __nv_bfloat16* dv2 =
          (ph2 >= 0 && !s_c2)
              ? ((ph2 < kDsaCptcSinkTokens)
                     ? (sink_v_base + static_cast<int64_t>(ph2) * kCptcHeadDim)
                     : (ring_v_base + static_cast<int64_t>(ph2 & (kDsaCptcRingTokens - 1)) * kCptcHeadDim))
              : nullptr;
      const __nv_bfloat16* dv3 =
          (ph3 >= 0 && !s_c3)
              ? ((ph3 < kDsaCptcSinkTokens)
                     ? (sink_v_base + static_cast<int64_t>(ph3) * kCptcHeadDim)
                     : (ring_v_base + static_cast<int64_t>(ph3 & (kDsaCptcRingTokens - 1)) * kCptcHeadDim))
              : nullptr;

      uint32_t w0_lo = s_c0 ? *reinterpret_cast<const uint32_t*>(vc0) : 0u;
      uint32_t w1_lo = s_c1 ? *reinterpret_cast<const uint32_t*>(vc1) : 0u;
      uint32_t w2_lo = s_c2 ? *reinterpret_cast<const uint32_t*>(vc2) : 0u;
      uint32_t w3_lo = s_c3 ? *reinterpret_cast<const uint32_t*>(vc3) : 0u;

      auto decode_v_pair = [&](bool sc, const uint8_t* vc, const __nv_bfloat16* dv, uint32_t& w_lo,
                               int pair, int d0, int d1, uint32_t& u0, uint32_t& u1) {
        if (sc) {
          if constexpr (kVBits == 4) {
            const int off = pair * 8;
            const uint32_t w_hi = *reinterpret_cast<const uint32_t*>(vc + off + 4);
            const uint32_t w_nx = *reinterpret_cast<const uint32_t*>(vc + off + 8);
            u0 = sLut[__funnelshift_r(w_lo, w_hi, v_shift_bits) & 0x3FFu][lut_bank];
            u1 = sLut[__funnelshift_r(w_hi, w_nx, v_shift_bits) & 0x3FFu][lut_bank];
            w_lo = w_nx;
          } else {
            const uint32_t w_hi = *reinterpret_cast<const uint32_t*>(vc + pair * 4 + 4);
            u0 = sLut[__funnelshift_r(w_lo, w_hi, v2_shift0) & 0x3FFu][lut_bank];
            u1 = sLut[__funnelshift_r(w_lo, w_hi, v2_shift1) & 0x3FFu][lut_bank];
            w_lo = w_hi;
          }
        } else if (dv != nullptr) {
          u0 = static_cast<uint32_t>(__bfloat16_as_ushort(__ldg(dv + d0)));
          u1 = static_cast<uint32_t>(__bfloat16_as_ushort(__ldg(dv + d1)));
        } else {
          u0 = 0u;
          u1 = 0u;
        }
      };

#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        const int d0 = (base_g + pair) * 16 + r0;
        const int d1 = d0 + 8;
        uint32_t u0_0, u0_1, u1_0, u1_1, u2_0, u2_1, u3_0, u3_1;
        decode_v_pair(s_c0, vc0, dv0, w0_lo, pair, d0, d1, u0_0, u0_1);
        decode_v_pair(s_c1, vc1, dv1, w1_lo, pair, d0, d1, u1_0, u1_1);
        decode_v_pair(s_c2, vc2, dv2, w2_lo, pair, d0, d1, u2_0, u2_1);
        decode_v_pair(s_c3, vc3, dv3, w3_lo, pair, d0, d1, u3_0, u3_1);

        const uint32_t b0 = PackBf16Imad(u0_0, u1_0);
        const uint32_t b1 = PackBf16Imad(u2_0, u3_0);
        const uint32_t b2 = PackBf16Imad(u0_1, u1_1);
        const uint32_t b3 = PackBf16Imad(u2_1, u3_1);
        dsa_prefill::MmaBf16(acc_o[pair * 2], a, b0, b1);
        dsa_prefill::MmaBf16(acc_o[pair * 2 + 1], a, b2, b3);
      }
    }

    // Factored BMS V-mean rank-num_runs update: acc_o += sum_r (m_v[r] * sum_{c in r} p[c]) * (u_v[r] - 8).
    const int d_nib_shift = (r0 & 1) * 4;
    for (int rb = 0; rb < num_runs; rb += 16) {
      uint32_t a_vm[4];
      dsa_prefill::LdmatrixX4(a_vm, sRunP + (lane & 15) * kPStride + rb + (lane >> 4) * 8);
      const int r0_v = rb + 2 * t;
      const int r1_v = r0_v + 1;
      const int r2_v = r0_v + 8;
      const int r3_v = r0_v + 9;
      const uint8_t* u0 = (r0_v < num_runs)
                              ? (value_side_base + static_cast<int64_t>(sRunBlk[r0_v]) * kBlockSideBytes + 32)
                              : nullptr;
      const uint8_t* u1 = (r1_v < num_runs)
                              ? (value_side_base + static_cast<int64_t>(sRunBlk[r1_v]) * kBlockSideBytes + 32)
                              : nullptr;
      const uint8_t* u2 = (r2_v < num_runs)
                              ? (value_side_base + static_cast<int64_t>(sRunBlk[r2_v]) * kBlockSideBytes + 32)
                              : nullptr;
      const uint8_t* u3 = (r3_v < num_runs)
                              ? (value_side_base + static_cast<int64_t>(sRunBlk[r3_v]) * kBlockSideBytes + 32)
                              : nullptr;
      auto load_vm = [&](const uint8_t* ptr, int byte_idx) -> __nv_bfloat16 {
        if (ptr == nullptr) return __float2bfloat16_rn(0.0f);
        const uint8_t mb = __ldg(ptr + byte_idx);
        return Int4OffsetNibbleToBf16((mb >> d_nib_shift) & 0xFu);
      };
#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        const int g = warp * 4 + pair;
        const int byte0 = (g * 16 + r0) >> 1;
        const int byte1 = byte0 + 4;
        const uint32_t b0 = Bf162ToBits(__halves2bfloat162(load_vm(u0, byte0), load_vm(u1, byte0)));
        const uint32_t b1 = Bf162ToBits(__halves2bfloat162(load_vm(u2, byte0), load_vm(u3, byte0)));
        const uint32_t b2 = Bf162ToBits(__halves2bfloat162(load_vm(u0, byte1), load_vm(u1, byte1)));
        const uint32_t b3 = Bf162ToBits(__halves2bfloat162(load_vm(u2, byte1), load_vm(u3, byte1)));
        dsa_prefill::MmaBf16(acc_o[pair * 2], a_vm, b0, b1);
        dsa_prefill::MmaBf16(acc_o[pair * 2 + 1], a_vm, b2, b3);
      }
    }

    if (stage_next2) {
      sIdx[idx_next2 * kCandTile + tid] = resolve_index(raw_next2);
    }
    idx_cur = idx_next;
    idx_next = idx_next2;
    idx_next2 = idx_next2 + 1 == 3 ? 0 : idx_next2 + 1;
  }

  float l0 = run_sum0;
  float l1 = run_sum1;
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  __syncthreads();
  if (t == 0) {
    sM[r0 * 4 + warp] = l0;
    sM[(r0 + 8) * 4 + warp] = l1;
  }
  __syncthreads();
  const float4 ls0 = *reinterpret_cast<const float4*>(sM + r0 * 4);
  const float4 ls1 = *reinterpret_cast<const float4*>(sM + (r0 + 8) * 4);
  const float sum0 = (ls0.x + ls0.y) + (ls0.z + ls0.w);
  const float sum1 = (ls1.x + ls1.y) + (ls1.z + ls1.w);

  if constexpr (kSplitK) {
    const int partial_block0 = (row * num_heads + kv_head * group + r0) * split_count + split;
    const int partial_block1 = partial_block0 + 8 * split_count;
    if (warp == 0 && t == 0) {
      if (r0 < group) {
        partial_max[partial_block0] = run_max0;
        partial_sum[partial_block0] = sum0;
      }
      if (r0 + 8 < group) {
        partial_max[partial_block1] = run_max1;
        partial_sum[partial_block1] = sum1;
      }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int dim = warp * 64 + n * 8 + t * 2;
      if (r0 < group) {
        const float2 v = make_float2(acc_o[n][0], acc_o[n][1]);
        *reinterpret_cast<float2*>(partial_output + static_cast<int64_t>(partial_block0) * kCptcHeadDim + dim) = v;
      }
      if (r0 + 8 < group) {
        const float2 v = make_float2(acc_o[n][2], acc_o[n][3]);
        *reinterpret_cast<float2*>(partial_output + static_cast<int64_t>(partial_block1) * kCptcHeadDim + dim) = v;
      }
    }
    return;
  }

  // Prefill epilogue: normalize in rotated space -> single inverse RHT -> optional output_gate -> store BF16.
  const float inv0 = sum0 == 0.0f ? 0.0f : (1.0f / sum0);
  const float inv1 = sum1 == 0.0f ? 0.0f : (1.0f / sum1);
  __syncthreads();
  float* sO = reinterpret_cast<float*>(smem_raw);
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int dim = warp * 64 + n * 8 + t * 2;
    if (r0 < group) {
      sO[r0 * kCptcHeadDim + dim] = acc_o[n][0] * inv0;
      sO[r0 * kCptcHeadDim + dim + 1] = acc_o[n][1] * inv0;
    }
    if (r0 + 8 < group) {
      sO[(r0 + 8) * kCptcHeadDim + dim] = acc_o[n][2] * inv1;
      sO[(r0 + 8) * kCptcHeadDim + dim + 1] = acc_o[n][3] * inv1;
    }
  }
  __syncthreads();

  for (int h = warp; h < group; h += 4) {
    float ov[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      ov[r] = sO[h * kCptcHeadDim + lane + 32 * r];
    }
    KvRhtInverseWarp<kCptcHeadDim>(ov, lane);
    const int64_t out_base = (static_cast<int64_t>(row) * num_heads + kv_head * group + h) * kCptcHeadDim;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float val = ov[r];
      if (output_gate != nullptr) {
        val *= dsa_prefill::SigmoidGate(__bfloat162float(output_gate[out_base + lane + 32 * r]));
      }
      output[out_base + lane + 32 * r] = __float2bfloat16(val);
    }
  }
#else
  (void)query;
  (void)key;
  (void)value;
  (void)key_side;
  (void)value_side;
  (void)dense;
  (void)selected_indices;
  (void)selected_counts;
  (void)seqlens_k;
  (void)output;
  (void)partial_max;
  (void)partial_sum;
  (void)partial_output;
  (void)split_count;
  (void)sequence_length;
  (void)num_heads;
  (void)kv_num_heads;
  (void)capacity;
  (void)max_selected;
  (void)scale;
  (void)query_fp16;
  (void)active_rows;
  (void)plan;
  (void)output_gate;
#endif
}

// ---- Exact FP32 Reference Fallback for SealKV k4v4/k4v2/k2v2_cptc (head_dim in {32, 64, 128, 256}) ----

template <typename T, int kHeadDim, int kKBits = 4, int kVBits = 4>
__global__ void DsaCptcReferenceKernel(
    const T* __restrict__ query,
    const uint8_t* __restrict__ key,
    const uint8_t* __restrict__ value,
    const uint8_t* __restrict__ key_side,
    const uint8_t* __restrict__ value_side,
    DsaCptcDenseCache dense,
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ seqlens_k,
    const T* __restrict__ head_sink,
    const T* __restrict__ output_gate,
    T* __restrict__ output,
    int total_rows,
    int sequence_length,
    int num_heads,
    int kv_num_heads,
    int capacity,
    int max_selected,
    float scale,
    bool query_fp16,
    bool smooth_softmax,
    const int64_t* __restrict__ active_rows) {
  const int64_t q_block = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int row = static_cast<int>(q_block / num_heads);
  const int head = static_cast<int>(q_block - static_cast<int64_t>(row) * num_heads);
  if (row >= total_rows) return;

  const int batch = row / sequence_length;
  const int s = row - batch * sequence_length;
  const int lane = threadIdx.x & 31;
  constexpr int R = kHeadDim / 32;
  const int64_t out_base = q_block * kHeadDim;

  if (row >= dsa_prefill::ActiveRows(active_rows, total_rows)) {
#pragma unroll
    for (int r = 0; r < R; ++r) output[out_base + lane + 32 * r] = dsa_dynamic_kv::StoreFromFloat<T>(0.0f);
    return;
  }

  const int total_length = seqlens_k[batch] + 1;
  if (total_length < sequence_length || total_length > capacity) {
#pragma unroll
    for (int r = 0; r < R; ++r) output[out_base + lane + 32 * r] = dsa_dynamic_kv::StoreFromFloat<T>(0.0f);
    return;
  }

  const int query_position = total_length - sequence_length + s;
  const int count = max(0, min(selected_counts[row], max_selected));
  const int sealed_end = dense.sealed_end[batch];
  const int32_t* row_indices = selected_indices + static_cast<int64_t>(row) * max_selected;
  const int kv_head = head / (num_heads / kv_num_heads);
  const int64_t bh = static_cast<int64_t>(batch) * kv_num_heads + kv_head;
  const int64_t kv_head_slots = bh * capacity;

  float qv[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    qv[r] = dsa_dynamic_kv::LoadAsFloat(query, out_base + lane + 32 * r, query_fp16);
  }
  KvRhtForwardWarp<kHeadDim>(qv, lane);

  const bool has_sink = head_sink != nullptr || smooth_softmax;
  float max_logit = head_sink != nullptr ? dsa_dynamic_kv::LoadAsFloat(head_sink, head, false)
                                         : (smooth_softmax ? 0.0f : -FLT_MAX);
  float denom = has_sink ? 1.0f : 0.0f;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.0f;

  constexpr int kSideExt = SealKvSideExtent(kHeadDim);
  constexpr int kBlockSideBytes = SealKvBlockSideBytes(kHeadDim);
  constexpr int kKRowBytes = (kHeadDim * kKBits) / 8;
  constexpr int kVRowBytes = (kHeadDim * kVBits) / 8;
  const uint8_t* k_base = key + kv_head_slots * kKRowBytes;
  const uint8_t* v_base = value + kv_head_slots * kVRowBytes;
  const uint8_t* ks_base = key_side + kv_head_slots * kSideExt;
  const uint8_t* vs_base = value_side + kv_head_slots * kSideExt;
  const __nv_bfloat16* sink_k_base =
      reinterpret_cast<const __nv_bfloat16*>(dense.sink_key) + bh * kDsaCptcSinkTokens * kHeadDim;
  const __nv_bfloat16* sink_v_base =
      reinterpret_cast<const __nv_bfloat16*>(dense.sink_value) + bh * kDsaCptcSinkTokens * kHeadDim;
  const __nv_bfloat16* ring_k_base =
      reinterpret_cast<const __nv_bfloat16*>(dense.ring_key) + bh * kDsaCptcRingTokens * kHeadDim;
  const __nv_bfloat16* ring_v_base =
      reinterpret_cast<const __nv_bfloat16*>(dense.ring_value) + bh * kDsaCptcRingTokens * kHeadDim;

  auto decode_cptc4_dim = [&](const uint8_t* code_row, const uint8_t* blk_side, int off_in_blk, int d) -> float {
    const int d0 = d;
    const int d1 = (d + 1) & (kHeadDim - 1);
    const int d2 = (d + 2) & (kHeadDim - 1);
    const uint32_t n0 = (code_row[d0 >> 1] >> ((d0 & 1) * 4)) & 0xFu;
    const uint32_t n1 = (code_row[d1 >> 1] >> ((d1 & 1) * 4)) & 0xFu;
    const uint32_t n2 = (code_row[d2 >> 1] >> ((d2 & 1) * 4)) & 0x3u;
    const uint32_t w = n0 | (n1 << 4) | (n2 << 8);
    const float a = __half2float(reinterpret_cast<const __half*>(blk_side)[off_in_blk]);
    const uint8_t* u_ptr = blk_side + kDsaCptcBlockSize * 2;
    const float m = __half2float(*reinterpret_cast<const __half*>(u_ptr + kHeadDim / 2));
    const int u = (u_ptr[d >> 1] >> ((d & 1) * 4)) & 0xF;
    return fmaf(a, KvSealKvCptcL10Value(w), m * static_cast<float>(u - 8));
  };

  auto decode_cptc2_dim = [&](const uint8_t* code_row, const uint8_t* blk_side, int off_in_blk, int d) -> float {
    const int d0 = d;
    const int d1 = (d + 1) & (kHeadDim - 1);
    const int d2 = (d + 2) & (kHeadDim - 1);
    const int d3 = (d + 3) & (kHeadDim - 1);
    const int d4 = (d + 4) & (kHeadDim - 1);
    const uint32_t s0 = (code_row[d0 >> 2] >> ((d0 & 3) * 2)) & 0x3u;
    const uint32_t s1 = (code_row[d1 >> 2] >> ((d1 & 3) * 2)) & 0x3u;
    const uint32_t s2 = (code_row[d2 >> 2] >> ((d2 & 3) * 2)) & 0x3u;
    const uint32_t s3 = (code_row[d3 >> 2] >> ((d3 & 3) * 2)) & 0x3u;
    const uint32_t s4 = (code_row[d4 >> 2] >> ((d4 & 3) * 2)) & 0x3u;
    const uint32_t w = s0 | (s1 << 2) | (s2 << 4) | (s3 << 6) | (s4 << 8);
    const float a = __half2float(reinterpret_cast<const __half*>(blk_side)[off_in_blk]);
    const uint8_t* u_ptr = blk_side + kDsaCptcBlockSize * 2;
    const float m = __half2float(*reinterpret_cast<const __half*>(u_ptr + kHeadDim / 2));
    const int u = (u_ptr[d >> 1] >> ((d & 1) * 4)) & 0xF;
    return fmaf(a, KvSealKvCptcL10Value(w), m * static_cast<float>(u - 8));
  };

  auto decode_cptc_k_dim = [&](const uint8_t* code_row, const uint8_t* blk_side, int off_in_blk, int d) -> float {
    if constexpr (kKBits == 4) return decode_cptc4_dim(code_row, blk_side, off_in_blk, d);
    return decode_cptc2_dim(code_row, blk_side, off_in_blk, d);
  };
  auto decode_cptc_v_dim = [&](const uint8_t* code_row, const uint8_t* blk_side, int off_in_blk, int d) -> float {
    if constexpr (kVBits == 4) return decode_cptc4_dim(code_row, blk_side, off_in_blk, d);
    return decode_cptc2_dim(code_row, blk_side, off_in_blk, d);
  };

  for (int i = 0; i < count; ++i) {
    const int idx = row_indices[i];
    if (idx < 0 || idx >= total_length || idx > query_position || idx >= capacity) continue;
    const bool sealed = idx >= kDsaCptcSinkTokens && idx < sealed_end;
    float dot = 0.0f;
    if (sealed) {
      const uint8_t* kr = k_base + static_cast<int64_t>(idx) * kKRowBytes;
      const uint8_t* kblk = ks_base + static_cast<int64_t>(idx >> 4) * kBlockSideBytes;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        dot += qv[r] * decode_cptc_k_dim(kr, kblk, idx & 15, lane + 32 * r);
      }
    } else {
      const __nv_bfloat16* kr =
          (idx < kDsaCptcSinkTokens)
              ? (sink_k_base + static_cast<int64_t>(idx) * kHeadDim)
              : (ring_k_base + static_cast<int64_t>(idx & (kDsaCptcRingTokens - 1)) * kHeadDim);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        dot += qv[r] * __bfloat162float(kr[lane + 32 * r]);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float logit = dot * scale;
    const float new_max = fmaxf(max_logit, logit);
    const float alpha = max_logit == -FLT_MAX ? 0.0f : expf(max_logit - new_max);
    const float prob = expf(logit - new_max);
    denom = denom * alpha + prob;
    max_logit = new_max;

    if (sealed) {
      const uint8_t* vr = v_base + static_cast<int64_t>(idx) * kVRowBytes;
      const uint8_t* vblk = vs_base + static_cast<int64_t>(idx >> 4) * kBlockSideBytes;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float vv = decode_cptc_v_dim(vr, vblk, idx & 15, lane + 32 * r);
        acc[r] = acc[r] * alpha + prob * vv;
      }
    } else {
      const __nv_bfloat16* vr =
          (idx < kDsaCptcSinkTokens)
              ? (sink_v_base + static_cast<int64_t>(idx) * kHeadDim)
              : (ring_v_base + static_cast<int64_t>(idx & (kDsaCptcRingTokens - 1)) * kHeadDim);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        acc[r] = acc[r] * alpha + prob * __bfloat162float(vr[lane + 32 * r]);
      }
    }
  }

  const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] *= inv;
  KvRhtInverseWarp<kHeadDim>(acc, lane);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float val = acc[r];
    if (output_gate != nullptr) {
      val *= dsa_prefill::SigmoidGate(dsa_dynamic_kv::LoadAsFloat(output_gate, out_base + lane + 32 * r, false));
    }
    output[out_base + lane + 32 * r] = dsa_dynamic_kv::StoreFromFloat<T>(val);
  }
}

}  // namespace dsa_cptc
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
