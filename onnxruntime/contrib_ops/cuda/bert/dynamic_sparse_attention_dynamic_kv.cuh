// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dynamic KV cache format kernels (k8v4 and nvfp4_g16) for CUDA DynamicSparseAttention:
//   - DsaAppendDynamicKvKernel: optional QK-norm/RoPE + normalized Sylvester Hadamard + FP8/NVFP4 row encoding
//   - DynamicSparseAttentionDynamicKvTcKernel: FP16 Tensor-Core (m16n8k16) prefill and split-K decode kernels for
//     head_dim=256 (Hadamard-rotated Q, register dequant of FP8/NVFP4 tiles, single inverse Hadamard on output)
//   - DsaDynamicKvReferenceKernel: exact FP32 reference fallback for arbitrary head_dim in {32, 64, 128, 256},
//     local_plus_selected, head_sink, float activations, or ORT_DSA_DYNAMIC_KV_REF=1 verification.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

#include "contrib_ops/cuda/bert/dynamic_sparse_attention_impl.h"
#include "contrib_ops/cuda/bert/dynamic_sparse_attention_prefill.cuh"
#include "contrib_ops/cuda/bert/kv_cache_codecs.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace dsa_dynamic_kv {

// ---- Fast device decode helpers (SM89 hardware FP8 + register-only __byte_perm FP4) ----

__device__ __forceinline__ __half Fp8ToHalf(uint8_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3));
#else
  return __float2half_rn(KvDecodeFp8E4M3(bits));
#endif
}

__device__ __forceinline__ __half2 Fp8x2ToHalf2(uint16_t bits2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half2(__nv_cvt_fp8x2_to_halfraw2(bits2, __NV_E4M3));
#else
  return __halves2half2(Fp8ToHalf(static_cast<uint8_t>(bits2 & 0xFFu)),
                        Fp8ToHalf(static_cast<uint8_t>(bits2 >> 8)));
#endif
}

// High bytes of IEEE FP16 representations of OCP FP4 E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}:
//   0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46 (low byte is always 0x00).
__device__ __forceinline__ uint32_t Fp4NibbleToHalfBits(uint32_t nib) {
  const uint32_t hi_byte = __byte_perm(0x3E3C3800u, 0x46444240u, nib & 7u) & 0xFFu;
  return (hi_byte << 8) | ((nib & 8u) << 12);
}

__device__ __forceinline__ __half2 Fp4TwoNibblesToHalf2(uint32_t n0, uint32_t n1) {
  const uint32_t packed = Fp4NibbleToHalfBits(n0) | (Fp4NibbleToHalfBits(n1) << 16);
  return *reinterpret_cast<const __half2*>(&packed);
}

__device__ __forceinline__ __half2 Fp4ByteToHalf2(uint8_t byte) {
  return Fp4TwoNibblesToHalf2(byte & 0x0Fu, (byte >> 4) & 0x0Fu);
}

__device__ __forceinline__ uint32_t Half2ToBits(__half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <typename T>
__device__ __forceinline__ float LoadAsFloat(const T* ptr, int64_t idx, bool is_fp16) {
  if constexpr (std::is_same_v<T, __half>) {
    return __half2float(ptr[idx]);
  } else {
    if (is_fp16) {
      return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      return __bfloat162float(ptr[idx]);
    } else {
      return static_cast<float>(ptr[idx]);
    }
  }
}

template <typename T>
__device__ __forceinline__ T StoreFromFloat(float v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __float2bfloat16(v);
  } else if constexpr (std::is_same_v<T, __half>) {
    return __float2half_rn(v);
  } else {
    return static_cast<T>(v);
  }
}

// ---- Fused dynamic KV append kernel (optional K-norm/RoPE + Hadamard + FP8/NVFP4 encode) ----
// Grid: (batch_size * sequence_length, kv_num_heads), Block: 64 threads (warp 0 = K, warp 1 = V).

template <typename T, DsaDynamicKvMode kMode, int kHeadDim>
__global__ void DsaAppendDynamicKvKernel(
    const T* __restrict__ query,
    const T* __restrict__ key,
    const T* __restrict__ value,
    uint8_t* __restrict__ present_key,
    uint8_t* __restrict__ present_value,
    void* __restrict__ key_side,
    void* __restrict__ value_side,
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
  if (row >= dsa_prefill::ActiveRows(active_rows, total_rows)) {
    return;
  }
  const int kv_head = static_cast<int>(blockIdx.y);
  const int batch = row / sequence_length;
  const int s = row - batch * sequence_length;
  const int64_t total_length64 = static_cast<int64_t>(seqlens_k[batch]) + 1;
  if (total_length64 < sequence_length || total_length64 > capacity) {
    return;
  }
  const int total_length = static_cast<int>(total_length64);
  const int write_pos = total_length - sequence_length + s;
  if (write_pos < 0 || write_pos >= capacity) {
    return;
  }

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int R = kHeadDim / 32;
  __shared__ float smem_rows[2][kHeadDim];
  float* row_s = smem_rows[warp];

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

  float vals[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    vals[r] = LoadAsFloat(src_ptr, src_base + lane + 32 * r, src_fp16);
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
                                  : LoadAsFloat(k_norm_weight, d, false);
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
                                          : LoadAsFloat(cos_cache, rot_base + pair, false);
              const float sn = rotary_fp32 ? reinterpret_cast<const float*>(sin_cache)[rot_base + pair]
                                           : LoadAsFloat(sin_cache, rot_base + pair, false);
              const float x0 = row_s[rotary_offset + 2 * pair];
              const float x1 = row_s[rotary_offset + 2 * pair + 1];
              vals[r] = (rel & 1) == 0 ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
            } else {
              const bool first_half = rel < half_rot;
              const int pair = first_half ? rel : (rel - half_rot);
              const float c = rotary_fp32 ? reinterpret_cast<const float*>(cos_cache)[rot_base + pair]
                                          : LoadAsFloat(cos_cache, rot_base + pair, false);
              const float sn = rotary_fp32 ? reinterpret_cast<const float*>(sin_cache)[rot_base + pair]
                                           : LoadAsFloat(sin_cache, rot_base + pair, false);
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

  // Normalized Sylvester Hadamard rotation (self-inverse).
  KvNormalizedHadamardWarp<kHeadDim>(vals, lane);

  const int64_t slot = (static_cast<int64_t>(batch) * kv_num_heads + kv_head) * capacity + write_pos;
  if (warp == 0) {
    if constexpr (kMode == DsaDynamicKvMode::kK8V4) {
      KvEncodeFp8RowWarp<kHeadDim>(vals, lane, present_key + slot * kHeadDim,
                                   reinterpret_cast<__half*>(key_side) + slot);
    } else {
      KvEncodeNvfp4G16RowWarp<kHeadDim>(vals, lane, row_s, present_key + slot * (kHeadDim / 2),
                                        reinterpret_cast<uint8_t*>(key_side) + slot * (kHeadDim / 16));
    }
  } else {
    KvEncodeNvfp4G16RowWarp<kHeadDim>(vals, lane, row_s, present_value + slot * (kHeadDim / 2),
                                      reinterpret_cast<uint8_t*>(value_side) + slot * (kHeadDim / 16));
  }
}

// ---- Tensor-Core (m16n8k16) Dynamic-KV prefill and split-K decode kernel (head_dim == 256) ----

constexpr int kDynThreads = 128;
constexpr int kDynDecodeCandTile = 32;
constexpr int kDynPrefillCandTile = 64;
constexpr int kDynHeadDim = 256;
constexpr int kDynMaxGroup = 16;
constexpr int kDynQStride = kDynHeadDim + 8;       // 264 halfs
constexpr int kDynK8Stride = kDynHeadDim + 16;     // 272 bytes (17 * 16)
constexpr int kDynNv4Stride = 144;                 // 128 + 16 bytes (9 * 16)
constexpr int kDynScaleGroups = kDynHeadDim / 16;  // 16 bytes/row
constexpr float kDynLog2e = 1.44269504088896340736f;
// Rotated Q is staged in FP16 for the tensor cores. BF16 activations can be finite but outside FP16 range, so a
// head whose rotated |Q| exceeds this bound is scaled by a power of two, and its scores are scaled back in FP32.
constexpr float kDynQFp16Bound = 16384.0f;

__device__ __forceinline__ float DynFastExp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

template <DsaDynamicKvMode kMode, bool kSplitK, int kCandTile = kSplitK ? kDynDecodeCandTile : kDynPrefillCandTile>
constexpr size_t DynamicKvTcSharedBytes() {
  constexpr int kPStride = kCandTile + 8;
  constexpr size_t kKBytes = static_cast<size_t>(kCandTile) *
                             (kMode == DsaDynamicKvMode::kK8V4 ? kDynK8Stride : kDynNv4Stride);
  constexpr size_t kVBytes = static_cast<size_t>(kCandTile) * kDynNv4Stride;
  constexpr size_t kScaleBytes = 2 * static_cast<size_t>(kCandTile) * kDynScaleGroups;  // sKScale + sVScale
  constexpr size_t kIdxBytes = 3 * static_cast<size_t>(kCandTile) * sizeof(int32_t);
  constexpr size_t kMBytes = kDynMaxGroup * 4 * sizeof(float);
  constexpr size_t kPBytes = kDynMaxGroup * kPStride * sizeof(__half);
  constexpr size_t kMainBytes = kKBytes + kVBytes + kScaleBytes + kIdxBytes + kMBytes + (kSplitK ? 2 * kPBytes : kPBytes);
  constexpr size_t kQAliasBytes = kDynMaxGroup * kDynQStride * sizeof(__half);
  constexpr size_t kOAliasBytes = kSplitK ? 0 : (kDynMaxGroup * kDynHeadDim * sizeof(float));
  return kMainBytes >= (kQAliasBytes >= kOAliasBytes ? kQAliasBytes : kOAliasBytes)
             ? kMainBytes
             : (kQAliasBytes >= kOAliasBytes ? kQAliasBytes : kOAliasBytes);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void CpAsync16DynZfill(uint32_t smem_dst, const void* gmem_src, bool valid) {
  const int src_size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_dst), "l"(gmem_src), "r"(src_size));
}
#endif

template <DsaDynamicKvMode kMode, bool kSplitK, int kCandTile = kSplitK ? kDynDecodeCandTile : kDynPrefillCandTile>
__global__ void __launch_bounds__(kDynThreads, 2) DynamicSparseAttentionDynamicKvTcKernel(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key,
    const uint8_t* __restrict__ value,
    const void* __restrict__ key_side,
    const uint8_t* __restrict__ value_side,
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
  constexpr int kPStride = kCandTile + 8;
  constexpr int kKStride = (kMode == DsaDynamicKvMode::kK8V4) ? kDynK8Stride : kDynNv4Stride;
  constexpr size_t kKBytes = static_cast<size_t>(kCandTile) * kKStride;
  constexpr size_t kVBytes = static_cast<size_t>(kCandTile) * kDynNv4Stride;
  constexpr float kProbScale = 32768.0f;
  constexpr float kProbInvScale = 1.0f / kProbScale;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  uint8_t* sK = smem_raw;
  uint8_t* sV = smem_raw + kKBytes;
  uint8_t* sKScaleRaw = sV + kVBytes;
  uint8_t* sVScale = sKScaleRaw + kCandTile * kDynScaleGroups;
  int32_t* sIdx = reinterpret_cast<int32_t*>(sVScale + kCandTile * kDynScaleGroups);
  float* sM = reinterpret_cast<float*>(sIdx + 3 * kCandTile);
  __half* sP = reinterpret_cast<__half*>(sM + kDynMaxGroup * 4);
  [[maybe_unused]] __half* sPResidual = sP + kDynMaxGroup * kPStride;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int r0 = lane >> 2;
  const int t = lane & 3;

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
  const int32_t* row_indices = selected_indices + static_cast<int64_t>(row) * max_selected;

  const int64_t kv_head_slots = (static_cast<int64_t>(batch) * kv_num_heads + kv_head) * capacity;
  const uint8_t* key_base =
      key + kv_head_slots * (kMode == DsaDynamicKvMode::kK8V4 ? kDynHeadDim : (kDynHeadDim / 2));
  const uint8_t* value_base = value + kv_head_slots * (kDynHeadDim / 2);
  const __half* key_side_fp16_base = reinterpret_cast<const __half*>(key_side) + kv_head_slots;
  const uint8_t* key_side_nv4_base = reinterpret_cast<const uint8_t*>(key_side) + kv_head_slots * kDynScaleGroups;
  const uint8_t* value_side_base = value_side + kv_head_slots * kDynScaleGroups;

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

  // Stage Q into sQ (aliased at smem_raw) with normalized Hadamard rotation applied once per head.
  __shared__ float sQInvScale[kDynMaxGroup];
  __half* sQ = reinterpret_cast<__half*>(smem_raw);
  const int64_t q_group_base = (static_cast<int64_t>(row) * num_heads + kv_head * group) * kDynHeadDim;
  for (int h = warp; h < kDynMaxGroup; h += 4) {
    if (h < group) {
      float qv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        qv[r] = LoadAsFloat(query, q_group_base + static_cast<int64_t>(h) * kDynHeadDim + lane + 32 * r, query_fp16);
      }
      KvNormalizedHadamardWarp<kDynHeadDim>(qv, lane);
      float amax = 0.0f;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        amax = fmaxf(amax, fabsf(qv[r]));
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      // Normalize every finite nonzero row into [kDynQFp16Bound / 2, kDynQFp16Bound): large rows would overflow FP16
      // and small rows would flush to zero. The lower clamp keeps both the scale and its inverse normal in FP32.
      int exponent = 0;
      if (amax > 0.0f && amax <= FLT_MAX) {
        frexpf(amax / kDynQFp16Bound, &exponent);  // amax * 2^-exponent < kDynQFp16Bound
        exponent = max(exponent, -126);
      }
      const float q_scale = ldexpf(1.0f, -exponent);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        sQ[h * kDynQStride + lane + 32 * r] = __float2half_rn(qv[r] * q_scale);
      }
      if (lane == 0) sQInvScale[h] = ldexpf(1.0f, exponent);
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        sQ[h * kDynQStride + lane + 32 * r] = __float2half_rn(0.0f);
      }
      if (lane == 0) sQInvScale[h] = 1.0f;
    }
  }
  __syncthreads();
  const float q_inv_scale0 = sQInvScale[r0];
  const float q_inv_scale1 = sQInvScale[r0 + 8];

  uint32_t qf[16][4];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    dsa_prefill::LdmatrixX4(qf[k], sQ + (lane & 15) * kDynQStride + k * 16 + (lane >> 4) * 8);
  }
  __syncthreads();

  auto resolve_index = [&](int raw) -> int {
    return (raw >= 0 && raw < total && raw <= query_position && raw < capacity) ? raw : -1;
  };

  const int first_candidate = tile_begin * kCandTile;
  const int init_tile = tid / kCandTile;
  const int init_col = tid % kCandTile;
  if (init_tile < 2 && init_tile < tiles) {
    const int candidate = first_candidate + init_tile * kCandTile + init_col;
    sIdx[init_tile * kCandTile + init_col] = candidate < count ? resolve_index(row_indices[candidate]) : -1;
  }
  __syncthreads();

  const uint32_t k_smem_base = dsa_prefill::SmemAddr(sK);
  const uint32_t v_smem_base = dsa_prefill::SmemAddr(sV);
  const uint32_t ks_smem_base = dsa_prefill::SmemAddr(sKScaleRaw);
  const uint32_t vs_smem_base = dsa_prefill::SmemAddr(sVScale);

  auto issue_k = [&](int idx_buf) {
    if constexpr (kMode == DsaDynamicKvMode::kK8V4) {
      constexpr int kSteps = (kCandTile * 16) / kDynThreads;
#pragma unroll
      for (int step = 0; step < kSteps; ++step) {
        const int i = tid + step * kDynThreads;
        const int cand = i >> 4;
        const int chunk = i & 15;
        const int phys = sIdx[idx_buf * kCandTile + cand];
        const bool valid = phys >= 0;
        const int row_idx = valid ? phys : 0;
        CpAsync16DynZfill(k_smem_base + static_cast<uint32_t>(cand * kKStride + chunk * 16),
                          key_base + static_cast<int64_t>(row_idx) * kDynHeadDim + chunk * 16, valid);
      }
      if (tid < kCandTile) {
        const int phys = sIdx[idx_buf * kCandTile + tid];
        reinterpret_cast<float*>(sKScaleRaw)[tid] = phys >= 0 ? __half2float(key_side_fp16_base[phys]) : 0.0f;
      }
    } else {
      constexpr int kSteps = (kCandTile * 8) / kDynThreads;
#pragma unroll
      for (int step = 0; step < kSteps; ++step) {
        const int i = tid + step * kDynThreads;
        const int cand = i >> 3;
        const int chunk = i & 7;
        const int phys = sIdx[idx_buf * kCandTile + cand];
        const bool valid = phys >= 0;
        const int row_idx = valid ? phys : 0;
        CpAsync16DynZfill(k_smem_base + static_cast<uint32_t>(cand * kKStride + chunk * 16),
                          key_base + static_cast<int64_t>(row_idx) * (kDynHeadDim / 2) + chunk * 16, valid);
      }
      if (tid < kCandTile) {
        const int phys = sIdx[idx_buf * kCandTile + tid];
        const bool valid = phys >= 0;
        const int row_idx = valid ? phys : 0;
        CpAsync16DynZfill(ks_smem_base + static_cast<uint32_t>(tid * kDynScaleGroups),
                          key_side_nv4_base + static_cast<int64_t>(row_idx) * kDynScaleGroups, valid);
      }
    }
  };

  auto issue_v = [&](int idx_buf) {
    constexpr int kSteps = (kCandTile * 8) / kDynThreads;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int i = tid + step * kDynThreads;
      const int cand = i >> 3;
      const int chunk = i & 7;
      const int phys = sIdx[idx_buf * kCandTile + cand];
      const bool valid = phys >= 0;
      const int row_idx = valid ? phys : 0;
      CpAsync16DynZfill(v_smem_base + static_cast<uint32_t>(cand * kDynNv4Stride + chunk * 16),
                        value_base + static_cast<int64_t>(row_idx) * (kDynHeadDim / 2) + chunk * 16, valid);
    }
    if (tid < kCandTile) {
      const int phys = sIdx[idx_buf * kCandTile + tid];
      const bool valid = phys >= 0;
      const int row_idx = valid ? phys : 0;
      CpAsync16DynZfill(vs_smem_base + static_cast<uint32_t>(tid * kDynScaleGroups),
                        value_side_base + static_cast<int64_t>(row_idx) * kDynScaleGroups, valid);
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

  constexpr int kSubTiles = kCandTile / 32;  // 1 for 32, 2 for 64

  for (int tile = 0; tile < tiles; ++tile) {
    dsa_prefill::CpAsyncWait<0>();
    __syncthreads();

    issue_v(idx_cur);
    dsa_prefill::CpAsyncCommit();

    int raw_next2 = -1;
    const bool stage_next2 = (tile + 2 < tiles) && tid < kCandTile;
    if (stage_next2) {
      const int candidate = first_candidate + (tile + 2) * kCandTile + tid;
      raw_next2 = candidate < count ? row_indices[candidate] : -1;
    }

    // Q * K^T: each warp handles kSubTiles * 8 candidates ([warp*8*kSubTiles .. +8*kSubTiles-1]).
    float acc_s[kSubTiles][4];
#pragma unroll
    for (int st = 0; st < kSubTiles; ++st) {
      acc_s[st][0] = acc_s[st][1] = acc_s[st][2] = acc_s[st][3] = 0.0f;
      const int k_cand = warp * (8 * kSubTiles) + st * 8 + r0;
      const uint8_t* k_row = sK + k_cand * kKStride;
      if constexpr (kMode == DsaDynamicKvMode::kK8V4) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const uint16_t raw0 = *reinterpret_cast<const uint16_t*>(k_row + k * 16 + 2 * t);
          const uint16_t raw1 = *reinterpret_cast<const uint16_t*>(k_row + k * 16 + 2 * t + 8);
          const uint32_t b0 = Half2ToBits(Fp8x2ToHalf2(raw0));
          const uint32_t b1 = Half2ToBits(Fp8x2ToHalf2(raw1));
          dsa_prefill::MmaFp16(acc_s[st], qf[k], b0, b1);
        }
      } else {
        // Preload all 16 FP8 scales for this candidate row in a single 16B load and unpack pairs via Fp8x2ToHalf2.
        const uint4 ks_vec = *reinterpret_cast<const uint4*>(sKScaleRaw + k_cand * kDynScaleGroups);
        const uint32_t ks_words[4] = {ks_vec.x, ks_vec.y, ks_vec.z, ks_vec.w};
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          const uint32_t w = ks_words[g4];
          const __half2 sc01 = Fp8x2ToHalf2(static_cast<uint16_t>(w & 0xFFFFu));
          const __half2 sc23 = Fp8x2ToHalf2(static_cast<uint16_t>(w >> 16));
          const __half2 sc_arr[4] = {
              __low2half2(sc01), __high2half2(sc01), __low2half2(sc23), __high2half2(sc23)};
#pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
            const int k = g4 * 4 + sub;
            const __half2 h0 = __hmul2(Fp4ByteToHalf2(k_row[k * 8 + t]), sc_arr[sub]);
            const __half2 h1 = __hmul2(Fp4ByteToHalf2(k_row[k * 8 + 4 + t]), sc_arr[sub]);
            dsa_prefill::MmaFp16(acc_s[st], qf[k], Half2ToBits(h0), Half2ToBits(h1));
          }
        }
      }
    }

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
      float sc0 = scale;
      float sc1 = scale;
      if constexpr (kMode == DsaDynamicKvMode::kK8V4) {
        const float* ks_f = reinterpret_cast<const float*>(sKScaleRaw);
        sc0 *= ks_f[cb];
        sc1 *= ks_f[cb + 1];
      }
      // Combine one growing and one shrinking factor first; applying either alone can overflow or underflow. When
      // both move the same way, each intermediate lies between acc and the final score.
      const auto restore_score = [](float acc, float q_inv, float sc) {
        return (q_inv < 1.0f) == (fabsf(sc) < 1.0f) ? (acc * q_inv) * sc : acc * (q_inv * sc);
      };
      s0[st * 2] = va[st * 2] ? restore_score(acc_s[st][0], q_inv_scale0, sc0) : -FLT_MAX;
      s0[st * 2 + 1] = va[st * 2 + 1] ? restore_score(acc_s[st][1], q_inv_scale0, sc1) : -FLT_MAX;
      s1[st * 2] = va[st * 2] ? restore_score(acc_s[st][2], q_inv_scale1, sc0) : -FLT_MAX;
      s1[st * 2 + 1] = va[st * 2 + 1] ? restore_score(acc_s[st][3], q_inv_scale1, sc1) : -FLT_MAX;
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
    __syncthreads();

    const float4 mx0 = *reinterpret_cast<const float4*>(sM + r0 * 4);
    const float4 mx1 = *reinterpret_cast<const float4*>(sM + (r0 + 8) * 4);
    const float new_max0 = fmaxf(run_max0, fmaxf(fmaxf(mx0.x, mx0.y), fmaxf(mx0.z, mx0.w)));
    const float new_max1 = fmaxf(run_max1, fmaxf(fmaxf(mx1.x, mx1.y), fmaxf(mx1.z, mx1.w)));
    const float alpha0 = run_max0 == -FLT_MAX ? 0.0f : DynFastExp2((run_max0 - new_max0) * kDynLog2e);
    const float alpha1 = run_max1 == -FLT_MAX ? 0.0f : DynFastExp2((run_max1 - new_max1) * kDynLog2e);
    float tile_sum0 = 0.0f;
    float tile_sum1 = 0.0f;
#pragma unroll
    for (int st = 0; st < kSubTiles; ++st) {
      const int cb = cbase + st * 8;
      const float p00 = va[st * 2] ? DynFastExp2((s0[st * 2] - new_max0) * kDynLog2e) : 0.0f;
      const float p01 = va[st * 2 + 1] ? DynFastExp2((s0[st * 2 + 1] - new_max0) * kDynLog2e) : 0.0f;
      const float p10 = va[st * 2] ? DynFastExp2((s1[st * 2] - new_max1) * kDynLog2e) : 0.0f;
      const float p11 = va[st * 2 + 1] ? DynFastExp2((s1[st * 2 + 1] - new_max1) * kDynLog2e) : 0.0f;
      tile_sum0 += p00 + p01;
      tile_sum1 += p10 + p11;

      const float x00 = p00 * kProbScale;
      const float x01 = p01 * kProbScale;
      const float x10 = p10 * kProbScale;
      const float x11 = p11 * kProbScale;
      const __half2 h00 = __floats2half2_rn(x00, x01);
      const __half2 h10 = __floats2half2_rn(x10, x11);
      *reinterpret_cast<__half2*>(sP + r0 * kPStride + cb) = h00;
      *reinterpret_cast<__half2*>(sP + (r0 + 8) * kPStride + cb) = h10;
      if constexpr (kSplitK) {
        const float2 f00 = __half22float2(h00);
        const float2 f10 = __half22float2(h10);
        *reinterpret_cast<__half2*>(sPResidual + r0 * kPStride + cb) =
            __floats2half2_rn(x00 - f00.x, x01 - f00.y);
        *reinterpret_cast<__half2*>(sPResidual + (r0 + 8) * kPStride + cb) =
            __floats2half2_rn(x10 - f10.x, x11 - f10.y);
      }
    }
    run_sum0 = run_sum0 * alpha0 + tile_sum0;
    run_sum1 = run_sum1 * alpha1 + tile_sum1;
    run_max0 = new_max0;
    run_max1 = new_max1;

    // Wait for V[tile] copy, then overlap K[tile + 1] copy with P * V MMA.
    dsa_prefill::CpAsyncWait<0>();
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

    // P * V: V is NVFP4 G16; load all 4 group scales for this warp per candidate in one uint32_t load.
    const int sh_nib = (r0 & 1) * 4;
#pragma unroll
    for (int kk = 0; kk < kCandTile / 16; ++kk) {
      uint32_t a[4];
      dsa_prefill::LdmatrixX4(a, sP + (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8);
      uint32_t a_residual[4] = {0, 0, 0, 0};
      if constexpr (kSplitK) {
        dsa_prefill::LdmatrixX4(a_residual, sPResidual + (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8);
      }
      const int c0 = kk * 16 + 2 * t;
      const int c1 = c0 + 1;
      const int c2 = c0 + 8;
      const int c3 = c0 + 9;
      const uint8_t* vr0 = sV + c0 * kDynNv4Stride;
      const uint8_t* vr1 = sV + c1 * kDynNv4Stride;
      const uint8_t* vr2 = sV + c2 * kDynNv4Stride;
      const uint8_t* vr3 = sV + c3 * kDynNv4Stride;

      const uint32_t vs0 = *reinterpret_cast<const uint32_t*>(sVScale + c0 * kDynScaleGroups + warp * 4);
      const uint32_t vs1 = *reinterpret_cast<const uint32_t*>(sVScale + c1 * kDynScaleGroups + warp * 4);
      const uint32_t vs2 = *reinterpret_cast<const uint32_t*>(sVScale + c2 * kDynScaleGroups + warp * 4);
      const uint32_t vs3 = *reinterpret_cast<const uint32_t*>(sVScale + c3 * kDynScaleGroups + warp * 4);
#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        const int g = warp * 4 + pair;
        const uint16_t sc_lo_bits = static_cast<uint16_t>(((vs0 >> (pair * 8)) & 0xFFu) |
                                                          (((vs1 >> (pair * 8)) & 0xFFu) << 8));
        const uint16_t sc_hi_bits = static_cast<uint16_t>(((vs2 >> (pair * 8)) & 0xFFu) |
                                                          (((vs3 >> (pair * 8)) & 0xFFu) << 8));
        const __half2 sc_lo = Fp8x2ToHalf2(sc_lo_bits);
        const __half2 sc_hi = Fp8x2ToHalf2(sc_hi_bits);
        const int byte0 = g * 8 + (r0 >> 1);
        const int byte1 = byte0 + 4;
        const uint32_t b0 = Half2ToBits(__hmul2(
            Fp4TwoNibblesToHalf2((vr0[byte0] >> sh_nib) & 0xFu, (vr1[byte0] >> sh_nib) & 0xFu), sc_lo));
        const uint32_t b1 = Half2ToBits(__hmul2(
            Fp4TwoNibblesToHalf2((vr2[byte0] >> sh_nib) & 0xFu, (vr3[byte0] >> sh_nib) & 0xFu), sc_hi));
        const uint32_t b2 = Half2ToBits(__hmul2(
            Fp4TwoNibblesToHalf2((vr0[byte1] >> sh_nib) & 0xFu, (vr1[byte1] >> sh_nib) & 0xFu), sc_lo));
        const uint32_t b3 = Half2ToBits(__hmul2(
            Fp4TwoNibblesToHalf2((vr2[byte1] >> sh_nib) & 0xFu, (vr3[byte1] >> sh_nib) & 0xFu), sc_hi));
        dsa_prefill::MmaFp16(acc_o[pair * 2], a, b0, b1);
        dsa_prefill::MmaFp16(acc_o[pair * 2 + 1], a, b2, b3);
        if constexpr (kSplitK) {
          dsa_prefill::MmaFp16(acc_o[pair * 2], a_residual, b0, b1);
          dsa_prefill::MmaFp16(acc_o[pair * 2 + 1], a_residual, b2, b3);
        }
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
        const float2 v = make_float2(acc_o[n][0] * kProbInvScale, acc_o[n][1] * kProbInvScale);
        *reinterpret_cast<float2*>(partial_output + static_cast<int64_t>(partial_block0) * kDynHeadDim + dim) = v;
      }
      if (r0 + 8 < group) {
        const float2 v = make_float2(acc_o[n][2] * kProbInvScale, acc_o[n][3] * kProbInvScale);
        *reinterpret_cast<float2*>(partial_output + static_cast<int64_t>(partial_block1) * kDynHeadDim + dim) = v;
      }
    }
    return;
  }

  // Prefill epilogue: normalize in rotated space -> single inverse Hadamard -> optional output_gate -> store BF16.
  const float inv0 = sum0 == 0.0f ? 0.0f : kProbInvScale / sum0;
  const float inv1 = sum1 == 0.0f ? 0.0f : kProbInvScale / sum1;
  __syncthreads();
  float* sO = reinterpret_cast<float*>(smem_raw);
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int dim = warp * 64 + n * 8 + t * 2;
    if (r0 < group) {
      sO[r0 * kDynHeadDim + dim] = acc_o[n][0] * inv0;
      sO[r0 * kDynHeadDim + dim + 1] = acc_o[n][1] * inv0;
    }
    if (r0 + 8 < group) {
      sO[(r0 + 8) * kDynHeadDim + dim] = acc_o[n][2] * inv1;
      sO[(r0 + 8) * kDynHeadDim + dim + 1] = acc_o[n][3] * inv1;
    }
  }
  __syncthreads();

  for (int h = warp; h < group; h += 4) {
    float ov[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      ov[r] = sO[h * kDynHeadDim + lane + 32 * r];
    }
    KvNormalizedHadamardWarp<kDynHeadDim>(ov, lane);
    const int64_t out_base = (static_cast<int64_t>(row) * num_heads + kv_head * group + h) * kDynHeadDim;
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

// ---- Exact FP32 reference fallback for dynamic KV formats (head_dim in {32, 64, 128, 256}) ----
// One warp handles one (query row, query head).

template <typename T, DsaDynamicKvMode kMode, int kHeadDim>
__global__ void DsaDynamicKvReferenceKernel(
    const T* __restrict__ query,
    const uint8_t* __restrict__ key,
    const uint8_t* __restrict__ value,
    const void* __restrict__ key_side,
    const uint8_t* __restrict__ value_side,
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
  if (row >= total_rows) {
    return;
  }
  const int batch = row / sequence_length;
  const int s = row - batch * sequence_length;
  const int lane = threadIdx.x & 31;
  constexpr int R = kHeadDim / 32;
  const int64_t out_base = q_block * kHeadDim;

  if (row >= dsa_prefill::ActiveRows(active_rows, total_rows)) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      output[out_base + lane + 32 * r] = StoreFromFloat<T>(0.0f);
    }
    return;
  }

  const int64_t total_length = static_cast<int64_t>(seqlens_k[batch]) + 1;
  if (total_length < sequence_length || total_length > capacity) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      output[out_base + lane + 32 * r] = StoreFromFloat<T>(0.0f);
    }
    return;
  }
  const int query_position = static_cast<int>(total_length) - sequence_length + s;
  const int count = max(0, min(selected_counts[row], max_selected));
  const int32_t* row_indices = selected_indices + static_cast<int64_t>(row) * max_selected;
  const int kv_head = head / (num_heads / kv_num_heads);
  const int64_t kv_head_slots = (static_cast<int64_t>(batch) * kv_num_heads + kv_head) * capacity;

  float qv[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    qv[r] = LoadAsFloat(query, out_base + lane + 32 * r, query_fp16);
  }
  KvNormalizedHadamardWarp<kHeadDim>(qv, lane);

  // A head_sink logit, or the zero-valued logit smooth softmax adds without one, joins the denominator only.
  const bool has_sink = head_sink != nullptr || smooth_softmax;
  float max_logit = head_sink != nullptr ? LoadAsFloat(head_sink, head, false) : (smooth_softmax ? 0.0f : -FLT_MAX);
  float denom = has_sink ? 1.0f : 0.0f;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.0f;

  constexpr int kGroups = kHeadDim / 16;
  const __half* ks_fp16 = reinterpret_cast<const __half*>(key_side) + kv_head_slots;
  const uint8_t* ks_nv4 = reinterpret_cast<const uint8_t*>(key_side) + kv_head_slots * kGroups;
  const uint8_t* vs_nv4 = value_side + kv_head_slots * kGroups;
  const uint8_t* k_base = key + kv_head_slots * (kMode == DsaDynamicKvMode::kK8V4 ? kHeadDim : (kHeadDim / 2));
  const uint8_t* v_base = value + kv_head_slots * (kHeadDim / 2);

  for (int i = 0; i < count; ++i) {
    const int idx = row_indices[i];
    if (idx < 0 || idx >= total_length || idx > query_position || idx >= capacity) continue;
    float dot = 0.0f;
    if constexpr (kMode == DsaDynamicKvMode::kK8V4) {
      // Dequantize each key before the query multiply: the raw FP8 code (up to 448) times a wide BF16 query can
      // overflow even when the scaled product is finite.
      const float k_sc = __half2float(ks_fp16[idx]);
      const uint8_t* kr = k_base + static_cast<int64_t>(idx) * kHeadDim;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        dot += qv[r] * (KvDecodeFp8E4M3(kr[d]) * k_sc);
      }
    } else {
      const uint8_t* kr = k_base + static_cast<int64_t>(idx) * (kHeadDim / 2);
      const uint8_t* ksr = ks_nv4 + static_cast<int64_t>(idx) * kGroups;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        const uint8_t b = kr[d >> 1];
        const uint8_t nib = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
        dot += qv[r] * (KvDecodeFp4E2M1(nib) * KvDecodeFp8E4M3(ksr[d >> 4]));
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, offset);
    }
    const float logit = dot * scale;
    const float new_max = fmaxf(max_logit, logit);
    const float alpha = max_logit == -FLT_MAX ? 0.0f : expf(max_logit - new_max);
    const float prob = expf(logit - new_max);
    denom = denom * alpha + prob;
    max_logit = new_max;

    const uint8_t* vr = v_base + static_cast<int64_t>(idx) * (kHeadDim / 2);
    const uint8_t* vsr = vs_nv4 + static_cast<int64_t>(idx) * kGroups;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int d = lane + 32 * r;
      const uint8_t b = vr[d >> 1];
      const uint8_t nib = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
      const float vv = KvDecodeFp4E2M1(nib) * KvDecodeFp8E4M3(vsr[d >> 4]);
      acc[r] = acc[r] * alpha + prob * vv;
    }
  }

  const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] *= inv;
  KvNormalizedHadamardWarp<kHeadDim>(acc, lane);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float val = acc[r];
    if (output_gate != nullptr) {
      val *= dsa_prefill::SigmoidGate(LoadAsFloat(output_gate, out_base + lane + 32 * r, false));
    }
    output[out_base + lane + 32 * r] = StoreFromFloat<T>(val);
  }
}

}  // namespace dsa_dynamic_kv
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
