// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// SM89+/SM120 W4A8 INT8-MMA prefill GEMM operating directly on SM80 fpA_intB-prepacked
// symmetric INT4 block-32 weights (ColumnMajorInterleaved, TileSizeK=64, Interleave=4).
//
// On RTX 5090 (SM 12.0), FP16 MMA with FP32 accumulation is hardware-capped at ~209 TFLOPs,
// whereas INT8 MMA (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) runs at 838 TOPS (4x).
// Each K=32 group maps cleanly onto one m16n8k32 MMA: activations are dynamically quantized
// per-row per-32-element group to symmetric INT8, SM80-interleaved INT4 weights are unpacked
// directly to signed INT8 in registers via 2 prmt + 2 integer ops, and the exact INT32 inner
// dot product is scaled by (s_a * s_w) and accumulated in FP32.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onnxruntime::llm::kernels::fpA_intB_gemv {
namespace w4a8_prefill {

constexpr int kGroupSize = 32;

constexpr int kGroup32 = 32;
constexpr int kPerRowMaxK = 8192;

inline size_t Align256(size_t x) {
  return (x + 255) & ~size_t{255};
}

inline size_t GetWorkspaceBytes(int m, int k) {
  const size_t qa_bytes = Align256(static_cast<size_t>(m) * static_cast<size_t>(k));
  const size_t sa_elems = (k > kPerRowMaxK)
                              ? static_cast<size_t>(m) * static_cast<size_t>(k / kGroup32)
                              : static_cast<size_t>(m);
  const size_t sa_bytes = Align256(sa_elems * sizeof(float));
  return qa_bytes + sa_bytes;
}

#if defined(__CUDACC__)

// Dynamic per-row per-group-32 symmetric INT8 quantization of FP16 activations A[M, K].
// Used for large-K projections (e.g. post-SwiGLU down_proj K=17408) where per-channel activation
// outliers benefit from tight group-32 dynamic range.
__global__ void __launch_bounds__(128)
    QuantizeFp16ToInt8Group32Kernel(const half* __restrict__ a,
                                    int8_t* __restrict__ q_a,
                                    float* __restrict__ s_a,
                                    int m,
                                    int k) {
  const int row = blockIdx.y;
  if (row >= m) return;
  const int g = blockIdx.x * 32 + (threadIdx.x >> 2);
  const int num_groups = k >> 5;
  if (g >= num_groups) return;
  const int sub = threadIdx.x & 3;
  const int col = (g << 5) + (sub << 3);

  const uint4 raw = *reinterpret_cast<const uint4*>(a + static_cast<int64_t>(row) * k + col);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));

  float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  const float scale = amax * (1.0f / 127.0f);
  const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

  auto quant8 = [&](float v) -> uint32_t {
    int q = __float2int_rn(v * inv_scale);
    q = max(-127, min(127, q));
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
  };

  const uint32_t p0 = quant8(f0.x) | (quant8(f0.y) << 8) | (quant8(f1.x) << 16) | (quant8(f1.y) << 24);
  const uint32_t p1 = quant8(f2.x) | (quant8(f2.y) << 8) | (quant8(f3.x) << 16) | (quant8(f3.y) << 24);

  *reinterpret_cast<uint2*>(q_a + static_cast<int64_t>(row) * k + col) = make_uint2(p0, p1);
  if (sub == 0) {
    s_a[static_cast<int64_t>(row) * num_groups + g] = scale;
  }
}

// Dynamic per-row symmetric INT8 quantization of FP16 activations A[M, K].
// One 256-thread block per row: pass 1 computes row absmax, pass 2 writes coalesced int8 + s_a[row].
__global__ void __launch_bounds__(256)
    QuantizeFp16ToInt8PerRowKernel(const half* __restrict__ a,
                                   int8_t* __restrict__ q_a,
                                   float* __restrict__ s_a,
                                   int m,
                                   int k) {
  const int row = blockIdx.x;
  if (row >= m) return;
  const int tid = threadIdx.x;
  const int vec_k = k >> 3;
  const uint4* a_row = reinterpret_cast<const uint4*>(a + static_cast<int64_t>(row) * k);
  uint2* q_row = reinterpret_cast<uint2*>(q_a + static_cast<int64_t>(row) * k);

  float amax = 0.0f;
  for (int i = tid; i < vec_k; i += 256) {
    const uint4 raw = a_row[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  }

  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float smem_max[8];
  if ((tid & 31) == 0) smem_max[tid >> 5] = amax;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? smem_max[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    if (tid == 0) {
      smem_max[0] = v;
      s_a[row] = v * (1.0f / 127.0f);
    }
  }
  __syncthreads();

  const float row_amax = smem_max[0];
  const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

  auto quant8 = [&](float v) -> uint32_t {
    int q = __float2int_rn(v * inv_scale);
    q = max(-127, min(127, q));
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
  };

  for (int i = tid; i < vec_k; i += 256) {
    const uint4 raw = a_row[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
    const uint32_t p0 = quant8(f0.x) | (quant8(f0.y) << 8) | (quant8(f1.x) << 16) | (quant8(f1.y) << 24);
    const uint32_t p1 = quant8(f2.x) | (quant8(f2.y) << 8) | (quant8(f3.x) << 16) | (quant8(f3.y) << 24);
    q_row[i] = make_uint2(p0, p1);
  }
}

__device__ __forceinline__ void CpAsync16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
  if (pred) {
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
  } else {
    *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
  }
#endif
}

__device__ __forceinline__ void CpAsync8(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 8 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
  if (pred) {
    *reinterpret_cast<uint2*>(smem_ptr) = *reinterpret_cast<const uint2*>(gmem_ptr);
  } else {
    *reinterpret_cast<uint2*>(smem_ptr) = make_uint2(0, 0);
  }
#endif
}

__device__ __forceinline__ void CpAsyncCommit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int kPending>
__device__ __forceinline__ void CpAsyncWait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
#endif
}

__device__ __forceinline__ void LdMatrixX4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                           const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
               : "r"(smem_addr));
#else
  a0 = a1 = a2 = a3 = 0;
#endif
}

__device__ __forceinline__ void MmaM16N8K32S8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                              uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(0), "r"(0), "r"(0), "r"(0));
#else
  d0 = d1 = d2 = d3 = 0;
#endif
}

// Unpack two SM80-interleaved uint32 words (u = w[2*pair], v = w[2*pair+1]) for mma.m16n8k32 lane t in 0..3.
// shift_lo = (t >> 1) * 4 (0 for t=0,1; 4 for t=2,3).
// Produces signed int8x4 b0 (k = 4t..4t+3) and b1 (k = 16+4t..16+4t+3) with exact -8 bias removal.
__device__ __forceinline__ void UnpackSm80Int4ToS8Pair(uint32_t u, uint32_t v, int shift_lo,
                                                       uint32_t& b0, uint32_t& b1) {
  const uint32_t u0 = (u >> shift_lo) & 0x0F0F0F0Fu;
  const uint32_t v0 = (v >> shift_lo) & 0x0F0F0F0Fu;
#if defined(__CUDA_ARCH__)
  asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(b0) : "r"(u0), "r"(v0));
  asm("prmt.b32 %0, %1, %2, 0x7531;\n" : "=r"(b1) : "r"(u0), "r"(v0));
#else
  b0 = u0;
  b1 = v0;
#endif
  // Map each unsigned nibble x in [0..15] to signed int8 (x - 8) in [-8..7] with zero inter-byte borrow.
  b0 = (b0 + 0x78787878u) ^ 0x80808080u;
  b1 = (b1 + 0x78787878u) ^ 0x80808080u;
}

// BM=128, BN=128, BK=64, 256 threads (4x2 warps -> 32x64 per warp), 3-stage cp.async pipeline.
// Per-row activation scale s_a[row] is applied once in the epilogue, cutting 4 FP32 muls/MMA.
template <int kStages = 3>
__global__ void __launch_bounds__(256, 2)
    W4A8PrefillGemm128x128x64Kernel(const int8_t* __restrict__ q_a,
                                    const float* __restrict__ s_a,
                                    const uint8_t* __restrict__ weight,
                                    const half* __restrict__ scales_w,
                                    half* __restrict__ out,
                                    int m,
                                    int n,
                                    int k) {
  constexpr int kBM = 128;
  constexpr int kBN = 128;
  constexpr int kGroupM = 8;

  const int num_tiles_m = (m + kBM - 1) >> 7;
  const int num_tiles_n = n >> 7;
  const int linear_id = blockIdx.y * num_tiles_n + blockIdx.x;
  const int tiles_per_group = kGroupM * num_tiles_n;
  const int group_id = linear_id / tiles_per_group;
  const int first_tile_m = group_id * kGroupM;
  const int group_m_size = min(kGroupM, num_tiles_m - first_tile_m);
  const int in_group = linear_id - group_id * tiles_per_group;
  const int tile_m = first_tile_m + (in_group % group_m_size);
  const int tile_n = in_group / group_m_size;

  const int block_m = tile_m * kBM;
  const int block_n = tile_n * kBN;
  const int block_ir = block_n >> 2;
  const int num_k_tiles = k >> 6;

  __shared__ __align__(128) uint4 smem_A[kStages][kBM][4];
  __shared__ __align__(128) uint32_t smem_B[kStages][kBN][8];
  __shared__ __align__(16) half smem_SW[kStages][2][kBN];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 1;  // 0..3 -> 32 rows
  const int warp_n = warp_id & 1;   // 0..1 -> 64 cols

  const int group = lane >> 2;
  const int t = lane & 3;
  const int b_pair_off = (t & 1) << 1;
  const int b_shift_lo = (t >> 1) << 2;

  const int a_r0 = tid >> 2;
  const int a_c0 = tid & 3;
  const int a_r1 = (tid + 256) >> 2;
  const int a_c1 = (tid + 256) & 3;
  const bool a_valid0 = (block_m + a_r0) < m;
  const bool a_valid1 = (block_m + a_r1) < m;
  const int a_swz0 = a_c0 ^ ((a_r0 >> 1) & 3);
  const int a_swz1 = a_c1 ^ ((a_r1 >> 1) & 3);

  const int b_ir_local = tid >> 3;
  const int b_chunk_in_ir = tid & 7;
  const int b_n_local = (b_ir_local << 2) + (b_chunk_in_ir >> 1);
  const int b_g_off = (b_chunk_in_ir & 1) << 2;
  const int64_t b_row_base = static_cast<int64_t>(block_ir + b_ir_local) * (2 * static_cast<int64_t>(k)) +
                             static_cast<int64_t>(b_chunk_in_ir) * 16;

  const bool sw_loader = (tid < 32);
  const int sw_g = tid >> 4;
  const int sw_col = (tid & 15) << 3;

  auto issue_stage = [&](int tau, int st) {
    const int k_base = tau << 6;
    CpAsync16(&smem_A[st][a_r0][a_swz0],
              q_a + static_cast<int64_t>(block_m + a_r0) * k + k_base + (a_c0 << 4), a_valid0);
    CpAsync16(&smem_A[st][a_r1][a_swz1],
              q_a + static_cast<int64_t>(block_m + a_r1) * k + k_base + (a_c1 << 4), a_valid1);
    CpAsync16(&smem_B[st][b_n_local][b_g_off],
              weight + b_row_base + static_cast<int64_t>(tau) * 128, true);
    if (sw_loader) {
      CpAsync16(&smem_SW[st][sw_g][sw_col],
                scales_w + static_cast<int64_t>((tau << 1) + sw_g) * n + block_n + sw_col, true);
    }
    CpAsyncCommit();
  };

#pragma unroll
  for (int st = 0; st < kStages - 1; ++st) {
    if (st < num_k_tiles) {
      issue_stage(st, st);
    }
  }

  float f_acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      f_acc[mi][ni][0] = 0.0f;
      f_acc[mi][ni][1] = 0.0f;
      f_acc[mi][ni][2] = 0.0f;
      f_acc[mi][ni][3] = 0.0f;
    }
  }

  const int ld_row_off = lane & 15;
  const int ld_chunk_bit = lane >> 4;

  for (int tau = 0; tau < num_k_tiles; ++tau) {
    const int fetch_tau = tau + (kStages - 1);
    if (fetch_tau < num_k_tiles) {
      issue_stage(fetch_tau, fetch_tau % kStages);
      CpAsyncWait<kStages - 2>();
    } else {
      CpAsyncWait<0>();
    }
    __syncthreads();

    const int st = tau % kStages;

#pragma unroll
    for (int g = 0; g < 2; ++g) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r = warp_m * 32 + mi * 16 + ld_row_off;
        const int c = (g << 1) + ld_chunk_bit;
        LdMatrixX4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                   &smem_A[st][r][c ^ ((r >> 1) & 3)]);
      }

#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int col_base = warp_n * 64 + ni * 8;
        const uint2 uv = *reinterpret_cast<const uint2*>(&smem_B[st][col_base + group][g * 4 + b_pair_off]);
        uint32_t b0, b1;
        UnpackSm80Int4ToS8Pair(uv.x, uv.y, b_shift_lo, b0, b1);

        const float sw0 = __half2float(smem_SW[st][g][col_base + (t << 1)]);
        const float sw1 = __half2float(smem_SW[st][g][col_base + (t << 1) + 1]);

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int32_t d0, d1, d2, d3;
          MmaM16N8K32S8(d0, d1, d2, d3,
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b0, b1);
          f_acc[mi][ni][0] = __fmaf_rn(static_cast<float>(d0), sw0, f_acc[mi][ni][0]);
          f_acc[mi][ni][1] = __fmaf_rn(static_cast<float>(d1), sw1, f_acc[mi][ni][1]);
          f_acc[mi][ni][2] = __fmaf_rn(static_cast<float>(d2), sw0, f_acc[mi][ni][2]);
          f_acc[mi][ni][3] = __fmaf_rn(static_cast<float>(d3), sw1, f_acc[mi][ni][3]);
        }
      }
    }
    __syncthreads();
  }

  CpAsyncWait<0>();

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = block_m + warp_m * 32 + mi * 16 + group;
    const int r1 = r0 + 8;
    const bool v0 = r0 < m;
    const bool v1 = r1 < m;
    const float sa0 = v0 ? s_a[r0] : 0.0f;
    const float sa1 = v1 ? s_a[r1] : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c = block_n + warp_n * 64 + ni * 8 + (t << 1);
      if (v0) {
        *reinterpret_cast<half2*>(out + static_cast<int64_t>(r0) * n + c) =
            __floats2half2_rn(f_acc[mi][ni][0] * sa0, f_acc[mi][ni][1] * sa0);
      }
      if (v1) {
        *reinterpret_cast<half2*>(out + static_cast<int64_t>(r1) * n + c) =
            __floats2half2_rn(f_acc[mi][ni][2] * sa1, f_acc[mi][ni][3] * sa1);
      }
    }
  }
}

// BM=64, BN=128, BK=64, 256 threads (2x4 warps -> 32x32 per warp, 32 accum regs, zero spills).
template <int kStages = 3>
__global__ void __launch_bounds__(256, 2)
    W4A8PrefillGemm64x128x64Kernel(const int8_t* __restrict__ q_a,
                                   const float* __restrict__ s_a,
                                   const uint8_t* __restrict__ weight,
                                   const half* __restrict__ scales_w,
                                   half* __restrict__ out,
                                   int m,
                                   int n,
                                   int k) {
  constexpr int kBM = 64;
  constexpr int kBN = 128;
  constexpr int kGroupM = 8;

  const int num_tiles_m = (m + kBM - 1) >> 6;
  const int num_tiles_n = n >> 7;
  const int linear_id = blockIdx.y * num_tiles_n + blockIdx.x;
  const int tiles_per_group = kGroupM * num_tiles_n;
  const int group_id = linear_id / tiles_per_group;
  const int first_tile_m = group_id * kGroupM;
  const int group_m_size = min(kGroupM, num_tiles_m - first_tile_m);
  const int in_group = linear_id - group_id * tiles_per_group;
  const int tile_m = first_tile_m + (in_group % group_m_size);
  const int tile_n = in_group / group_m_size;

  const int block_m = tile_m * kBM;
  const int block_n = tile_n * kBN;
  const int block_ir = block_n >> 2;
  const int num_k_tiles = k >> 6;

  __shared__ __align__(128) uint4 smem_A[kStages][kBM][4];
  __shared__ __align__(128) uint32_t smem_B[kStages][kBN][8];
  __shared__ __align__(16) half smem_SW[kStages][2][kBN];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;  // 0..1 -> 32 rows
  const int warp_n = warp_id & 3;   // 0..3 -> 32 cols

  const int group = lane >> 2;
  const int t = lane & 3;
  const int b_pair_off = (t & 1) << 1;
  const int b_shift_lo = (t >> 1) << 2;

  const int a_r0 = tid >> 2;
  const int a_c0 = tid & 3;
  const bool a_valid0 = (block_m + a_r0) < m;
  const int a_swz0 = a_c0 ^ ((a_r0 >> 1) & 3);

  const int b_ir_local = tid >> 3;
  const int b_chunk_in_ir = tid & 7;
  const int b_n_local = (b_ir_local << 2) + (b_chunk_in_ir >> 1);
  const int b_g_off = (b_chunk_in_ir & 1) << 2;
  const int64_t b_row_base = static_cast<int64_t>(block_ir + b_ir_local) * (2 * static_cast<int64_t>(k)) +
                             static_cast<int64_t>(b_chunk_in_ir) * 16;

  const bool sw_loader = (tid < 32);
  const int sw_g = tid >> 4;
  const int sw_col = (tid & 15) << 3;

  auto issue_stage = [&](int tau, int st) {
    const int k_base = tau << 6;
    CpAsync16(&smem_A[st][a_r0][a_swz0],
              q_a + static_cast<int64_t>(block_m + a_r0) * k + k_base + (a_c0 << 4), a_valid0);
    CpAsync16(&smem_B[st][b_n_local][b_g_off],
              weight + b_row_base + static_cast<int64_t>(tau) * 128, true);
    if (sw_loader) {
      CpAsync16(&smem_SW[st][sw_g][sw_col],
                scales_w + static_cast<int64_t>((tau << 1) + sw_g) * n + block_n + sw_col, true);
    }
    CpAsyncCommit();
  };

#pragma unroll
  for (int st = 0; st < kStages - 1; ++st) {
    if (st < num_k_tiles) {
      issue_stage(st, st);
    }
  }

  float f_acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      f_acc[mi][ni][0] = 0.0f;
      f_acc[mi][ni][1] = 0.0f;
      f_acc[mi][ni][2] = 0.0f;
      f_acc[mi][ni][3] = 0.0f;
    }
  }

  const int ld_row_off = lane & 15;
  const int ld_chunk_bit = lane >> 4;

  for (int tau = 0; tau < num_k_tiles; ++tau) {
    const int fetch_tau = tau + (kStages - 1);
    if (fetch_tau < num_k_tiles) {
      issue_stage(fetch_tau, fetch_tau % kStages);
      CpAsyncWait<kStages - 2>();
    } else {
      CpAsyncWait<0>();
    }
    __syncthreads();

    const int st = tau % kStages;

#pragma unroll
    for (int g = 0; g < 2; ++g) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r = warp_m * 32 + mi * 16 + ld_row_off;
        const int c = (g << 1) + ld_chunk_bit;
        LdMatrixX4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                   &smem_A[st][r][c ^ ((r >> 1) & 3)]);
      }

#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col_base = warp_n * 32 + ni * 8;
        const uint2 uv = *reinterpret_cast<const uint2*>(&smem_B[st][col_base + group][g * 4 + b_pair_off]);
        uint32_t b0, b1;
        UnpackSm80Int4ToS8Pair(uv.x, uv.y, b_shift_lo, b0, b1);

        const float sw0 = __half2float(smem_SW[st][g][col_base + (t << 1)]);
        const float sw1 = __half2float(smem_SW[st][g][col_base + (t << 1) + 1]);

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int32_t d0, d1, d2, d3;
          MmaM16N8K32S8(d0, d1, d2, d3,
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b0, b1);
          f_acc[mi][ni][0] = __fmaf_rn(static_cast<float>(d0), sw0, f_acc[mi][ni][0]);
          f_acc[mi][ni][1] = __fmaf_rn(static_cast<float>(d1), sw1, f_acc[mi][ni][1]);
          f_acc[mi][ni][2] = __fmaf_rn(static_cast<float>(d2), sw0, f_acc[mi][ni][2]);
          f_acc[mi][ni][3] = __fmaf_rn(static_cast<float>(d3), sw1, f_acc[mi][ni][3]);
        }
      }
    }
    __syncthreads();
  }

  CpAsyncWait<0>();

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = block_m + warp_m * 32 + mi * 16 + group;
    const int r1 = r0 + 8;
    const bool v0 = r0 < m;
    const bool v1 = r1 < m;
    const float sa0 = v0 ? s_a[r0] : 0.0f;
    const float sa1 = v1 ? s_a[r1] : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c = block_n + warp_n * 32 + ni * 8 + (t << 1);
      if (v0) {
        *reinterpret_cast<half2*>(out + static_cast<int64_t>(r0) * n + c) =
            __floats2half2_rn(f_acc[mi][ni][0] * sa0, f_acc[mi][ni][1] * sa0);
      }
      if (v1) {
        *reinterpret_cast<half2*>(out + static_cast<int64_t>(r1) * n + c) =
            __floats2half2_rn(f_acc[mi][ni][2] * sa1, f_acc[mi][ni][3] * sa1);
      }
    }
  }
}

// BM=64, BN=128, BK=64, 256 threads (2x4 warps -> 32x32 per warp, 32 accum regs, zero spills).
// Group-32 activation scale variant for large-K post-SwiGLU projections (K > 8192).
template <int kStages = 3>
__global__ void __launch_bounds__(256, 2)
    W4A8PrefillGemm64x128x64Group32Kernel(const int8_t* __restrict__ q_a,
                                          const float* __restrict__ s_a,
                                          const uint8_t* __restrict__ weight,
                                          const half* __restrict__ scales_w,
                                          half* __restrict__ out,
                                          int m,
                                          int n,
                                          int k) {
  constexpr int kBM = 64;
  constexpr int kBN = 128;
  constexpr int kGroupM = 8;

  const int num_tiles_m = (m + kBM - 1) >> 6;
  const int num_tiles_n = n >> 7;
  const int linear_id = blockIdx.y * num_tiles_n + blockIdx.x;
  const int tiles_per_group = kGroupM * num_tiles_n;
  const int group_id = linear_id / tiles_per_group;
  const int first_tile_m = group_id * kGroupM;
  const int group_m_size = min(kGroupM, num_tiles_m - first_tile_m);
  const int in_group = linear_id - group_id * tiles_per_group;
  const int tile_m = first_tile_m + (in_group % group_m_size);
  const int tile_n = in_group / group_m_size;

  const int block_m = tile_m * kBM;
  const int block_n = tile_n * kBN;
  const int block_ir = block_n >> 2;
  const int num_groups_k = k >> 5;
  const int num_k_tiles = k >> 6;

  __shared__ __align__(128) uint4 smem_A[kStages][kBM][4];
  __shared__ __align__(128) uint32_t smem_B[kStages][kBN][8];
  __shared__ __align__(16) float smem_SA[kStages][kBM][2];
  __shared__ __align__(16) half smem_SW[kStages][2][kBN];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;
  const int warp_n = warp_id & 3;

  const int group = lane >> 2;
  const int t = lane & 3;
  const int b_pair_off = (t & 1) << 1;
  const int b_shift_lo = (t >> 1) << 2;

  const int a_r0 = tid >> 2;
  const int a_c0 = tid & 3;
  const bool a_valid0 = (block_m + a_r0) < m;
  const int a_swz0 = a_c0 ^ ((a_r0 >> 1) & 3);

  const int b_ir_local = tid >> 3;
  const int b_chunk_in_ir = tid & 7;
  const int b_n_local = (b_ir_local << 2) + (b_chunk_in_ir >> 1);
  const int b_g_off = (b_chunk_in_ir & 1) << 2;
  const int64_t b_row_base = static_cast<int64_t>(block_ir + b_ir_local) * (2 * static_cast<int64_t>(k)) +
                             static_cast<int64_t>(b_chunk_in_ir) * 16;

  const bool sa_loader = (tid < kBM);
  const bool sa_valid = sa_loader && ((block_m + tid) < m);
  const bool sw_loader = (tid < 32);
  const int sw_g = tid >> 4;
  const int sw_col = (tid & 15) << 3;

  auto issue_stage = [&](int tau, int st) {
    const int k_base = tau << 6;
    CpAsync16(&smem_A[st][a_r0][a_swz0],
              q_a + static_cast<int64_t>(block_m + a_r0) * k + k_base + (a_c0 << 4), a_valid0);
    CpAsync16(&smem_B[st][b_n_local][b_g_off],
              weight + b_row_base + static_cast<int64_t>(tau) * 128, true);
    if (sa_loader) {
      CpAsync8(&smem_SA[st][tid][0],
               s_a + static_cast<int64_t>(block_m + tid) * num_groups_k + (tau << 1), sa_valid);
    }
    if (sw_loader) {
      CpAsync16(&smem_SW[st][sw_g][sw_col],
                scales_w + static_cast<int64_t>((tau << 1) + sw_g) * n + block_n + sw_col, true);
    }
    CpAsyncCommit();
  };

#pragma unroll
  for (int st = 0; st < kStages - 1; ++st) {
    if (st < num_k_tiles) issue_stage(st, st);
  }

  float f_acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      f_acc[mi][ni][0] = f_acc[mi][ni][1] = f_acc[mi][ni][2] = f_acc[mi][ni][3] = 0.0f;
    }
  }

  const int ld_row_off = lane & 15;
  const int ld_chunk_bit = lane >> 4;

  for (int tau = 0; tau < num_k_tiles; ++tau) {
    const int fetch_tau = tau + (kStages - 1);
    if (fetch_tau < num_k_tiles) {
      issue_stage(fetch_tau, fetch_tau % kStages);
      CpAsyncWait<kStages - 2>();
    } else {
      CpAsyncWait<0>();
    }
    __syncthreads();

    const int st = tau % kStages;

#pragma unroll
    for (int g = 0; g < 2; ++g) {
      uint32_t a_frag[2][4];
      float sa0[2], sa1[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int row_base = warp_m * 32 + mi * 16;
        const int r = row_base + ld_row_off;
        const int c = (g << 1) + ld_chunk_bit;
        LdMatrixX4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                   &smem_A[st][r][c ^ ((r >> 1) & 3)]);
        sa0[mi] = smem_SA[st][row_base + group][g];
        sa1[mi] = smem_SA[st][row_base + group + 8][g];
      }

#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col_base = warp_n * 32 + ni * 8;
        const uint2 uv = *reinterpret_cast<const uint2*>(&smem_B[st][col_base + group][g * 4 + b_pair_off]);
        uint32_t b0, b1;
        UnpackSm80Int4ToS8Pair(uv.x, uv.y, b_shift_lo, b0, b1);

        const float sw0 = __half2float(smem_SW[st][g][col_base + (t << 1)]);
        const float sw1 = __half2float(smem_SW[st][g][col_base + (t << 1) + 1]);

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int32_t d0, d1, d2, d3;
          MmaM16N8K32S8(d0, d1, d2, d3,
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b0, b1);
          f_acc[mi][ni][0] = __fmaf_rn(static_cast<float>(d0), sa0[mi] * sw0, f_acc[mi][ni][0]);
          f_acc[mi][ni][1] = __fmaf_rn(static_cast<float>(d1), sa0[mi] * sw1, f_acc[mi][ni][1]);
          f_acc[mi][ni][2] = __fmaf_rn(static_cast<float>(d2), sa1[mi] * sw0, f_acc[mi][ni][2]);
          f_acc[mi][ni][3] = __fmaf_rn(static_cast<float>(d3), sa1[mi] * sw1, f_acc[mi][ni][3]);
        }
      }
    }
    __syncthreads();
  }

  CpAsyncWait<0>();

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = block_m + warp_m * 32 + mi * 16 + group;
    const int r1 = r0 + 8;
    const bool v0 = r0 < m;
    const bool v1 = r1 < m;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c = block_n + warp_n * 32 + ni * 8 + (t << 1);
      if (v0) {
        *reinterpret_cast<half2*>(out + static_cast<int64_t>(r0) * n + c) =
            __floats2half2_rn(f_acc[mi][ni][0], f_acc[mi][ni][1]);
      }
      if (v1) {
        *reinterpret_cast<half2*>(out + static_cast<int64_t>(r1) * n + c) =
            __floats2half2_rn(f_acc[mi][ni][2], f_acc[mi][ni][3]);
      }
    }
  }
}

#endif  // __CUDACC__

}  // namespace w4a8_prefill
}  // namespace onnxruntime::llm::kernels::fpA_intB_gemv
