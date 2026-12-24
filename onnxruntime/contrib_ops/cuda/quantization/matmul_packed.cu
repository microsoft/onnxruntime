// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/quantization/matmul_packed.h"

#include <algorithm>
#include <atomic>
#include <cuda/atomic>
#include <gsl/util>
#include <type_traits>

#include "contrib_ops/cuda/moe/moe_packed_handoff.h"
#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"
#include "contrib_ops/cuda/quantization/matmul_packed_ptq1.h"
#include "contrib_ops/cuda/quantization/matmul_packed_q6k_pdl.cuh"
#if defined(COMPILE_HOPPER_TMA_GEMMS)
#include "contrib_ops/cuda/quantization/matmul_packed_sm90.h"
#endif
#include "core/common/safeint.h"
#include "core/framework/allocator.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

std::atomic<uint64_t> g_matmul_packed_pdl_launches{0};

__global__ void StageHostInput(const uint32_t* flag, const uint4* src, uint4* dst, size_t vectors) {
  if (threadIdx.x == 0) {
    const ::cuda::atomic_ref<const uint32_t, ::cuda::thread_scope_system> ready(*flag);
    while (ready.load(::cuda::memory_order_acquire) == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
      __nanosleep(128);
#endif
    }
  }
  __syncthreads();
  for (size_t i = threadIdx.x; i < vectors; i += blockDim.x) {
    dst[i] = __ldcg(src + i);
  }
}

template <typename CudaT, typename OutT>
__device__ __forceinline__ OutT FinalizeMatMulPackedScalar(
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

// Warp-K-Split Tensor-Core BF16 GEMV/GEMM kernel for M in 1..8 on large-N projections (e.g. lm_head).
// KW warps (KW*32 threads) split K across the KW warps with zero __syncthreads() in the K-loop,
// while computing MT*16 output columns per CTA.
// kComputeFirst: launched with programmatic dependent launch right behind a kernel that triggers at its start and
// whose own start implies that `a` is complete (the MoEPacked wait, see DirectlyFollowsMoEPackedWait). The kernel then
// computes everything while that kernel still runs and waits for it only before storing, because `y` may reuse memory
// the previous op still reads.
template <int KW, int MT, int kCompileType, int kChunk = 32, bool kAlignedNvfp4Rows = false,
          bool kAlignedQ8Rows = false, bool kFullNvfp4Tile = false, typename OutT = __nv_bfloat16,
          bool kComputeFirst = false, bool kPreloadPdl = false>
__global__ __launch_bounds__(KW * 32) void MatMulPackedBf16TcWarpKSplitKernel(
    const __nv_bfloat16* __restrict__ a,
    MatMulPackedParams p,
    OutT* __restrict__ y,
    int m_rt) {
  constexpr int kThreads = KW * 32;
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int kLutU64Count = (kCompileType == kGgmlTypeIQ1_S)
                                   ? 1024
                                   : ((kCompileType == kGgmlTypeIQ3_XXS)
                                          ? 128
                                          : ((kCompileType == kGgmlTypeIQ3_S) ? 256 : 1));
  __shared__ uint64_t s_lut[kLutU64Count];
  __shared__ float s_red[KW][MT * 16][8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (kComputeFirst) {
    // The next kernel waits for this one before it reads `y`.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif

  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (kCompileType == kGgmlTypeIQ1_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 2048; i += kThreads) s_lut32[i] = __ldg(gguf_cuda::iq1s_grid_gpu + i);
    __syncthreads();
  } else if constexpr (kCompileType == kGgmlTypeIQ3_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 512; i += kThreads) s_lut32[i] = __ldg(iq3s_grid + i);
    __syncthreads();
  } else if constexpr (kCompileType == kGgmlTypeIQ3_XXS) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 256; i += kThreads) s_lut32[i] = __ldg(iq3xxs_grid + i);
    __syncthreads();
  }
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int n_out_base = static_cast<int>(blockIdx.x) * (MT * 16);
  const uint8_t* row_ptrs_lo[MT];
  const uint8_t* row_ptrs_hi[MT];
  bool valid_lo[MT];
  bool valid_hi[MT];
  float acc[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int r_lo = n_out_base + m * 16 + g;
    const int r_hi = r_lo + 8;
    valid_lo[m] = kFullNvfp4Tile || (r_lo < p.n);
    valid_hi[m] = kFullNvfp4Tile || (r_hi < p.n);
    row_ptrs_lo[m] = p.b_data + static_cast<int64_t>(valid_lo[m] ? r_lo : 0) * p.row_bytes;
    row_ptrs_hi[m] = p.b_data + static_cast<int64_t>(valid_hi[m] ? r_hi : 0) * p.row_bytes;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[m][i] = 0.0f;
    }
  }

  const bool a_valid = kFullNvfp4Tile || (g < m_rt);
  const bool a_aligned = ((reinterpret_cast<uintptr_t>(a) & 15u) == 0);
  const __nv_bfloat16* a_row = a + static_cast<int64_t>(a_valid ? g : 0) * p.k;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
  if constexpr (kCompileType == gguf_quant::kGgmlTypeNVFP4 && KW == 4 && MT == 2 &&
                kChunk == 128 && kAlignedNvfp4Rows) {
    // Load one 16-K half ahead without changing the contiguous warp K partition.
    // Whole-chunk staging raises register pressure enough to lose on large N.
    struct Stage {
      uint4 activation[2];
      uint2 codes[MT][2];
      uint8_t scales[MT][2];
    };
    auto load_stage = [&](int step, Stage& stage) {
      const int chunk = warp + (step / 2) * KW;
      const int half = step & 1;
      const int offset = chunk * kChunk + t * (kChunk / 4) + half * 16;
      uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0;
      if (a_valid) {
        const auto* input = a_row + offset;
        if (kFullNvfp4Tile || (reinterpret_cast<uintptr_t>(input) & 15u) == 0) {
          x0 = __ldg(reinterpret_cast<const uint4*>(input));
          x1 = __ldg(reinterpret_cast<const uint4*>(input + 8));
        } else {
          const auto* bits = reinterpret_cast<const uint16_t*>(input);
          auto* low = reinterpret_cast<uint32_t*>(&x0);
          auto* high = reinterpret_cast<uint32_t*>(&x1);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            low[i] = __ldg(bits + 2 * i) | (static_cast<uint32_t>(__ldg(bits + 2 * i + 1)) << 16);
            high[i] = __ldg(bits + 8 + 2 * i) | (static_cast<uint32_t>(__ldg(bits + 9 + 2 * i)) << 16);
          }
        }
      }
      stage.activation[0] = x0;
      stage.activation[1] = x1;
#pragma unroll
      for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const bool valid = side ? valid_hi[m] : valid_lo[m];
          const uint8_t* row = side ? row_ptrs_hi[m] : row_ptrs_lo[m];
          uint2 raw = make_uint2(0u, 0u);
          uint8_t scale_byte = 0;
          if (valid) {
            const uint8_t* blk = row + static_cast<int64_t>(offset / 64) * 36;
            const int group = (offset / 16) & 3;
            scale_byte = __ldg(blk + group);
            const uint8_t* codes = blk + 4 + group * 8;
            raw.x = __ldg(reinterpret_cast<const uint32_t*>(codes));
            raw.y = __ldg(reinterpret_cast<const uint32_t*>(codes + 4));
          }
          stage.codes[m][side] = raw;
          stage.scales[m][side] = scale_byte;
        }
      }
    };
    Stage cur, next;
    const int chunks = p.k / kChunk;
    const int steps = warp < chunks ? ((chunks - 1 - warp) / KW + 1) * 2 : 0;
    if (steps) load_stage(0, cur);
    for (int step = 0; step < steps; ++step) {
      if (step + 1 < steps) load_stage(step + 1, next);
      const uint4 x0 = cur.activation[0], x1 = cur.activation[1];
      const uint32_t x_words[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint4 e_lo = make_uint4(0u, 0u, 0u, 0u), e_hi = e_lo, o_lo = e_lo, o_hi = e_lo;
        if (valid_lo[m]) {
          gguf_cuda::DecodeNvfp4WordsBf16(cur.codes[m][0], cur.scales[m][0], e_lo, e_hi);
        }
        if (valid_hi[m]) {
          gguf_cuda::DecodeNvfp4WordsBf16(cur.codes[m][1], cur.scales[m][1], o_lo, o_hi);
        }
        const uint32_t e_low[4] = {e_lo.x, e_lo.y, e_lo.z, e_lo.w};
        const uint32_t e_high[4] = {e_hi.x, e_hi.y, e_hi.z, e_hi.w};
        const uint32_t o_low[4] = {o_lo.x, o_lo.y, o_lo.z, o_lo.w};
        const uint32_t o_high[4] = {o_hi.x, o_hi.y, o_hi.z, o_hi.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int word = s / 2;
          const int selector = (s & 1) ? 0x7632 : 0x5410;
          const uint32_t b0 = __byte_perm(x_words[word], x_words[word + 2], selector);
          const uint32_t b1 = __byte_perm(x_words[word + 4], x_words[word + 6], selector);
          gguf_cuda::MmaBf16(acc[m], e_low[s], o_low[s], e_high[s], o_high[s], b0, b1);
        }
      }
      if (step + 1 < steps) cur = next;
    }
  } else
#endif
      if constexpr (kCompileType == gguf_quant::kGgmlTypeQ6_K && kChunk == 128) {
    // Process one 128-element Q6_K half-superblock per warp step so d, qh (32B), and ql (64B)
    // are loaded once per 128 weights with zero cross-warp superblock cache-line duplication,
    // and split any remainder half-superblocks across KW warps at sb32 granularity.
    const int num_halves = p.k >> 7;
    const int full_halves = (num_halves / KW) * KW;
    for (int half_idx = warp; half_idx < full_halves; half_idx += KW) {
      gguf_cuda::Q6KHalf128Stage<kAlignedQ8Rows> st_lo[MT];
      gguf_cuda::Q6KHalf128Stage<kAlignedQ8Rows> st_hi[MT];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (valid_lo[m]) {
          gguf_cuda::LoadQ6KHalf128Stage<kAlignedQ8Rows>(row_ptrs_lo[m], half_idx, t, st_lo[m]);
        }
        if (valid_hi[m]) {
          gguf_cuda::LoadQ6KHalf128Stage<kAlignedQ8Rows>(row_ptrs_hi[m], half_idx, t, st_hi[m]);
        }
      }
#pragma unroll
      for (int q_grp = 0; q_grp < 4; ++q_grp) {
        const __nv_bfloat16* a_ptr = a_row + half_idx * 128 + q_grp * 32 + t * 8;
        const uint4 b_vec = a_valid
                                ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr))
                                             : gguf_cuda::LoadU4Dev(a_ptr))
                                : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          const uint4 e_vec = valid_lo[m]
                                  ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAlignedQ8Rows>(st_lo[m], q_grp, t)
                                  : make_uint4(0u, 0u, 0u, 0u);
          const uint4 o_vec = valid_hi[m]
                                  ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAlignedQ8Rows>(st_hi[m], q_grp, t)
                                  : make_uint4(0u, 0u, 0u, 0u);
          gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
          gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
        }
      }
    }
    for (int sb32_idx = (full_halves << 2) + warp; sb32_idx < (p.k >> 5); sb32_idx += KW) {
      const __nv_bfloat16* a_ptr = a_row + sb32_idx * 32 + t * 8;
      const uint4 b_vec = a_valid
                              ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr))
                                           : gguf_cuda::LoadU4Dev(a_ptr))
                              : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        float w_lo[8] = {};
        float w_hi[8] = {};
        if (valid_lo[m]) gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ6_K>(row_ptrs_lo[m], sb32_idx, t, w_lo);
        if (valid_hi[m]) gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ6_K>(row_ptrs_hi[m], sb32_idx, t, w_hi);
        const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
        const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
        gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    }
  } else if constexpr (kChunk != 32) {
    // Keep contiguous 64/128-K partitions and their MMA operand order together;
    // interleaving 32-K partitions changes cancellation before the warp reduction.
    constexpr int kHalves = kChunk / 64;
    [[maybe_unused]] uint4 pre_q8_lo[MT], pre_q8_hi[MT];
    [[maybe_unused]] float pre_d_lo[MT], pre_d_hi[MT];
    [[maybe_unused]] gguf_cuda::Q5KSubBlock16Stage pre_q5_lo[MT], pre_q5_hi[MT];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (kPreloadPdl) {
      if (warp < p.k / kChunk) {
        const int pre_off = warp * kChunk + t * (kChunk / 4);
        if constexpr (kCompileType == gguf_quant::kGgmlTypeQ8_0 && kAlignedQ8Rows) {
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            if (valid_lo[m]) {
              gguf_cuda::LoadQ8SubBlock16AlignedStage(
                  row_ptrs_lo[m], pre_off / 32, (pre_off / 16) & 1, pre_q8_lo[m], pre_d_lo[m]);
            }
            if (valid_hi[m]) {
              gguf_cuda::LoadQ8SubBlock16AlignedStage(
                  row_ptrs_hi[m], pre_off / 32, (pre_off / 16) & 1, pre_q8_hi[m], pre_d_hi[m]);
            }
          }
        } else if constexpr (kCompileType == gguf_quant::kGgmlTypeQ5_K) {
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            if (valid_lo[m]) {
              gguf_cuda::LoadQ5KSubBlock16Stage<kAlignedQ8Rows>(
                  row_ptrs_lo[m], pre_off / 32, (pre_off / 16) & 1, pre_q5_lo[m]);
            }
            if (valid_hi[m]) {
              gguf_cuda::LoadQ5KSubBlock16Stage<kAlignedQ8Rows>(
                  row_ptrs_hi[m], pre_off / 32, (pre_off / 16) & 1, pre_q5_hi[m]);
            }
          }
        }
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif
    for (int chunk = warp; chunk < p.k / kChunk; chunk += KW) {
#pragma unroll
      for (int half = 0; half < kHalves; ++half) {
        const int offset = chunk * kChunk + t * (kChunk / 4) + half * 16;
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = x0;
        if (a_valid) {
          const auto* input = a_row + offset;
          if (kFullNvfp4Tile || a_aligned || (reinterpret_cast<uintptr_t>(input) & 15u) == 0) {
            x0 = __ldg(reinterpret_cast<const uint4*>(input));
            x1 = __ldg(reinterpret_cast<const uint4*>(input + 8));
          } else {
            const auto* bits = reinterpret_cast<const uint16_t*>(input);
            auto* low = reinterpret_cast<uint32_t*>(&x0);
            auto* high = reinterpret_cast<uint32_t*>(&x1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              low[i] = __ldg(bits + 2 * i) | (static_cast<uint32_t>(__ldg(bits + 2 * i + 1)) << 16);
              high[i] = __ldg(bits + 8 + 2 * i) | (static_cast<uint32_t>(__ldg(bits + 9 + 2 * i)) << 16);
            }
          }
        }
        const uint32_t x_words[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          uint4 e_lo = make_uint4(0u, 0u, 0u, 0u), e_hi = e_lo, o_lo = e_lo, o_hi = e_lo;
          if constexpr (kCompileType == gguf_quant::kGgmlTypeNVFP4) {
            if (valid_lo[m]) {
              gguf_cuda::DecodeNvfp4SubBlock16Bf16<kAlignedNvfp4Rows>(
                  row_ptrs_lo[m], offset / 32, (offset / 16) & 1, e_lo, e_hi);
            }
            if (valid_hi[m]) {
              gguf_cuda::DecodeNvfp4SubBlock16Bf16<kAlignedNvfp4Rows>(
                  row_ptrs_hi[m], offset / 32, (offset / 16) & 1, o_lo, o_hi);
            }
          } else if constexpr (kCompileType == gguf_quant::kGgmlTypeIQ2_XXS) {
            if (valid_lo[m]) {
              uint32_t packed;
              float scale;
              gguf_cuda::LoadIq2SubBlock16Stage<kAlignedQ8Rows>(
                  row_ptrs_lo[m], offset / 32, (offset / 16) & 1, packed, scale);
              gguf_cuda::DecodeIq2StageToBf16(packed, scale, e_lo, e_hi);
            }
            if (valid_hi[m]) {
              uint32_t packed;
              float scale;
              gguf_cuda::LoadIq2SubBlock16Stage<kAlignedQ8Rows>(
                  row_ptrs_hi[m], offset / 32, (offset / 16) & 1, packed, scale);
              gguf_cuda::DecodeIq2StageToBf16(packed, scale, o_lo, o_hi);
            }
          } else if constexpr (kCompileType == gguf_quant::kGgmlTypeQ8_0 && kAlignedQ8Rows) {
            if (valid_lo[m]) {
              uint4 raw;
              float d;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
              if (kPreloadPdl && chunk == warp && half == 0) {
                raw = pre_q8_lo[m];
                d = pre_d_lo[m];
              } else
#endif
              {
                gguf_cuda::LoadQ8SubBlock16AlignedStage(
                    row_ptrs_lo[m], offset / 32, (offset / 16) & 1, raw, d);
              }
              gguf_cuda::DecodeQ8StageToBf16(raw, d, e_lo, e_hi);
            }
            if (valid_hi[m]) {
              uint4 raw;
              float d;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
              if (kPreloadPdl && chunk == warp && half == 0) {
                raw = pre_q8_hi[m];
                d = pre_d_hi[m];
              } else
#endif
              {
                gguf_cuda::LoadQ8SubBlock16AlignedStage(
                    row_ptrs_hi[m], offset / 32, (offset / 16) & 1, raw, d);
              }
              gguf_cuda::DecodeQ8StageToBf16(raw, d, o_lo, o_hi);
            }
          } else if constexpr (kCompileType == gguf_quant::kGgmlTypeQ5_K) {
            if (valid_lo[m]) {
              gguf_cuda::Q5KSubBlock16Stage st;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
              if (kPreloadPdl && chunk == warp && half == 0) {
                st = pre_q5_lo[m];
              } else
#endif
              {
                gguf_cuda::LoadQ5KSubBlock16Stage<kAlignedQ8Rows>(
                    row_ptrs_lo[m], offset / 32, (offset / 16) & 1, st);
              }
              gguf_cuda::DecodeQ5KStageToBf16(st, e_lo, e_hi);
            }
            if (valid_hi[m]) {
              gguf_cuda::Q5KSubBlock16Stage st;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
              if (kPreloadPdl && chunk == warp && half == 0) {
                st = pre_q5_hi[m];
              } else
#endif
              {
                gguf_cuda::LoadQ5KSubBlock16Stage<kAlignedQ8Rows>(
                    row_ptrs_hi[m], offset / 32, (offset / 16) & 1, st);
              }
              gguf_cuda::DecodeQ5KStageToBf16(st, o_lo, o_hi);
            }
          } else {
            float w_lo[16] = {};
            float w_hi[16] = {};
            if (valid_lo[m]) {
              if constexpr (kCompileType == gguf_quant::kGgmlTypeQ8_0 && kAlignedQ8Rows) {
                gguf_cuda::DecodeQ8SubBlock16Aligned(
                    row_ptrs_lo[m], offset / 32, (offset / 16) & 1, w_lo);
              } else {
                gguf_cuda::DecodeGgufSubBlock16Impl<kCompileType>(
                    row_ptrs_lo[m], offset / 32, (offset / 16) & 1, w_lo);
              }
            }
            if (valid_hi[m]) {
              if constexpr (kCompileType == gguf_quant::kGgmlTypeQ8_0 && kAlignedQ8Rows) {
                gguf_cuda::DecodeQ8SubBlock16Aligned(
                    row_ptrs_hi[m], offset / 32, (offset / 16) & 1, w_hi);
              } else {
                gguf_cuda::DecodeGgufSubBlock16Impl<kCompileType>(
                    row_ptrs_hi[m], offset / 32, (offset / 16) & 1, w_hi);
              }
            }
            float e0[8], e1[8], o0[8], o1[8];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              e0[2 * s] = w_lo[s];
              e0[2 * s + 1] = w_lo[s + 4];
              e1[2 * s] = w_lo[s + 8];
              e1[2 * s + 1] = w_lo[s + 12];
              o0[2 * s] = w_hi[s];
              o0[2 * s + 1] = w_hi[s + 4];
              o1[2 * s] = w_hi[s + 8];
              o1[2 * s + 1] = w_hi[s + 12];
            }
            e_lo = gguf_cuda::PackFloat8ToBf16x2(e0);
            e_hi = gguf_cuda::PackFloat8ToBf16x2(e1);
            o_lo = gguf_cuda::PackFloat8ToBf16x2(o0);
            o_hi = gguf_cuda::PackFloat8ToBf16x2(o1);
          }
          const uint32_t e_low[4] = {e_lo.x, e_lo.y, e_lo.z, e_lo.w};
          const uint32_t e_high[4] = {e_hi.x, e_hi.y, e_hi.z, e_hi.w};
          const uint32_t o_low[4] = {o_lo.x, o_lo.y, o_lo.z, o_lo.w};
          const uint32_t o_high[4] = {o_hi.x, o_hi.y, o_hi.z, o_hi.w};
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            uint32_t b0, b1;
            if constexpr (kCompileType == gguf_quant::kGgmlTypeIQ2_XXS) {
              b0 = x_words[2 * s];
              b1 = x_words[2 * s + 1];
            } else {
              const int word = s / 2;
              const int selector = (s & 1) ? 0x7632 : 0x5410;
              b0 = __byte_perm(x_words[word], x_words[word + 2], selector);
              b1 = __byte_perm(x_words[word + 4], x_words[word + 6], selector);
            }
            gguf_cuda::MmaBf16(acc[m], e_low[s], o_low[s], e_high[s], o_high[s], b0, b1);
          }
        }
      }
    }
  } else if constexpr (kCompileType == gguf_quant::kGgmlTypeQ8_0) {
    if ((p.k & 63) == 0 && ((reinterpret_cast<uintptr_t>(p.b_data) | static_cast<uintptr_t>(p.row_bytes)) & 3u) == 0) {
      const int num_pairs = p.k >> 6;
      for (int pair_idx = warp; pair_idx < num_pairs; pair_idx += KW) {
        const __nv_bfloat16* xp0 = a_row + pair_idx * 64 + t * 8;
        const uint4 b0 = a_valid ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(xp0)) : gguf_cuda::LoadU4Dev(xp0))
                                 : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b1 = a_valid ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(xp0 + 32)) : gguf_cuda::LoadU4Dev(xp0 + 32))
                                 : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          uint4 e0 = make_uint4(0u, 0u, 0u, 0u), e1 = e0, o0 = e0, o1 = e0;
          if (valid_lo[m]) gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(row_ptrs_lo[m] + pair_idx * 68, t, e0, e1);
          if (valid_hi[m]) gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(row_ptrs_hi[m] + pair_idx * 68, t, o0, o1);
          gguf_cuda::MmaBf16(acc[m], e0.x, o0.x, e0.y, o0.y, b0.x, b0.y);
          gguf_cuda::MmaBf16(acc[m], e0.z, o0.z, e0.w, o0.w, b0.z, b0.w);
          gguf_cuda::MmaBf16(acc[m], e1.x, o1.x, e1.y, o1.y, b1.x, b1.y);
          gguf_cuda::MmaBf16(acc[m], e1.z, o1.z, e1.w, o1.w, b1.z, b1.w);
        }
      }
    } else {
      const int num_sb32 = p.k >> 5;
      for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
        const __nv_bfloat16* a_ptr = a_row + sb32_idx * 32 + t * 8;
        const uint4 b_vec = a_valid ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr)) : gguf_cuda::LoadU4Dev(a_ptr))
                                    : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          float w_lo[8] = {}, w_hi[8] = {};
          if (valid_lo[m]) gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ8_0>(row_ptrs_lo[m], sb32_idx, t, w_lo);
          if (valid_hi[m]) gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ8_0>(row_ptrs_hi[m], sb32_idx, t, w_hi);
          const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
          const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
          gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
          gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
        }
      }
    }
  } else if constexpr (kCompileType == gguf_quant::kGgmlTypeIQ4_XS) {
    // Bit-exact sb32_idx warp partitioning with direct SWAR PackIq4NlWordsToBf16x2 unpack.
    const bool aligned2 = ((reinterpret_cast<uintptr_t>(p.b_data) | static_cast<uintptr_t>(p.row_bytes)) & 1u) == 0;
    const int num_sb32 = p.k >> 5;
    const int shift = (t >> 1) * 4;
    const int off = (t & 1) * 8;
    for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
      const __nv_bfloat16* a_ptr = a_row + sb32_idx * 32 + t * 8;
      const uint4 b_vec = a_valid ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr)) : gguf_cuda::LoadU4Dev(a_ptr))
                                  : make_uint4(0u, 0u, 0u, 0u);
      const int sb256 = sb32_idx >> 3;
      const int ib = sb32_idx & 7;
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint4 e_vec = make_uint4(0u, 0u, 0u, 0u), o_vec = e_vec;
        if (aligned2) {
          if (valid_lo[m]) {
            const uint8_t* blk = row_ptrs_lo[m] + static_cast<int64_t>(sb256) * 136;
            const float d = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(blk)));
            const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
            const uint8_t sl = __ldg(blk + 4 + (ib >> 1));
            const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            const uint32_t q0 = gguf_cuda::ReadU32Unaligned2BDev(blk + 8 + ib * 16 + off);
            const uint32_t q1 = gguf_cuda::ReadU32Unaligned2BDev(blk + 12 + ib * 16 + off);
            e_vec = gguf_cuda::PackIq4NlWordsToBf16x2(q0, q1, shift, d * static_cast<float>(ls));
          }
          if (valid_hi[m]) {
            const uint8_t* blk = row_ptrs_hi[m] + static_cast<int64_t>(sb256) * 136;
            const float d = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(blk)));
            const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
            const uint8_t sl = __ldg(blk + 4 + (ib >> 1));
            const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            const uint32_t q0 = gguf_cuda::ReadU32Unaligned2BDev(blk + 8 + ib * 16 + off);
            const uint32_t q1 = gguf_cuda::ReadU32Unaligned2BDev(blk + 12 + ib * 16 + off);
            o_vec = gguf_cuda::PackIq4NlWordsToBf16x2(q0, q1, shift, d * static_cast<float>(ls));
          }
        } else {
          float w_lo[8] = {}, w_hi[8] = {};
          if (valid_lo[m]) gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptrs_lo[m], p.ggml_type, sb32_idx, t, w_lo);
          if (valid_hi[m]) gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptrs_hi[m], p.ggml_type, sb32_idx, t, w_hi);
          e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
          o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
        }
        gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    }
  } else if constexpr (kCompileType == gguf_quant::kGgmlTypeBF16) {
    const int num_sb32 = p.k >> 5;
    for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
      const int k_off = sb32_idx * 32 + t * 8;
      const __nv_bfloat16* a_ptr = a_row + k_off;
      const uint4 b_vec = a_valid ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr)) : gguf_cuda::LoadU4Dev(a_ptr))
                                  : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint4 e_vec = valid_lo[m] ? gguf_cuda::LoadU4Dev(reinterpret_cast<const __nv_bfloat16*>(row_ptrs_lo[m]) + k_off)
                                        : make_uint4(0u, 0u, 0u, 0u);
        const uint4 o_vec = valid_hi[m] ? gguf_cuda::LoadU4Dev(reinterpret_cast<const __nv_bfloat16*>(row_ptrs_hi[m]) + k_off)
                                        : make_uint4(0u, 0u, 0u, 0u);
        gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    }
  } else {
    const int num_sb32 = p.k >> 5;
    for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
      const __nv_bfloat16* a_ptr = a_row + sb32_idx * 32 + t * 8;
      const uint4 b_vec = a_valid
                              ? (a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr))
                                           : gguf_cuda::LoadU4Dev(a_ptr))
                              : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        float w_lo[8] = {};
        float w_hi[8] = {};
        if constexpr (kCompileType == kGgmlTypeIQ1_S || kCompileType == kGgmlTypeIQ3_S ||
                      kCompileType == kGgmlTypeIQ3_XXS) {
          if (valid_lo[m]) {
            gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kCompileType>(row_ptrs_lo[m], p.ggml_type, sb32_idx, t, s_lut, w_lo);
          }
          if (valid_hi[m]) {
            gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kCompileType>(row_ptrs_hi[m], p.ggml_type, sb32_idx, t, s_lut, w_hi);
          }
        } else {
          if (valid_lo[m]) {
            gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptrs_lo[m], p.ggml_type, sb32_idx, t, w_lo);
          }
          if (valid_hi[m]) {
            gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptrs_hi[m], p.ggml_type, sb32_idx, t, w_hi);
          }
        }
        // Warp-synchronous MMA requires every lane, including padded output rows.
        const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
        const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
        gguf_cuda::MmaBf16(acc[m], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc[m], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (kComputeFirst) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  } else if constexpr (kPreloadPdl) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif

  for (int idx = tid; idx < MT * 16 * 8; idx += kThreads) {
    const int row_m = idx / (MT * 16);
    const int rl = idx - row_m * (MT * 16);
    const int col = n_out_base + rl;
    if (row_m < m_rt && col < p.n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < KW; ++w) {
        sum += s_red[w][rl][row_m];
      }
      y[static_cast<int64_t>(row_m) * p.n + col] =
          FinalizeMatMulPackedScalar<__nv_bfloat16, OutT>(
              sum, p.global_scale, p.activation_type, p.softcap);
    }
  }
}

// Fused Warp-K-Split Tensor-Core BF16 GEMM for 9 <= M <= 32 (e.g., B=2..4 speculative verify).
// Decodes each quantized weight tile once and reuses it across kMBlocks (2 or 4) 8-row MMA tiles,
// avoiding MatMulPackedBf16DequantFastKernel scratch writeback + cuBLAS readback.
template <int KW, int kCompileType, int kMBlocks, typename OutT = __nv_bfloat16, bool kAligned = false>
__global__ __launch_bounds__(KW * 32) void MatMulPackedBf16TcMultiMKernel(
    const __nv_bfloat16* __restrict__ a,
    MatMulPackedParams p,
    OutT* __restrict__ y,
    int m_rt) {
  constexpr int kThreads = KW * 32;
  constexpr int kMaxM = kMBlocks * 8;
  using namespace onnxruntime::contrib::gguf_quant;
  __shared__ float s_red[KW][16][kMaxM];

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

  const bool a_aligned = ((reinterpret_cast<uintptr_t>(a) & 15u) == 0);
  const __nv_bfloat16* a_rows[kMBlocks];
  bool a_valid[kMBlocks];
  float acc[kMBlocks][4];
#pragma unroll
  for (int mb = 0; mb < kMBlocks; ++mb) {
    const int row_m = mb * 8 + g;
    a_valid[mb] = (row_m < m_rt);
    a_rows[mb] = a + static_cast<int64_t>(a_valid[mb] ? row_m : 0) * p.k;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[mb][i] = 0.0f;
    }
  }

  auto load_b = [&](int mb, int k_off) -> uint4 {
    if (!a_valid[mb]) return make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat16* a_ptr = a_rows[mb] + k_off;
    return a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr)) : gguf_cuda::LoadU4Dev(a_ptr);
  };

  if constexpr (kCompileType == gguf_quant::kGgmlTypeQ6_K) {
    const int num_halves = p.k >> 7;
    const int full_halves = (num_halves / KW) * KW;
    if (warp < full_halves) {
      gguf_cuda::Q6KHalf128Stage<kAligned> cur_lo, cur_hi, nxt_lo, nxt_hi;
      if (valid_lo) gguf_cuda::LoadQ6KHalf128Stage<kAligned>(row_ptr_lo, warp, t, cur_lo);
      if (valid_hi) gguf_cuda::LoadQ6KHalf128Stage<kAligned>(row_ptr_hi, warp, t, cur_hi);
      for (int half_idx = warp; half_idx < full_halves; half_idx += KW) {
        const int next_half = half_idx + KW;
        if (next_half < full_halves) {
          if (valid_lo) gguf_cuda::LoadQ6KHalf128Stage<kAligned>(row_ptr_lo, next_half, t, nxt_lo);
          if (valid_hi) gguf_cuda::LoadQ6KHalf128Stage<kAligned>(row_ptr_hi, next_half, t, nxt_hi);
        }
#pragma unroll
        for (int q_grp = 0; q_grp < 4; ++q_grp) {
          const uint4 e_vec = valid_lo ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAligned>(cur_lo, q_grp, t)
                                       : make_uint4(0u, 0u, 0u, 0u);
          const uint4 o_vec = valid_hi ? gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAligned>(cur_hi, q_grp, t)
                                       : make_uint4(0u, 0u, 0u, 0u);
          const int k_off = half_idx * 128 + q_grp * 32 + t * 8;
          uint4 b_vecs[kMBlocks];
#pragma unroll
          for (int mb = 0; mb < kMBlocks; ++mb) {
            b_vecs[mb] = load_b(mb, k_off);
          }
#pragma unroll
          for (int mb = 0; mb < kMBlocks; ++mb) {
            gguf_cuda::MmaBf16(acc[mb], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vecs[mb].x, b_vecs[mb].y);
            gguf_cuda::MmaBf16(acc[mb], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vecs[mb].z, b_vecs[mb].w);
          }
        }
        if (next_half < full_halves) {
          cur_lo = nxt_lo;
          cur_hi = nxt_hi;
        }
      }
    }
    for (int sb32_idx = (full_halves << 2) + warp; sb32_idx < (p.k >> 5); sb32_idx += KW) {
      float w_lo[8] = {}, w_hi[8] = {};
      if (valid_lo) gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ6_K>(row_ptr_lo, sb32_idx, t, w_lo);
      if (valid_hi) gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ6_K>(row_ptr_hi, sb32_idx, t, w_hi);
      const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
      const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
      const int k_off = sb32_idx * 32 + t * 8;
#pragma unroll
      for (int mb = 0; mb < kMBlocks; ++mb) {
        const uint4 b_vec = load_b(mb, k_off);
        gguf_cuda::MmaBf16(acc[mb], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc[mb], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    }
  } else if constexpr (kCompileType == gguf_quant::kGgmlTypeQ8_0) {
    if ((p.k & 63) == 0 && ((reinterpret_cast<uintptr_t>(p.b_data) | static_cast<uintptr_t>(p.row_bytes)) & 3u) == 0) {
      const int num_pairs = p.k >> 6;
      for (int pair_idx = warp; pair_idx < num_pairs; pair_idx += KW) {
        uint4 e0 = make_uint4(0u, 0u, 0u, 0u), e1 = e0, o0 = e0, o1 = e0;
        if (valid_lo) gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(row_ptr_lo + pair_idx * 68, t, e0, e1);
        if (valid_hi) gguf_cuda::DecodeQ8_0Pair64AlignedBf16x2(row_ptr_hi + pair_idx * 68, t, o0, o1);
        const int k_off0 = pair_idx * 64 + t * 8;
        const int k_off1 = k_off0 + 32;
#pragma unroll
        for (int mb = 0; mb < kMBlocks; ++mb) {
          const uint4 b0 = load_b(mb, k_off0);
          const uint4 b1 = load_b(mb, k_off1);
          gguf_cuda::MmaBf16(acc[mb], e0.x, o0.x, e0.y, o0.y, b0.x, b0.y);
          gguf_cuda::MmaBf16(acc[mb], e0.z, o0.z, e0.w, o0.w, b0.z, b0.w);
          gguf_cuda::MmaBf16(acc[mb], e1.x, o1.x, e1.y, o1.y, b1.x, b1.y);
          gguf_cuda::MmaBf16(acc[mb], e1.z, o1.z, e1.w, o1.w, b1.z, b1.w);
        }
      }
    } else {
      const int num_sb32 = p.k >> 5;
      for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
        float w_lo[8] = {}, w_hi[8] = {};
        if (valid_lo) gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ8_0>(row_ptr_lo, sb32_idx, t, w_lo);
        if (valid_hi) gguf_cuda::DecodeGgufSubBlock8Impl<kGgmlTypeQ8_0>(row_ptr_hi, sb32_idx, t, w_hi);
        const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
        const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
        const int k_off = sb32_idx * 32 + t * 8;
#pragma unroll
        for (int mb = 0; mb < kMBlocks; ++mb) {
          const uint4 b_vec = load_b(mb, k_off);
          gguf_cuda::MmaBf16(acc[mb], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
          gguf_cuda::MmaBf16(acc[mb], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
        }
      }
    }
  } else if constexpr (kCompileType == gguf_quant::kGgmlTypeIQ4_XS) {
    const bool aligned2 = ((reinterpret_cast<uintptr_t>(p.b_data) | static_cast<uintptr_t>(p.row_bytes)) & 1u) == 0;
    const int num_sb32 = p.k >> 5;
    const int shift = (t >> 1) * 4;
    const int off = (t & 1) * 8;
    for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
      const int sb256 = sb32_idx >> 3;
      const int ib = sb32_idx & 7;
      uint4 e_vec = make_uint4(0u, 0u, 0u, 0u), o_vec = e_vec;
      if (aligned2) {
        if (valid_lo) {
          const uint8_t* blk = row_ptr_lo + static_cast<int64_t>(sb256) * 136;
          const float d = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(blk)));
          const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
          const uint8_t sl = __ldg(blk + 4 + (ib >> 1));
          const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
          const uint32_t q0 = gguf_cuda::ReadU32Unaligned2BDev(blk + 8 + ib * 16 + off);
          const uint32_t q1 = gguf_cuda::ReadU32Unaligned2BDev(blk + 12 + ib * 16 + off);
          e_vec = gguf_cuda::PackIq4NlWordsToBf16x2(q0, q1, shift, d * static_cast<float>(ls));
        }
        if (valid_hi) {
          const uint8_t* blk = row_ptr_hi + static_cast<int64_t>(sb256) * 136;
          const float d = gguf_cuda::Fp16ToFloatDev(__ldg(reinterpret_cast<const uint16_t*>(blk)));
          const uint16_t sh = __ldg(reinterpret_cast<const uint16_t*>(blk + 2));
          const uint8_t sl = __ldg(blk + 4 + (ib >> 1));
          const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
          const uint32_t q0 = gguf_cuda::ReadU32Unaligned2BDev(blk + 8 + ib * 16 + off);
          const uint32_t q1 = gguf_cuda::ReadU32Unaligned2BDev(blk + 12 + ib * 16 + off);
          o_vec = gguf_cuda::PackIq4NlWordsToBf16x2(q0, q1, shift, d * static_cast<float>(ls));
        }
      } else {
        float w_lo[8] = {}, w_hi[8] = {};
        if (valid_lo) gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptr_lo, p.ggml_type, sb32_idx, t, w_lo);
        if (valid_hi) gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptr_hi, p.ggml_type, sb32_idx, t, w_hi);
        e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
        o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
      }
      const int k_off = sb32_idx * 32 + t * 8;
#pragma unroll
      for (int mb = 0; mb < kMBlocks; ++mb) {
        const uint4 b_vec = load_b(mb, k_off);
        gguf_cuda::MmaBf16(acc[mb], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc[mb], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    }
  } else {
    const int num_sb32 = p.k >> 5;
    for (int sb32_idx = warp; sb32_idx < num_sb32; sb32_idx += KW) {
      float w_lo[8] = {}, w_hi[8] = {};
      if (valid_lo) gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptr_lo, p.ggml_type, sb32_idx, t, w_lo);
      if (valid_hi) gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptr_hi, p.ggml_type, sb32_idx, t, w_hi);
      const uint4 e_vec = gguf_cuda::PackFloat8ToBf16x2(w_lo);
      const uint4 o_vec = gguf_cuda::PackFloat8ToBf16x2(w_hi);
      const int k_off = sb32_idx * 32 + t * 8;
#pragma unroll
      for (int mb = 0; mb < kMBlocks; ++mb) {
        const uint4 b_vec = load_b(mb, k_off);
        gguf_cuda::MmaBf16(acc[mb], e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
        gguf_cuda::MmaBf16(acc[mb], e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
      }
    }
  }

#pragma unroll
  for (int mb = 0; mb < kMBlocks; ++mb) {
    const int m_base = mb * 8;
    s_red[warp][g][m_base + 2 * t + 0] = acc[mb][0];
    s_red[warp][g][m_base + 2 * t + 1] = acc[mb][1];
    s_red[warp][g + 8][m_base + 2 * t + 0] = acc[mb][2];
    s_red[warp][g + 8][m_base + 2 * t + 1] = acc[mb][3];
  }
  __syncthreads();

  for (int idx = tid; idx < 16 * kMaxM; idx += kThreads) {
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
          FinalizeMatMulPackedScalar<__nv_bfloat16, OutT>(
              sum, p.global_scale, p.activation_type, p.softcap);
    }
  }
}

#if defined(COMPILE_HOPPER_TMA_GEMMS)
bool CanUseMatMulPackedBf16Sm90Wgmma(const MatMulPackedParams& params, int64_t m) {
  using namespace onnxruntime::contrib::gguf_quant;
  // This launcher writes native BF16 and does not implement the softcap epilogue.
  if (!params.sm90_wgmma_supported || !params.is_bf16 || params.output_float || params.fp32_prefill ||
      params.softcap != 0.0f || params.global_scale != nullptr || params.input_hadamard_block != 0 ||
      (params.ggml_type != kGgmlTypeQ6_K && params.ggml_type != kGgmlTypeQ8_0) ||
      m <= 8 || m > 64 || (params.k % 128) != 0 ||
      params.n < 2560 || params.n > std::numeric_limits<int>::max() - 63) {
    return false;
  }
  if (params.n <= kMatMulPackedSm90SplitKMaxN) {
    // For Q8_0 body projections with m <= 32, the single-launch MultiM kernel avoids split-K reduction overhead.
    if (params.ggml_type == kGgmlTypeQ8_0 && m <= 32) return false;
    const int n_tiles = (params.n + 63) / 64;
    if (n_tiles * GetMatMulPackedSm90SplitK(params.k, params.n) < 320) return false;
    // For these small weights, dequantization plus cuBLAS is faster at larger M.
    if (m > 32 && params.k <= 2560 && params.n <= 6144) return false;
  }
  return true;
}
#endif

bool CanUseMatMulPackedBf16TcMultiM(const MatMulPackedParams& params, int64_t m) {
  static const bool enable_multi_m_tc = []() {
    const char* v = std::getenv("ORT_MATMUL_PACKED_MULTI_M_TC");
    return !v || std::strcmp(v, "0") != 0;
  }();
  return enable_multi_m_tc && params.is_bf16 && m > 8 && m <= 32 && params.bf16_tc_supported &&
         !params.allow_unrounded_gemv && !params.fp32_prefill &&
         params.ggml_type != gguf_quant::kGgmlTypeBF16 &&
         params.ggml_type != gguf_quant::kGgmlTypeNVFP4;
}

template <int KW, int kMBlocks, typename OutT>
void LaunchMatMulPackedBf16TcMultiM(
    cudaStream_t stream,
    const __nv_bfloat16* a,
    const MatMulPackedParams& params,
    OutT* y,
    int m_rt) {
  using namespace onnxruntime::contrib::gguf_quant;
  const dim3 grid(static_cast<unsigned int>((params.n + 15) / 16));
  switch (params.ggml_type) {
    case kGgmlTypeQ6_K: {
      const bool aligned4 =
          ((reinterpret_cast<uintptr_t>(params.b_data) & 3u) == 0) && ((params.row_bytes & 3) == 0);
      if (aligned4) {
        MatMulPackedBf16TcMultiMKernel<KW, kGgmlTypeQ6_K, kMBlocks, OutT, true><<<grid, KW * 32, 0, stream>>>(a, params, y, m_rt);
      } else {
        MatMulPackedBf16TcMultiMKernel<KW, kGgmlTypeQ6_K, kMBlocks, OutT, false><<<grid, KW * 32, 0, stream>>>(a, params, y, m_rt);
      }
      break;
    }
    case kGgmlTypeQ8_0:
      MatMulPackedBf16TcMultiMKernel<KW, kGgmlTypeQ8_0, kMBlocks, OutT><<<grid, KW * 32, 0, stream>>>(a, params, y, m_rt);
      break;
    case kGgmlTypeIQ4_XS:
      MatMulPackedBf16TcMultiMKernel<KW, kGgmlTypeIQ4_XS, kMBlocks, OutT><<<grid, KW * 32, 0, stream>>>(a, params, y, m_rt);
      break;
    case kGgmlTypePTQ1_0:
      MatMulPackedBf16TcMultiMKernel<KW, kGgmlTypePTQ1_0, kMBlocks, OutT><<<grid, KW * 32, 0, stream>>>(a, params, y, m_rt);
      break;
    default:
      MatMulPackedBf16TcMultiMKernel<KW, -1, kMBlocks, OutT><<<grid, KW * 32, 0, stream>>>(a, params, y, m_rt);
      break;
  }
}

__device__ __forceinline__ float2 FewRowToFloat2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ __forceinline__ float2 FewRowToFloat2(__half2 v) { return __half22float2(v); }

template <bool kRoundWeightToBf16>
__device__ __forceinline__ float2 FewRowWeightToFloat2(__nv_bfloat162 v) {
  return __bfloat1622float2(v);
}

template <bool kRoundWeightToBf16>
__device__ __forceinline__ float2 FewRowWeightToFloat2(__half2 v) {
  const float2 f = __half22float2(v);
  if constexpr (kRoundWeightToBf16) {
    return __bfloat1622float2(__floats2bfloat162_rn(f.x, f.y));
  }
  return f;
}

// High-occupancy 1-row-per-CTA BF16/F16-weight GEMV for few-row projections (e.g., 128-expert router [N<=256, K], M<=8).
// Reads each weight row ONCE across all M<=8 tokens using vectorized uint4 loads on N CTAs (128 CTAs vs 8 CTAs!).
template <typename CudaT, typename OutT, typename WT, bool kPdl = false, bool kRoundWeightToBf16 = false>
__global__ __launch_bounds__(256) void MatMulPackedFewRowGemvKernel(
    const CudaT* __restrict__ a,
    MatMulPackedParams p,
    OutT* __restrict__ y,
    int m_rt) {
  using WT2 = std::conditional_t<std::is_same_v<WT, __half>, __half2, __nv_bfloat162>;
  using AT2 = std::conditional_t<std::is_same_v<CudaT, __half>, __half2, __nv_bfloat162>;
  const int col = static_cast<int>(blockIdx.x);
  if (col >= p.n) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const WT* w_row = reinterpret_cast<const WT*>(p.b_data + static_cast<int64_t>(col) * p.row_bytes);
  const int k_u4 = p.k >> 3;
  const bool w_aligned = ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0);
  const bool a_aligned = ((reinterpret_cast<uintptr_t>(a) & 15u) == 0) && ((p.k & 7) == 0);

  [[maybe_unused]] uint4 pre_w = make_uint4(0u, 0u, 0u, 0u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (kPdl) {
    if (tid < k_u4) {
      const int k_off0 = tid << 3;
      pre_w = w_aligned ? __ldg(reinterpret_cast<const uint4*>(w_row + k_off0))
                        : gguf_cuda::LoadU4Dev(w_row + k_off0);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif

  float acc[8] = {};
  for (int i = tid; i < k_u4; i += 256) {
    const int k_off = i << 3;
    uint4 w_u4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (kPdl && i == tid) {
      w_u4 = pre_w;
    } else
#endif
    {
      w_u4 = w_aligned ? __ldg(reinterpret_cast<const uint4*>(w_row + k_off))
                       : gguf_cuda::LoadU4Dev(w_row + k_off);
    }
    const float2 wf0 = FewRowWeightToFloat2<kRoundWeightToBf16>(*reinterpret_cast<const WT2*>(&w_u4.x));
    const float2 wf1 = FewRowWeightToFloat2<kRoundWeightToBf16>(*reinterpret_cast<const WT2*>(&w_u4.y));
    const float2 wf2 = FewRowWeightToFloat2<kRoundWeightToBf16>(*reinterpret_cast<const WT2*>(&w_u4.z));
    const float2 wf3 = FewRowWeightToFloat2<kRoundWeightToBf16>(*reinterpret_cast<const WT2*>(&w_u4.w));
    const float w0 = wf0.x, w1 = wf0.y, w2 = wf1.x, w3 = wf1.y;
    const float w4 = wf2.x, w5 = wf2.y, w6 = wf3.x, w7 = wf3.y;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t >= m_rt) break;
      const CudaT* ap = a + static_cast<int64_t>(t) * p.k + k_off;
      const uint4 a_u4 = a_aligned ? __ldg(reinterpret_cast<const uint4*>(ap))
                                   : gguf_cuda::LoadU4Dev(ap);
      const float2 af0 = FewRowToFloat2(*reinterpret_cast<const AT2*>(&a_u4.x));
      const float2 af1 = FewRowToFloat2(*reinterpret_cast<const AT2*>(&a_u4.y));
      const float2 af2 = FewRowToFloat2(*reinterpret_cast<const AT2*>(&a_u4.z));
      const float2 af3 = FewRowToFloat2(*reinterpret_cast<const AT2*>(&a_u4.w));
      acc[t] += w0 * af0.x + w1 * af0.y + w2 * af1.x + w3 * af1.y +
                w4 * af2.x + w5 * af2.y + w6 * af3.x + w7 * af3.y;
    }
  }

  __shared__ float s_sum[8][8];  // [tok][warp]
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= m_rt) break;
    float v = acc[t];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) s_sum[t][warp] = v;
  }
  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (kPdl) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif

  if (tid < m_rt) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_sum[tid][w];
    y[static_cast<int64_t>(tid) * p.n + col] =
        FinalizeMatMulPackedScalar<CudaT, OutT>(
            tot, p.global_scale, p.activation_type, p.softcap);
  }
}

template <typename CudaT, typename OutT, typename WT, bool kRoundWeightToBf16 = false>
void LaunchMatMulPackedFewRowGemv(
    cudaStream_t stream, const CudaT* a, const MatMulPackedParams& params, OutT* y, int m_rt) {
  static const bool pdl_enabled = [] {
    const char* v = std::getenv("ORT_MATMUL_PACKED_FEW_ROW_PDL");
    return v == nullptr || std::atoi(v) != 0;
  }();
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_images;
  if (pdl_enabled && params.b_is_constant &&
      sm90_images.Get([](int device) {
        return onnxruntime::cuda::DeviceRunsSm90Kernels(
            device, MatMulPackedFewRowGemvKernel<CudaT, OutT, WT, true, kRoundWeightToBf16>);
      })) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned int>(params.n));
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, MatMulPackedFewRowGemvKernel<CudaT, OutT, WT, true, kRoundWeightToBf16>, a, params, y,
                           m_rt) == cudaSuccess) {
      g_matmul_packed_pdl_launches.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    static_cast<void>(cudaGetLastError());
  }
  MatMulPackedFewRowGemvKernel<CudaT, OutT, WT, false, kRoundWeightToBf16>
      <<<static_cast<unsigned int>(params.n), 256, 0, stream>>>(a, params, y, m_rt);
}

template <typename CudaT, int M_FIXED, int NR, int KW, int kCompileType, typename OutT = CudaT>
__global__ __launch_bounds__(256) void MatMulPackedGemvKernel(
    const CudaT* __restrict__ a,
    MatMulPackedParams p,
    OutT* __restrict__ y,
    int m_rt) {
  constexpr int kWarpsPerBlock = 8;
  constexpr int kGroupsPerBlock = kWarpsPerBlock / KW;
  constexpr int kMaxM = (M_FIXED > 0) ? M_FIXED : 8;
  __shared__ float s_red[kGroupsPerBlock][(KW > 1) ? KW : 1][NR][kMaxM];
  __shared__ float s_comp[kGroupsPerBlock][(KW > 1) ? KW : 1][NR][kMaxM];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = warp / KW;
  const int warp_k = warp % KW;
  const int n_base = (static_cast<int>(blockIdx.x) * kGroupsPerBlock + grp) * NR;
  const bool valid_group = (n_base < p.n);
  if constexpr (KW == 1) {
    if (!valid_group) return;
  }

  const int M = M_FIXED > 0 ? M_FIXED : m_rt;
  const bool a_aligned = ((reinterpret_cast<uintptr_t>(a) & 15u) == 0);

  const uint8_t* row_ptrs[NR];
  if (valid_group) {
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const int n_out = (n_base + r < p.n) ? (n_base + r) : (p.n - 1);
      row_ptrs[r] = p.b_data + static_cast<int64_t>(n_out) * p.row_bytes;
    }
  }

  float acc[NR][kMaxM];
  float comp[NR][kMaxM];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      acc[r][m] = 0.0f;
      comp[r][m] = 0.0f;
    }
  }

  auto accum_val = [](float& s, float& c, float v) {
    if constexpr (KW > 1) {
      const float t = s + v;
      if (isfinite(t)) {
        c += (fabsf(s) >= fabsf(v)) ? ((s - t) + v) : ((v - t) + s);
      }
      s = t;
    } else {
      s += v;
    }
  };

  const int total_quarters = p.k >> 3;
  const int half_quarters = (total_quarters >> 6) << 5;
  const int q_begin = (KW > 1 && warp_k == 1) ? half_quarters : 0;
  const int q_end = (KW > 1 && warp_k == 0) ? half_quarters : total_quarters;
  if (valid_group) {
#pragma unroll 1
    for (int q_idx = q_begin + lane; q_idx < q_end; q_idx += 32) {
      const int sb32_idx = q_idx >> 2;
      const int l = q_idx & 3;
      float w_vals[NR][8];
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptrs[r], p.ggml_type, sb32_idx, l, w_vals[r]);
        if (!p.allow_unrounded_gemv ||
            (std::is_same_v<CudaT, __nv_bfloat16> && p.n >= kMatMulPackedBf16TcMinN)) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            w_vals[r][j] = gguf_cuda::CudaTypeToFloat(
                gguf_cuda::FloatToCudaType<CudaT>(w_vals[r][j]));
          }
        }
      }
      const int k_offset = sb32_idx * 32 + (l << 3);

      if constexpr (M_FIXED > 0) {
        if (a_aligned) {
#pragma unroll
          for (int m = 0; m < M_FIXED; ++m) {
            const CudaT* a_ptr = a + static_cast<int64_t>(m) * p.k + k_offset;
            const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(a_ptr));
            const CudaT* a0 = reinterpret_cast<const CudaT*>(&v0);
            float af[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              af[j] = gguf_cuda::CudaTypeToFloat<CudaT>(a0[j]);
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) {
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                accum_val(acc[r][m], comp[r][m], w_vals[r][j] * af[j]);
              }
            }
          }
        } else {
#pragma unroll
          for (int m = 0; m < M_FIXED; ++m) {
            const CudaT* a_ptr = a + static_cast<int64_t>(m) * p.k + k_offset;
            const uint4 v0 = gguf_cuda::LoadU4Dev(a_ptr);
            const CudaT* a0 = reinterpret_cast<const CudaT*>(&v0);
            float af[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              af[j] = gguf_cuda::CudaTypeToFloat<CudaT>(a0[j]);
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) {
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                accum_val(acc[r][m], comp[r][m], w_vals[r][j] * af[j]);
              }
            }
          }
        }
      } else {
        for (int m = 0; m < M; ++m) {
          const CudaT* a_ptr = a + static_cast<int64_t>(m) * p.k + k_offset;
          const uint4 v0 = a_aligned ? __ldg(reinterpret_cast<const uint4*>(a_ptr)) : gguf_cuda::LoadU4Dev(a_ptr);
          const CudaT* a0 = reinterpret_cast<const CudaT*>(&v0);
          float af[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            af[j] = gguf_cuda::CudaTypeToFloat<CudaT>(a0[j]);
          }
#pragma unroll
          for (int r = 0; r < NR; ++r) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              accum_val(acc[r][m], comp[r][m], w_vals[r][j] * af[j]);
            }
          }
        }
      }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
      for (int r = 0; r < NR; ++r) {
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          const float o_acc = __shfl_down_sync(0xFFFFFFFFu, acc[r][m], offset);
          if constexpr (KW > 1) {
            const float o_comp = __shfl_down_sync(0xFFFFFFFFu, comp[r][m], offset);
            accum_val(acc[r][m], comp[r][m], o_acc);
            if (isfinite(acc[r][m])) {
              comp[r][m] += o_comp;
            } else {
              comp[r][m] = 0.0f;
            }
          } else {
            acc[r][m] += o_acc;
          }
        }
      }
    }
  }

  if constexpr (KW == 1) {
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n_out = n_base + r;
        if (NR == 1 || n_out < p.n) {
          if constexpr (M_FIXED > 0) {
#pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
              y[static_cast<int64_t>(m) * p.n + n_out] =
                  FinalizeMatMulPackedScalar<CudaT, OutT>(
                      acc[r][m], p.global_scale, p.activation_type, p.softcap);
            }
          } else {
            for (int m = 0; m < M; ++m) {
              y[static_cast<int64_t>(m) * p.n + n_out] =
                  FinalizeMatMulPackedScalar<CudaT, OutT>(
                      acc[r][m], p.global_scale, p.activation_type, p.softcap);
            }
          }
        }
      }
    }
  } else {
    if (valid_group && lane == 0) {
#pragma unroll
      for (int r = 0; r < NR; ++r) {
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          s_red[grp][warp_k][r][m] = acc[r][m];
          s_comp[grp][warp_k][r][m] = comp[r][m];
        }
      }
    }
    __syncthreads();
    if (valid_group && warp_k == 0 && lane == 0) {
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n_out = n_base + r;
        if (NR == 1 || n_out < p.n) {
          auto reduce_warps = [&](int m) -> float {
            float sum = 0.0f;
            float c_sum = 0.0f;
#pragma unroll
            for (int w = 0; w < KW; ++w) {
              accum_val(sum, c_sum, s_red[grp][w][r][m]);
              if (isfinite(sum)) {
                c_sum += s_comp[grp][w][r][m];
              }
            }
            if (isfinite(sum)) {
              sum += c_sum;
            }
            return sum;
          };
          if constexpr (M_FIXED > 0) {
#pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
              const float sum = reduce_warps(m);
              y[static_cast<int64_t>(m) * p.n + n_out] =
                  FinalizeMatMulPackedScalar<CudaT, OutT>(
                      sum, p.global_scale, p.activation_type, p.softcap);
            }
          } else {
            for (int m = 0; m < M; ++m) {
              const float sum = reduce_warps(m);
              y[static_cast<int64_t>(m) * p.n + n_out] =
                  FinalizeMatMulPackedScalar<CudaT, OutT>(
                      sum, p.global_scale, p.activation_type, p.softcap);
            }
          }
        }
      }
    }
  }
}

template <typename CudaT, typename ActivationT = CudaT, int kCompileType = -1>
__global__ __launch_bounds__(256) void MatMulPackedDequantKernel(
    MatMulPackedParams p,
    CudaT* __restrict__ w_out) {
  constexpr int kWarpsPerBlock = 8;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_out = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
  if (n_out >= p.n) return;

  const uint8_t* row_ptr = p.b_data + static_cast<int64_t>(n_out) * p.row_bytes;
  CudaT* dst_row = w_out + static_cast<int64_t>(n_out) * p.k;

  const int total_quarters = p.k / 8;
  for (int q_idx = lane; q_idx < total_quarters; q_idx += 32) {
    const int sb32_idx = q_idx >> 2;
    const int l = q_idx & 3;
    float w_vals[8];
    gguf_cuda::DecodeGgufSubBlock8Tpl<kCompileType>(row_ptr, p.ggml_type, sb32_idx, l, w_vals);
    CudaT* dst8 = dst_row + sb32_idx * 32 + l * 8;
    if constexpr (std::is_same_v<CudaT, float>) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        // FP32 scratch preserves the activation-dtype operand rounding used by GEMM.
        dst8[j] = gguf_cuda::CudaTypeToFloat(
            gguf_cuda::FloatToCudaType<ActivationT>(w_vals[j]));
      }
    } else if constexpr (std::is_same<CudaT, __nv_bfloat16>::value) {
      *reinterpret_cast<uint4*>(dst8) = gguf_cuda::PackFloat8ToBf16x2(w_vals);
    } else {
      uint4 out_u4;
      CudaT* out_elems = reinterpret_cast<CudaT*>(&out_u4);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        out_elems[j] = gguf_cuda::FloatToCudaType<CudaT>(w_vals[j]);
      }
      *reinterpret_cast<uint4*>(dst8) = out_u4;
    }
  }
}

__device__ __forceinline__ uint4 UnpackMmaPairToContiguousBf16(const uint4& mma_half) {
  return make_uint4(__byte_perm(mma_half.x, mma_half.y, 0x5410u),
                    __byte_perm(mma_half.z, mma_half.w, 0x5410u),
                    __byte_perm(mma_half.x, mma_half.y, 0x7632u),
                    __byte_perm(mma_half.z, mma_half.w, 0x7632u));
}

template <int kCompileType, bool kAligned>
__global__ __launch_bounds__(256) void MatMulPackedBf16DequantFastKernel(
    MatMulPackedParams p, __nv_bfloat16* __restrict__ w_out) {
  constexpr int kWarpsPerBlock = 8;
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int kLutU64Count = (kCompileType == kGgmlTypeIQ1_S)
                                   ? 1024
                                   : ((kCompileType == kGgmlTypeIQ3_XXS)
                                          ? 128
                                          : ((kCompileType == kGgmlTypeIQ3_S) ? 256 : 1));
  __shared__ uint64_t s_lut[kLutU64Count];
  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (kCompileType == kGgmlTypeIQ1_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 2048; i += 256) s_lut32[i] = __ldg(gguf_cuda::iq1s_grid_gpu + i);
    __syncthreads();
  } else if constexpr (kCompileType == kGgmlTypeIQ3_S) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 512; i += 256) s_lut32[i] = __ldg(iq3s_grid + i);
    __syncthreads();
  } else if constexpr (kCompileType == kGgmlTypeIQ3_XXS) {
    uint32_t* s_lut32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 256; i += 256) s_lut32[i] = __ldg(iq3xxs_grid + i);
    __syncthreads();
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_out = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
  if (n_out >= p.n) return;

  const uint8_t* row_ptr = p.b_data + static_cast<int64_t>(n_out) * p.row_bytes;
  __nv_bfloat16* dst_row = w_out + static_cast<int64_t>(n_out) * p.k;

  const int total_halves = p.k >> 4;
  for (int half_idx = lane; half_idx < total_halves; half_idx += 32) {
    const int sb32_idx = half_idx >> 1;
    const int half16 = half_idx & 1;
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row + half_idx * 16);
    if constexpr (kCompileType == gguf_quant::kGgmlTypeIQ2_XXS) {
      uint32_t packed;
      float scale;
      uint4 low, high;
      gguf_cuda::LoadIq2SubBlock16Stage<kAligned>(row_ptr, sb32_idx, half16, packed, scale);
      gguf_cuda::DecodeIq2StageToBf16(packed, scale, low, high);
      dst_u4[0] = make_uint4(low.x, high.x, low.y, high.y);
      dst_u4[1] = make_uint4(low.z, high.z, low.w, high.w);
    } else if constexpr (kCompileType == gguf_quant::kGgmlTypeNVFP4) {
      uint4 low, high;
      gguf_cuda::DecodeNvfp4SubBlock16Bf16<kAligned>(row_ptr, sb32_idx, half16, low, high);
      dst_u4[0] = UnpackMmaPairToContiguousBf16(low);
      dst_u4[1] = UnpackMmaPairToContiguousBf16(high);
    } else if constexpr (kCompileType == gguf_quant::kGgmlTypeQ8_0 && kAligned) {
      uint4 raw, low, high;
      float d;
      gguf_cuda::LoadQ8SubBlock16AlignedStage(row_ptr, sb32_idx, half16, raw, d);
      gguf_cuda::DecodeQ8StageToBf16(raw, d, low, high);
      dst_u4[0] = UnpackMmaPairToContiguousBf16(low);
      dst_u4[1] = UnpackMmaPairToContiguousBf16(high);
    } else if constexpr (kCompileType == gguf_quant::kGgmlTypeQ5_K) {
      gguf_cuda::Q5KSubBlock16Stage st;
      uint4 low, high;
      gguf_cuda::LoadQ5KSubBlock16Stage<kAligned>(row_ptr, sb32_idx, half16, st);
      gguf_cuda::DecodeQ5KStageToBf16(st, low, high);
      dst_u4[0] = UnpackMmaPairToContiguousBf16(low);
      dst_u4[1] = UnpackMmaPairToContiguousBf16(high);
    } else if constexpr (kCompileType == kGgmlTypeIQ1_S || kCompileType == kGgmlTypeIQ3_S ||
                         kCompileType == kGgmlTypeIQ3_XXS) {
      float lo8[8], hi8[8];
      gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kCompileType>(row_ptr, p.ggml_type, sb32_idx, half16 * 2, s_lut, lo8);
      gguf_cuda::DecodeGgufSubBlock8SmemLutTpl<kCompileType>(row_ptr, p.ggml_type, sb32_idx, half16 * 2 + 1, s_lut, hi8);
      dst_u4[0] = gguf_cuda::PackFloat8ToBf16x2(lo8);
      dst_u4[1] = gguf_cuda::PackFloat8ToBf16x2(hi8);
    } else if constexpr (kCompileType == gguf_quant::kGgmlTypeQ6_K) {
      if ((p.k & 127) == 0) {
        break;  // Handled by vectorized 128-element SWAR loop below.
      }
      float w_vals[16];
      gguf_cuda::DecodeGgufSubBlock16Impl<kCompileType>(row_ptr, sb32_idx, half16, w_vals);
      float lo8[8], hi8[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        lo8[j] = w_vals[j];
        hi8[j] = w_vals[j + 8];
      }
      dst_u4[0] = gguf_cuda::PackFloat8ToBf16x2(lo8);
      dst_u4[1] = gguf_cuda::PackFloat8ToBf16x2(hi8);
    } else {
      float w_vals[16];
      gguf_cuda::DecodeGgufSubBlock16Impl<kCompileType>(row_ptr, sb32_idx, half16, w_vals);
      float lo8[8], hi8[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        lo8[j] = w_vals[j];
        hi8[j] = w_vals[j + 8];
      }
      dst_u4[0] = gguf_cuda::PackFloat8ToBf16x2(lo8);
      dst_u4[1] = gguf_cuda::PackFloat8ToBf16x2(hi8);
    }
  }
  if constexpr (kCompileType == gguf_quant::kGgmlTypeQ6_K) {
    if ((p.k & 127) == 0) {
      const int total_half128 = p.k >> 7;
      const int t = lane & 3;
      for (int h128 = (lane >> 2); h128 < total_half128; h128 += 8) {
        gguf_cuda::Q6KHalf128Stage<kAligned> st;
        gguf_cuda::LoadQ6KHalf128Stage<kAligned>(row_ptr, h128, t, st);
        __nv_bfloat16* base128 = dst_row + h128 * 128;
#pragma unroll
        for (int q_grp = 0; q_grp < 4; ++q_grp) {
          *reinterpret_cast<uint4*>(base128 + q_grp * 32 + t * 8) =
              gguf_cuda::DecodeQ6KHalf128GroupBf16x2<kAligned>(st, q_grp, t);
        }
      }
    }
  }
}

void LaunchMatMulPackedBf16PrefillDequant(
    cudaStream_t stream, const MatMulPackedParams& tile_params, __nv_bfloat16* scratch_w) {
  using namespace onnxruntime::contrib::gguf_quant;
  const dim3 grid(static_cast<unsigned int>((tile_params.n + 7) / 8));
  switch (tile_params.ggml_type) {
    case kGgmlTypeIQ2_XXS:
      if ((reinterpret_cast<uintptr_t>(tile_params.b_data) & 1u) == 0) {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeIQ2_XXS, true><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      } else {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeIQ2_XXS, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      }
      return;
    case kGgmlTypeNVFP4:
      if ((reinterpret_cast<uintptr_t>(tile_params.b_data) & 3u) == 0 && (tile_params.row_bytes & 3) == 0) {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeNVFP4, true><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      } else {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeNVFP4, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      }
      return;
    case kGgmlTypeQ8_0:
      if ((reinterpret_cast<uintptr_t>(tile_params.b_data) & 15u) == 0 && (tile_params.row_bytes & 15) == 0) {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeQ8_0, true><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      } else {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeQ8_0, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      }
      return;
    case kGgmlTypeQ6_K:
      if ((reinterpret_cast<uintptr_t>(tile_params.b_data) & 3u) == 0 && (tile_params.row_bytes & 3) == 0) {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeQ6_K, true><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      } else {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeQ6_K, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      }
      return;
    case kGgmlTypeQ4_K:
      MatMulPackedBf16DequantFastKernel<kGgmlTypeQ4_K, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      return;
    case kGgmlTypeQ5_K:
      if ((reinterpret_cast<uintptr_t>(tile_params.b_data) & 15u) == 0 && (tile_params.row_bytes & 15) == 0) {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeQ5_K, true><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      } else {
        MatMulPackedBf16DequantFastKernel<kGgmlTypeQ5_K, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      }
      return;
    case kGgmlTypeQ3_K:
      MatMulPackedBf16DequantFastKernel<kGgmlTypeQ3_K, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      return;
    case kGgmlTypeIQ4_XS:
      MatMulPackedBf16DequantFastKernel<kGgmlTypeIQ4_XS, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      return;
    case kGgmlTypeIQ3_S:
      MatMulPackedBf16DequantFastKernel<kGgmlTypeIQ3_S, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      return;
    case kGgmlTypeIQ3_XXS:
      MatMulPackedBf16DequantFastKernel<kGgmlTypeIQ3_XXS, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      return;
    case kGgmlTypeIQ1_S:
      MatMulPackedBf16DequantFastKernel<kGgmlTypeIQ1_S, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      return;
    case kGgmlTypeBF16:
      MatMulPackedBf16DequantFastKernel<kGgmlTypeBF16, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      return;
    case kGgmlTypePTQ1_0:
      MatMulPackedBf16DequantFastKernel<kGgmlTypePTQ1_0, false><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      return;
    default:
      MatMulPackedDequantKernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(tile_params, scratch_w);
      return;
  }
}

inline size_t Align256MatMulPacked(size_t v) { return (v + 255u) & ~size_t{255u}; }

inline bool CanUseQ8_0W8A8Prefill(const MatMulPackedParams& params, int64_t m) {
  constexpr int kW8A8MaxK = static_cast<int>(std::numeric_limits<int32_t>::max() / (127 * 127));
  return params.q8_w8a8_prefill && !params.is_capturing && (params.sm_arch == 120 || params.sm_arch == 89) &&
         params.is_bf16 && params.ggml_type == gguf_quant::kGgmlTypeQ8_0 && !params.fp32_prefill &&
         !params.output_float && !params.deterministic && params.global_scale == nullptr &&
         params.activation_type == 0 && m >= 512 && params.n % 16 == 0 && params.k % 64 == 0 &&
         params.k <= kW8A8MaxK && params.row_bytes == static_cast<int64_t>(params.k / 32) * 34 &&
         static_cast<int64_t>(params.n) * params.k <= 128LL * 1024 * 1024;
}

inline int GetQ8_0W8A8ChunkM(int n, int k, int64_t m) {
  constexpr size_t kMaxBufferBytes = 128u * 1024u * 1024u;
  const size_t max_row_bytes = std::max(static_cast<size_t>(n) * sizeof(int32_t), static_cast<size_t>(k));
  return static_cast<int>(std::min<int64_t>(m, kMaxBufferBytes / max_row_bytes));
}

__device__ __forceinline__ int Q8WordMaxAbs(uint32_t w) {
  int m = 0;
#pragma unroll
  for (int sh = 0; sh < 32; sh += 8) {
    int v = static_cast<int>(static_cast<int8_t>((w >> sh) & 0xFFu));
    v = v < 0 ? -v : v;
    if (v > m) m = v;
  }
  return m;
}

__device__ __forceinline__ uint32_t Q8RequantWord(uint32_t w, float factor) {
  auto q1 = [&](int sh) -> uint32_t {
    const float val = static_cast<float>(static_cast<int8_t>((w >> sh) & 0xFFu)) * factor;
    const int qi = __float2int_rn(val);
    const int8_t c = static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    return static_cast<uint32_t>(static_cast<uint8_t>(c));
  };
  return q1(0) | (q1(8) << 8) | (q1(16) << 16) | (q1(24) << 24);
}

// 1 warp per output row (4 warps / 128 threads per CTA): converts Q8_0 [N, K] into per-row symmetric INT8 [N, K] +
// FP32 row scales [N] in a single global read pass for K <= 4096 (up to 4 Q8_0 blocks/lane register-cached).
__global__ __launch_bounds__(128) void MatMulPackedQ8_0ToRowInt8Kernel(
    const uint8_t* __restrict__ b_data, int8_t* __restrict__ w_i8, float* __restrict__ w_scales,
    int n, int k, int64_t row_bytes) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= n) return;

  const int num_blocks = k >> 5;
  const uint8_t* row_ptr = b_data + static_cast<int64_t>(row) * row_bytes;
  const bool use_cache = (num_blocks <= 128);
  uint32_t cache_q[4][8];
  float cache_d[4];

  float local_max = 0.0f;
  bool local_nonfinite = false;
  int ci = 0;
  for (int b = lane; b < num_blocks; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<int64_t>(b) * 34;
    const float d = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(blk));
    if (!isfinite(d)) local_nonfinite = true;
    int bmax = 0;
    uint32_t qw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      qw[i] = gguf_cuda::ReadU32Unaligned2BDev(blk + 2 + i * 4);
      const int wm = Q8WordMaxAbs(qw[i]);
      if (wm > bmax) bmax = wm;
    }
    local_max = fmaxf(local_max, fabsf(d) * static_cast<float>(bmax));
    if (use_cache) {
      cache_d[ci] = d;
#pragma unroll
      for (int i = 0; i < 8; ++i) cache_q[ci][i] = qw[i];
      ++ci;
    }
  }
  const bool row_nonfinite = __any_sync(0xffffffffu, local_nonfinite);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  const bool valid = (!row_nonfinite && local_max > 0.0f && isfinite(local_max));
  if (lane == 0) {
    w_scales[row] = row_nonfinite ? __int_as_float(0x7fc00000) : (valid ? (local_max * (1.0f / 127.0f)) : 0.0f);
  }
  const float inv = valid ? (127.0f / local_max) : 0.0f;
  const bool inv_overflows = valid && !isfinite(inv);
  int8_t* dst_row = w_i8 + static_cast<int64_t>(row) * k;

  ci = 0;
  for (int b = lane; b < num_blocks; b += 32) {
    float d;
    uint32_t qw[8];
    if (use_cache) {
      d = cache_d[ci];
#pragma unroll
      for (int i = 0; i < 8; ++i) qw[i] = cache_q[ci][i];
      ++ci;
    } else {
      const uint8_t* blk = row_ptr + static_cast<int64_t>(b) * 34;
      d = gguf_cuda::Fp16ToFloatDev(gguf_cuda::ReadU16Dev(blk));
#pragma unroll
      for (int i = 0; i < 8; ++i) qw[i] = gguf_cuda::ReadU32Unaligned2BDev(blk + 2 + i * 4);
    }
    const float factor = valid ? (inv_overflows ? (__fdiv_rn(d, local_max) * 127.0f) : (d * inv)) : 0.0f;
    uint4 out0, out1;
    out0.x = Q8RequantWord(qw[0], factor);
    out0.y = Q8RequantWord(qw[1], factor);
    out0.z = Q8RequantWord(qw[2], factor);
    out0.w = Q8RequantWord(qw[3], factor);
    out1.x = Q8RequantWord(qw[4], factor);
    out1.y = Q8RequantWord(qw[5], factor);
    out1.z = Q8RequantWord(qw[6], factor);
    out1.w = Q8RequantWord(qw[7], factor);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row + static_cast<int64_t>(b) * 32);
    dst_u4[0] = out0;
    dst_u4[1] = out1;
  }
}

__global__ __launch_bounds__(256) void MatMulPackedQuantizeBf16RowsToInt8Kernel(
    const __nv_bfloat16* __restrict__ a, int8_t* __restrict__ a_i8, float* __restrict__ a_scales,
    int m, int k) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int vec_k = k >> 3;
  const uint4* a_row = reinterpret_cast<const uint4*>(a + static_cast<int64_t>(row) * k);

  __shared__ float sm[8];
  __shared__ int sm_nonfinite[8];

  float local_max = 0.0f;
  bool local_nonfinite = false;
  for (int v = tid; v < vec_k; v += 256) {
    const uint4 raw = a_row[v];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float lo = __uint_as_float((words[i] & 0xFFFFu) << 16);
      const float hi = __uint_as_float(words[i] & 0xFFFF0000u);
      if (!isfinite(lo) || !isfinite(hi)) local_nonfinite = true;
      local_max = fmaxf(local_max, fmaxf(fabsf(lo), fabsf(hi)));
    }
  }
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool warp_nonfinite = __any_sync(0xffffffffu, local_nonfinite);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) {
    sm[warp] = local_max;
    sm_nonfinite[warp] = warp_nonfinite ? 1 : 0;
  }
  __syncthreads();
  float row_max = 0.0f;
  if (warp == 0) {
    row_max = lane < 8 ? sm[lane] : 0.0f;
    const int nf = lane < 8 ? sm_nonfinite[lane] : 0;
    const bool any_nf = __any_sync(0xffffffffu, nf != 0);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));
    }
    if (lane == 0) {
      sm[0] = row_max;
      sm_nonfinite[0] = any_nf ? 1 : 0;
      const bool valid_row = (!any_nf && row_max > 0.0f && isfinite(row_max));
      a_scales[row] = any_nf ? __int_as_float(0x7fc00000) : (valid_row ? (row_max * (1.0f / 127.0f)) : 0.0f);
    }
  }
  __syncthreads();
  row_max = sm[0];
  const bool row_nonfinite = (sm_nonfinite[0] != 0);
  const bool valid = (!row_nonfinite && row_max > 0.0f && isfinite(row_max));
  const float inv = valid ? (127.0f / row_max) : 0.0f;
  const bool inv_overflows = valid && !isfinite(inv);

  uint2* out_row = reinterpret_cast<uint2*>(a_i8 + static_cast<int64_t>(row) * k);
  auto q_byte = [&](float f) -> uint32_t {
    if (!valid) return 0u;
    const int qi = __float2int_rn(inv_overflows ? (__fdiv_rn(f, row_max) * 127.0f) : (f * inv));
    const int8_t c = static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    return static_cast<uint32_t>(static_cast<uint8_t>(c));
  };
  for (int v = tid; v < vec_k; v += 256) {
    const uint4 raw = a_row[v];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t p0 = q_byte(__uint_as_float((words[0] & 0xFFFFu) << 16)) |
                  (q_byte(__uint_as_float(words[0] & 0xFFFF0000u)) << 8) |
                  (q_byte(__uint_as_float((words[1] & 0xFFFFu) << 16)) << 16) |
                  (q_byte(__uint_as_float(words[1] & 0xFFFF0000u)) << 24);
    uint32_t p1 = q_byte(__uint_as_float((words[2] & 0xFFFFu) << 16)) |
                  (q_byte(__uint_as_float(words[2] & 0xFFFF0000u)) << 8) |
                  (q_byte(__uint_as_float((words[3] & 0xFFFFu) << 16)) << 16) |
                  (q_byte(__uint_as_float(words[3] & 0xFFFF0000u)) << 24);
    out_row[v] = make_uint2(p0, p1);
  }
}

__global__ __launch_bounds__(256) void MatMulPackedDequantInt32ToBf16Kernel(
    const int32_t* __restrict__ c_i32, const float* __restrict__ a_scales,
    const float* __restrict__ w_scales, const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ b, __nv_bfloat16* __restrict__ out, int m, int n, int k, int64_t row_bytes) {
  const int n4 = n >> 2;
  const int64_t total = static_cast<int64_t>(m) * n4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / n4);
  const int col4 = static_cast<int>(idx - static_cast<int64_t>(row) * n4);
  const int4 acc = reinterpret_cast<const int4*>(c_i32)[idx];
  const float sa = __ldg(&a_scales[row]);
  const float4 sw = __ldg(reinterpret_cast<const float4*>(w_scales) + col4);
  const auto rescale = [&](int32_t value, float weight_scale, int col) {
    if (isfinite(sa) && isfinite(weight_scale)) {
      return (static_cast<float>(value) * weight_scale) * sa;
    }

    // Nonfinite rows/columns cannot be quantized: recompute this dot from the original BF16-rounded operands.
    const auto* a_row = a + static_cast<int64_t>(row) * k;
    const auto* b_row = b + static_cast<int64_t>(col) * row_bytes;
    float sum = 0.0f;
    for (int offset = 0; offset < k; offset += 8) {
      float weights[8];
      gguf_cuda::DecodeGgufSubBlock8Impl<gguf_quant::kGgmlTypeQ8_0>(b_row, offset / 32, offset % 32 / 8, weights);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float w = __bfloat162float(__float2bfloat16_rn(weights[j]));
        sum = fmaf(__bfloat162float(a_row[offset + j]), w, sum);
      }
    }
    return sum;
  };
  const int col = col4 * 4;
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(rescale(acc.x, sw.x, col), rescale(acc.y, sw.y, col + 1));
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(rescale(acc.z, sw.z, col + 2), rescale(acc.w, sw.w, col + 3));
  reinterpret_cast<uint2*>(out)[idx] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}

int GetMatMulPackedPrefillMaxN(const MatMulPackedParams& params) {
  if (params.fp32_prefill) return std::min(kMatMulPackedPrefillNTile, params.n);
  static const bool l2_tile_enabled = [] {
    const char* v = std::getenv("ORT_MATMUL_PACKED_L2_PREFILL_TILE");
    return v == nullptr || std::atoi(v) != 0;
  }();
  if (l2_tile_enabled && params.l2_cache_bytes >= (16 << 20)) {
    const int64_t l2_scratch_elems =
        (static_cast<int64_t>(params.l2_cache_bytes) * 2 / 3) / static_cast<int64_t>(sizeof(__nv_bfloat16));
    int64_t tile_n = (l2_scratch_elems / std::max(1, params.k)) & ~int64_t{255};
    tile_n = std::clamp<int64_t>(tile_n, 2048, 32768);
    return static_cast<int>(std::min<int64_t>(params.n, tile_n));
  }
  constexpr int64_t kMaxBf16ScratchElems = int64_t{18560} * 4096;
  const int64_t max_n = std::clamp<int64_t>(
      kMaxBf16ScratchElems / std::max(1, params.k), kMatMulPackedPrefillNTile, 32768);
  return static_cast<int>(std::min<int64_t>(params.n, max_n));
}

template <typename SrcT, typename DstT, typename RoundT = DstT>
__global__ void MatMulPackedCastTileKernel(
    const SrcT* src, DstT* dst, int columns, int src_stride, int dst_stride,
    const float* global_scale = nullptr, int activation_type = 0, float softcap = 0.0f) {
  const int row = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (col < columns) {
    const float sum = gguf_cuda::CudaTypeToFloat<SrcT>(src[static_cast<int64_t>(row) * src_stride + col]);
    dst[static_cast<int64_t>(row) * dst_stride + col] =
        FinalizeMatMulPackedScalar<RoundT, DstT>(sum, global_scale, activation_type, softcap);
  }
}

template <typename CudaT, typename OutT>
Status LaunchMatMulPackedFp32Prefill(
    cublasHandle_t cublas, cudaStream_t stream, const CudaT* a,
    const MatMulPackedParams& params, float* workspace, OutT* y, int m) {
  const int max_n = std::min(kMatMulPackedPrefillNTile, params.n);
  const int max_m = std::min(kMatMulPackedPrefillMTile, m);
  float* weights = workspace;
  float* activations = weights + static_cast<size_t>(SafeInt<size_t>(max_n) * params.k);
  float* output = activations + static_cast<size_t>(SafeInt<size_t>(max_m) * params.k);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  for (int n0 = 0; n0 < params.n;) {
    MatMulPackedParams tile_params = params;
    tile_params.n = std::min(max_n, params.n - n0);
    tile_params.b_data = params.b_data + static_cast<size_t>(SafeInt<size_t>(n0) * params.row_bytes);
    const dim3 weight_grid(static_cast<unsigned int>((tile_params.n + 7) / 8));
    MatMulPackedDequantKernel<float, CudaT><<<weight_grid, 256, 0, stream>>>(tile_params, weights);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
    for (int m0 = 0; m0 < m;) {
      const int tile_m = std::min(max_m, m - m0);
      const dim3 activation_grid((static_cast<unsigned int>(params.k) + 255) / 256,
                                 static_cast<unsigned int>(tile_m));
      MatMulPackedCastTileKernel<CudaT, float, float><<<activation_grid, 256, 0, stream>>>(
          a + static_cast<int64_t>(m0) * params.k, activations, params.k, params.k, params.k);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N, tile_params.n, tile_m, params.k,
          &alpha, weights, CUDA_R_32F, params.k, activations, CUDA_R_32F, params.k,
          &beta, output, CUDA_R_32F, tile_params.n, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      const dim3 output_grid((static_cast<unsigned int>(tile_params.n) + 255) / 256,
                             static_cast<unsigned int>(tile_m));
      MatMulPackedCastTileKernel<float, OutT, CudaT><<<output_grid, 256, 0, stream>>>(
          output, y + static_cast<int64_t>(m0) * params.n + n0, tile_params.n, tile_params.n, params.n,
          params.global_scale, params.activation_type, params.softcap);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      m0 += tile_m;
    }
    n0 += tile_params.n;
  }
  return Status::OK();
}

template <typename CudaT, int NR, int KW, int kCompileType, typename OutT = CudaT>
void LaunchMatMulPackedGemvByMWithNR(
    cudaStream_t stream,
    const CudaT* a,
    const MatMulPackedParams& params,
    OutT* y,
    int m) {
  constexpr int kWarpsPerBlock = 8;
  constexpr int kGroupsPerBlock = kWarpsPerBlock / KW;
  constexpr int kRowsPerBlock = kGroupsPerBlock * NR;
  const dim3 grid(static_cast<unsigned int>((params.n + kRowsPerBlock - 1) / kRowsPerBlock));
  const dim3 block(256);
  switch (m) {
    case 1:
      MatMulPackedGemvKernel<CudaT, 1, NR, KW, kCompileType, OutT><<<grid, block, 0, stream>>>(a, params, y, 1);
      return;
    case 2:
      MatMulPackedGemvKernel<CudaT, 2, NR, KW, kCompileType, OutT><<<grid, block, 0, stream>>>(a, params, y, 2);
      return;
    case 3:
      MatMulPackedGemvKernel<CudaT, 3, NR, KW, kCompileType, OutT><<<grid, block, 0, stream>>>(a, params, y, 3);
      return;
    case 4:
      MatMulPackedGemvKernel<CudaT, 4, NR, KW, kCompileType, OutT><<<grid, block, 0, stream>>>(a, params, y, 4);
      return;
    case 7:
      MatMulPackedGemvKernel<CudaT, 7, NR, KW, kCompileType, OutT><<<grid, block, 0, stream>>>(a, params, y, 7);
      return;
    case 8:
      MatMulPackedGemvKernel<CudaT, 8, NR, KW, kCompileType, OutT><<<grid, block, 0, stream>>>(a, params, y, 8);
      return;
    default:
      MatMulPackedGemvKernel<CudaT, 0, NR, KW, kCompileType, OutT><<<grid, block, 0, stream>>>(a, params, y, m);
      return;
  }
}

template <typename CudaT, int kCompileType, typename OutT = CudaT>
void LaunchMatMulPackedGemvByM(
    cudaStream_t stream,
    dim3 grid,
    const CudaT* a,
    const MatMulPackedParams& params,
    OutT* y,
    int m) {
  (void)grid;
  if (m == 1) {
    LaunchMatMulPackedGemvByMWithNR<CudaT, 1, 1, kCompileType, OutT>(stream, a, params, y, m);
    return;
  }
  if (params.n >= 512 && params.k >= 2560) {
    LaunchMatMulPackedGemvByMWithNR<CudaT, 2, 2, kCompileType, OutT>(stream, a, params, y, m);
    return;
  }
  LaunchMatMulPackedGemvByMWithNR<CudaT, 1, 1, kCompileType, OutT>(stream, a, params, y, m);
}

template <int KW, int MT, typename OutT = __nv_bfloat16>
void LaunchMatMulPackedBf16TcWarpKSplit(
    cudaStream_t stream,
    const __nv_bfloat16* a,
    const MatMulPackedParams& params,
    OutT* y,
    int m_int) {
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int kRowsPerBlock = MT * 16;
  const dim3 tc_grid(static_cast<unsigned int>((params.n + kRowsPerBlock - 1) / kRowsPerBlock));
  constexpr unsigned int kBlock = KW * 32;
  switch (params.ggml_type) {
    case kGgmlTypeQ8_0:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ8_0, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypeQ6_K:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ6_K, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypeQ5_K:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ5_K, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypeQ4_K:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ4_K, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypeQ3_K:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ3_K, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypeBF16:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeBF16, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypeIQ4_XS:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeIQ4_XS, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypeIQ3_S:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeIQ3_S, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypeIQ3_XXS:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeIQ3_XXS, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypeIQ1_S:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeIQ1_S, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    case kGgmlTypePTQ1_0:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypePTQ1_0, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
    default:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, -1, 32, false, false, false, OutT>
          <<<tc_grid, kBlock, 0, stream>>>(a, params, y, m_int);
      return;
  }
}

template <int KW, int MT, int kCompileType, typename OutT>
bool TryLaunchMatMulPackedChunk64PreloadPdl(
    cudaStream_t stream,
    const __nv_bfloat16* a,
    const MatMulPackedParams& params,
    OutT* y,
    int rows,
    bool aligned16) {
  static const bool enabled = [] {
    const char* v = std::getenv("ORT_MATMUL_PACKED_PRELOAD_PDL");
    return v == nullptr || std::atoi(v) != 0;
  }();
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_images;
  if (!enabled || !params.b_is_constant) return false;
  if constexpr (kCompileType == gguf_quant::kGgmlTypeQ8_0) {
    if (!aligned16 || !sm90_images.Get([](int device) {
          return onnxruntime::cuda::DeviceRunsSm90Kernels(
              device, MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kCompileType, 64, false, true, false, OutT, false, true>);
        })) {
      return false;
    }
  } else {
    if (!sm90_images.Get([](int device) {
          return onnxruntime::cuda::DeviceRunsSm90Kernels(
              device, MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kCompileType, 64, false, true, false, OutT, false, true>,
              MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kCompileType, 64, false, false, false, OutT, false, true>);
        })) {
      return false;
    }
  }
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned int>((params.n + MT * 16 - 1) / (MT * 16)));
  config.blockDim = dim3(KW * 32);
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  const cudaError_t err =
      aligned16 ? cudaLaunchKernelEx(
                      &config,
                      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kCompileType, 64, false, true, false, OutT, false, true>,
                      a, params, y, rows)
                : cudaLaunchKernelEx(
                      &config,
                      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kCompileType, 64, false, false, false, OutT, false, true>,
                      a, params, y, rows);
  if (err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  g_matmul_packed_pdl_launches.fetch_add(1, std::memory_order_relaxed);
  return true;
}

template <int KW, int MT, int kChunk, typename OutT = __nv_bfloat16>
void LaunchMatMulPackedBf16ContiguousK(
    cudaStream_t stream,
    const __nv_bfloat16* a,
    const MatMulPackedParams& params,
    OutT* y,
    int rows) {
  const dim3 grid(static_cast<unsigned int>((params.n + MT * 16 - 1) / (MT * 16)));
  using namespace onnxruntime::contrib::gguf_quant;
  switch (params.ggml_type) {
    case kGgmlTypeQ8_0: {
      const bool aligned16 = (reinterpret_cast<uintptr_t>(params.b_data) & 15u) == 0 && (params.row_bytes & 15) == 0;
      if constexpr (kChunk == 64) {
        if (TryLaunchMatMulPackedChunk64PreloadPdl<KW, MT, kGgmlTypeQ8_0, OutT>(
                stream, a, params, y, rows, aligned16)) {
          return;
        }
      }
      if (aligned16) {
        MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ8_0, kChunk, false, true, false, OutT>
            <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
        return;
      }
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ8_0, kChunk, false, false, false, OutT>
          <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
      return;
    }
    case kGgmlTypeIQ2_XXS:
      if ((reinterpret_cast<uintptr_t>(params.b_data) & 1u) == 0) {
        MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeIQ2_XXS, kChunk, false, true, false, OutT>
            <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
        return;
      }
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeIQ2_XXS, kChunk, false, false, false, OutT>
          <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
      return;
    case kGgmlTypeNVFP4:
      if ((reinterpret_cast<uintptr_t>(params.b_data) & 3u) == 0 && (params.row_bytes & 3) == 0) {
        if (rows == 8 && params.n % (MT * 16) == 0 &&
            (reinterpret_cast<uintptr_t>(a) & 15u) == 0 && params.k % 8 == 0) {
          MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeNVFP4, kChunk, true, false, true, OutT>
              <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
          return;
        }
        MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeNVFP4, kChunk, true, false, false, OutT>
            <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
        return;
      }
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeNVFP4, kChunk, false, false, false, OutT>
          <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
      return;
    case kGgmlTypeQ6_K:
      if ((reinterpret_cast<uintptr_t>(params.b_data) & 3u) == 0 && (params.row_bytes & 3) == 0) {
        MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ6_K, kChunk, false, true, false, OutT>
            <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
        return;
      }
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ6_K, kChunk, false, false, false, OutT>
          <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
      return;
    case kGgmlTypeQ5_K: {
      const bool aligned16 = (reinterpret_cast<uintptr_t>(params.b_data) & 15u) == 0 && (params.row_bytes & 15) == 0;
      if constexpr (kChunk == 64) {
        if (TryLaunchMatMulPackedChunk64PreloadPdl<KW, MT, kGgmlTypeQ5_K, OutT>(
                stream, a, params, y, rows, aligned16)) {
          return;
        }
      }
      if (aligned16) {
        MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ5_K, kChunk, false, true, false, OutT>
            <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
        return;
      }
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ5_K, kChunk, false, false, false, OutT>
          <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
      return;
    }
    case kGgmlTypeIQ4_XS:
      MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeIQ4_XS, kChunk, false, false, false, OutT>
          <<<grid, KW * 32, 0, stream>>>(a, params, y, rows);
      return;
    default:
      ORT_THROW("MatMulPacked contiguous-K kernel does not support packed_type=", params.ggml_type);
  }
}

// Q6_K-only launch of the contiguous-K tensor-core kernel (KW warps, MT 16-row tiles per CTA).
template <int KW, int MT, typename OutT = __nv_bfloat16>
void LaunchMatMulPackedQ6KContiguousK(cudaStream_t stream, const __nv_bfloat16* a, const MatMulPackedParams& params,
                                      OutT* y, int rows) {
  using namespace onnxruntime::contrib::gguf_quant;
  const dim3 grid(static_cast<unsigned int>((params.n + MT * 16 - 1) / (MT * 16)));
  if ((reinterpret_cast<uintptr_t>(params.b_data) & 3u) == 0 && (params.row_bytes & 3) == 0) {
    MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ6_K, 128, false, true, false, OutT><<<grid, KW * 32, 0, stream>>>(
        a, params, y, rows);
  } else {
    MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ6_K, 128, false, false, false, OutT><<<grid, KW * 32, 0, stream>>>(
        a, params, y, rows);
  }
}

// ORT_MATMUL_PACKED_Q6K_PDL (default 1): run the <20, 1> Q6_K launch as matmul_packed_q6k_pdl::Q6KNarrowKernel, which
// issues all weight loads before waiting for the producer kernel (programmatic dependent launch) and gives
// bit-identical outputs. It applies only to a constant B, which no kernel of the run writes. Returns false (launching
// nothing) when B is not constant or the current device or its loaded image lacks sm_90 support.
template <typename OutT = __nv_bfloat16>
bool LaunchMatMulPackedQ6KNarrowPdl(cudaStream_t stream, const __nv_bfloat16* a, const MatMulPackedParams& params,
                                    OutT* y, int rows) {
  namespace q6 = matmul_packed_q6k_pdl;
  static const bool enabled = [] {
    const char* v = std::getenv("ORT_MATMUL_PACKED_Q6K_PDL");
    return v == nullptr || std::atoi(v) != 0;
  }();
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_images;
  // The fallback distributes remainder 32-element groups across warps rather than whole halves.
  if (!enabled || !params.b_is_constant || !q6::Supports(params.k, params.n) ||
      ((params.k / 128) % q6::kWarps) != 0 ||
      !sm90_images.Get([](int device) {
        return onnxruntime::cuda::DeviceRunsSm90Kernels(device, q6::Q6KNarrowKernel<true, OutT>,
                                                        q6::Q6KNarrowKernel<false, OutT>);
      })) {
    return false;
  }
  const q6::Params p{
      params.b_data, params.global_scale, params.row_bytes, params.k, params.n, params.activation_type, params.softcap};
  const bool aligned = (reinterpret_cast<uintptr_t>(params.b_data) & 3u) == 0 && (params.row_bytes & 3) == 0;
  if (q6::Launch<OutT>(stream, a, p, y, rows, aligned) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  g_matmul_packed_pdl_launches.fetch_add(1, std::memory_order_relaxed);
  return true;
}

// ORT_MATMUL_PACKED_Q6K_WIDE_PDL:
//   1 (default): bit-identical <KW, MT> PDL (32 rows/CTA when MT=2, 2x weight MLP + 2x activation reuse)
//   2: bit-identical <KW, 1> PDL (16 rows/CTA)
//   0: off (legacy non-PDL)
template <int KW = 4, int MT = 2, typename OutT = __nv_bfloat16>
bool LaunchMatMulPackedQ6KWidePdl(cudaStream_t stream, const __nv_bfloat16* a, const MatMulPackedParams& params,
                                  OutT* y, int rows) {
  namespace q6 = matmul_packed_q6k_pdl;
  static const int mode = [] {
    const char* v = std::getenv("ORT_MATMUL_PACKED_Q6K_WIDE_PDL");
    return v != nullptr ? std::atoi(v) : 1;
  }();
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_images;
  // Match the fallback's warp reduction partition for incomplete groups.
  if (mode == 0 || !params.b_is_constant || (params.k % 128) != 0 ||
      ((params.k / 128) % KW) != 0 ||
      !sm90_images.Get([](int device) {
        return onnxruntime::cuda::DeviceRunsSm90Kernels(
            device, q6::Q6KWidePdlKernel<true, KW, MT, OutT>, q6::Q6KWidePdlKernel<false, KW, MT, OutT>,
            q6::Q6KWidePdlKernel<true, KW, 1, OutT>, q6::Q6KWidePdlKernel<false, KW, 1, OutT>);
      })) {
    return false;
  }
  const q6::Params p{
      params.b_data, params.global_scale, params.row_bytes, params.k, params.n, params.activation_type, params.softcap};
  const bool aligned = (reinterpret_cast<uintptr_t>(params.b_data) & 3u) == 0 && (params.row_bytes & 3) == 0;
  const cudaError_t err = (mode == 2) ? q6::LaunchWide<KW, 1, OutT>(stream, a, p, y, rows, aligned)
                                      : q6::LaunchWide<KW, MT, OutT>(stream, a, p, y, rows, aligned);
  if (err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  g_matmul_packed_pdl_launches.fetch_add(1, std::memory_order_relaxed);
  return true;
}

// The Q8_0 <16, 1, 64> decode launch (the shared-expert down projection) captured directly behind the MoEPacked wait
// kernel: launched with programmatic dependent launch in compute-first mode, it computes during the CPU expert wait and
// only stores after it. ORT_MATMUL_PACKED_COMPUTE_FIRST=0 disables it. Returns false when not applicable.
template <typename OutT>
bool LaunchMatMulPackedQ8ComputeFirst(cudaStream_t stream, const __nv_bfloat16* a, const MatMulPackedParams& params,
                                      OutT* y, int rows) {
  using namespace onnxruntime::contrib::gguf_quant;
  constexpr int KW = 16;
  constexpr int MT = 1;
  static const bool enabled = [] {
    const char* v = std::getenv("ORT_MATMUL_PACKED_COMPUTE_FIRST");
    return v == nullptr || std::atoi(v) != 0;
  }();
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_images;
  if (!enabled || params.ggml_type != kGgmlTypeQ8_0 || !sm90_images.Get([](int device) {
        return onnxruntime::cuda::DeviceRunsSm90Kernels(
            device, MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ8_0, 64, false, false, false, OutT, true>,
            MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ8_0, 64, false, true, false, OutT, true>);
      }) ||
      !DirectlyFollowsMoEPackedWait(stream, a, static_cast<size_t>(rows) * params.k * sizeof(__nv_bfloat16))) {
    return false;
  }
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned int>((params.n + MT * 16 - 1) / (MT * 16)));
  config.blockDim = dim3(KW * 32);
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  const bool aligned = (reinterpret_cast<uintptr_t>(params.b_data) & 15u) == 0 && (params.row_bytes & 15) == 0;
  const cudaError_t err =
      aligned ? cudaLaunchKernelEx(
                    &config,
                    MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ8_0, 64, false, true, false, OutT, true>,
                    a, params, y, rows)
              : cudaLaunchKernelEx(
                    &config,
                    MatMulPackedBf16TcWarpKSplitKernel<KW, MT, kGgmlTypeQ8_0, 64, false, false, false, OutT, true>,
                    a, params, y, rows);
  if (err != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  g_matmul_packed_pdl_launches.fetch_add(1, std::memory_order_relaxed);
  return true;
}

template <typename CudaT, typename OutT = CudaT>
Status DispatchMatMulPackedCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool is_bf16,
    const CudaT* a,
    const MatMulPackedParams& params,
    void* scratch_w,
    OutT* y,
    int64_t m) {
  ORT_RETURN_IF_NOT(params.k > 0 && params.k <= kMatMulPackedMaxDimension &&
                        params.n > 0 && params.n <= kMatMulPackedMaxDimension &&
                        m >= 0 && m <= std::numeric_limits<int>::max(),
                    "MatMulPacked dimensions exceed the supported CUDA index range");
  if (m == 0) return Status::OK();
  ORT_RETURN_IF_NOT((params.k % 32) == 0, "MatMulPacked requires K to be a multiple of 32");

  size_t ptq1_ws_bytes = 0;
  if (matmul_packed_ptq1::GetPtq1FastWorkspaceBytes(params, m, ptq1_ws_bytes) ||
      matmul_packed_ptq1::CanUseQ4_0TcGemv(params, m)) {
    return matmul_packed_ptq1::LaunchMatMulPackedPtq1OrQ4Fast(
        stream, is_bf16, a, params, scratch_w, y, static_cast<int>(m));
  }
  ORT_RETURN_IF_NOT(params.input_hadamard_block == 0,
                    "MatMulPacked: only the PTQ1_0 fast path applies the input Hadamard in its quantizer");

  if (m <= 8) {
    using namespace onnxruntime::contrib::gguf_quant;
    const int m_int = static_cast<int>(m);

    if constexpr (std::is_same_v<CudaT, __nv_bfloat16> || std::is_same_v<CudaT, __half>) {
      // Keep the high-occupancy few-row GEMV for N <= 256 even when allow_unrounded_gemv=0 by rounding F16 weights to
      // BF16 in registers (matching M > 8 cuBLAS BF16 GEMM without falling back to the underfilled generic path).
      if (params.ggml_type == kGgmlTypeF16 && params.n <= 256) {
        if constexpr (std::is_same_v<CudaT, __nv_bfloat16>) {
          if (!params.allow_unrounded_gemv) {
            LaunchMatMulPackedFewRowGemv<CudaT, OutT, __half, /*kRoundWeightToBf16=*/true>(stream, a, params, y, m_int);
            return CUDA_CALL(cudaGetLastError());
          }
        }
        LaunchMatMulPackedFewRowGemv<CudaT, OutT, __half, /*kRoundWeightToBf16=*/false>(stream, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
      }
    }

    if constexpr (std::is_same<CudaT, __nv_bfloat16>::value) {
      if (params.bf16_tc_supported && !params.allow_unrounded_gemv &&
          params.ggml_type == kGgmlTypeQ6_K && (params.k % 128) == 0) {
        // Below the LM-head width, choose the warps per CTA from the CTA count (one 16-row tile each): wide outputs
        // (640+ CTAs) run 4 warps that each stream several 128-weight halves, narrow ones (<= 200 CTAs, fewer than
        // two per SM) run 20 warps so that the K split still keeps every SM busy.
        if (params.n < 32768) {
          const int ctas = (params.n + 15) / 16;
          if (ctas >= 640) {
            if (!LaunchMatMulPackedQ6KWidePdl<4, 2, OutT>(stream, a, params, y, m_int)) {
              LaunchMatMulPackedQ6KContiguousK<4, 1, OutT>(stream, a, params, y, m_int);
            }
            return CUDA_CALL(cudaGetLastError());
          }
          if (ctas <= 200) {
            if (!LaunchMatMulPackedQ6KNarrowPdl<OutT>(stream, a, params, y, m_int)) {
              LaunchMatMulPackedQ6KContiguousK<20, 1, OutT>(stream, a, params, y, m_int);
            }
            return CUDA_CALL(cudaGetLastError());
          }
        }
        const int num_halves = params.k >> 7;
        if ((num_halves % 10) == 0) {
          if (params.n >= 32768) {
            if (!LaunchMatMulPackedQ6KWidePdl<10, 2, OutT>(stream, a, params, y, m_int)) {
              LaunchMatMulPackedBf16ContiguousK<10, 2, 128, OutT>(stream, a, params, y, m_int);
            }
          } else {
            LaunchMatMulPackedBf16ContiguousK<10, 1, 128, OutT>(stream, a, params, y, m_int);
          }
        } else if ((num_halves % 8) == 0) {
          if (params.n >= 32768) {
            if (!LaunchMatMulPackedQ6KWidePdl<8, 2, OutT>(stream, a, params, y, m_int)) {
              LaunchMatMulPackedBf16ContiguousK<8, 2, 128, OutT>(stream, a, params, y, m_int);
            }
          } else {
            LaunchMatMulPackedBf16ContiguousK<8, 1, 128, OutT>(stream, a, params, y, m_int);
          }
        } else if (num_halves >= 8) {
          if (params.n >= 32768) {
            if (!LaunchMatMulPackedQ6KWidePdl<8, 2, OutT>(stream, a, params, y, m_int)) {
              LaunchMatMulPackedBf16ContiguousK<8, 1, 128, OutT>(stream, a, params, y, m_int);
            }
          } else {
            LaunchMatMulPackedBf16ContiguousK<8, 1, 128, OutT>(stream, a, params, y, m_int);
          }
        } else if (params.n <= 2560) {
          LaunchMatMulPackedBf16ContiguousK<4, 1, 128, OutT>(stream, a, params, y, m_int);
        } else {
          LaunchMatMulPackedBf16ContiguousK<4, 2, 128, OutT>(stream, a, params, y, m_int);
        }
        return CUDA_CALL(cudaGetLastError());
      }
      if (params.bf16_tc_supported && !params.allow_unrounded_gemv && params.k % 64 == 0 &&
          (params.ggml_type == kGgmlTypeQ8_0 || params.ggml_type == kGgmlTypeQ5_K ||
           params.ggml_type == kGgmlTypeIQ4_XS || params.ggml_type == kGgmlTypeIQ2_XXS ||
           params.ggml_type == kGgmlTypeNVFP4)) {
        const bool wide = params.ggml_type == kGgmlTypeNVFP4 && params.k % 128 == 0;
        const bool use_mt2_large_n =
            (params.ggml_type == kGgmlTypeQ8_0 || params.ggml_type == kGgmlTypeQ5_K);
        if (params.n >= 65536) {
          if (wide)
            LaunchMatMulPackedBf16ContiguousK<8, 4, 128, OutT>(stream, a, params, y, m_int);
          else if (use_mt2_large_n)
            LaunchMatMulPackedBf16ContiguousK<8, 2, 64, OutT>(stream, a, params, y, m_int);
          else
            LaunchMatMulPackedBf16ContiguousK<8, 4, 64, OutT>(stream, a, params, y, m_int);
        } else if (params.n >= 32768) {
          if (wide)
            LaunchMatMulPackedBf16ContiguousK<8, 2, 128, OutT>(stream, a, params, y, m_int);
          else
            LaunchMatMulPackedBf16ContiguousK<8, 2, 64, OutT>(stream, a, params, y, m_int);
        } else if (params.n >= 8192) {
          if (wide)
            LaunchMatMulPackedBf16ContiguousK<8, 1, 128, OutT>(stream, a, params, y, m_int);
          else if (params.ggml_type == kGgmlTypeQ8_0)
            LaunchMatMulPackedBf16ContiguousK<8, 2, 64, OutT>(stream, a, params, y, m_int);
          else
            LaunchMatMulPackedBf16ContiguousK<8, 1, 64, OutT>(stream, a, params, y, m_int);
        } else {
          if (wide) {
            LaunchMatMulPackedBf16ContiguousK<16, 1, 128, OutT>(stream, a, params, y, m_int);
          } else if (!LaunchMatMulPackedQ8ComputeFirst<OutT>(stream, a, params, y, m_int)) {
            LaunchMatMulPackedBf16ContiguousK<16, 1, 64, OutT>(stream, a, params, y, m_int);
          }
        }
        return CUDA_CALL(cudaGetLastError());
      }
      if (params.ggml_type == kGgmlTypeBF16 && params.n <= 256 && (params.k & 7) == 0 && m_int <= 8) {
        LaunchMatMulPackedFewRowGemv<CudaT, OutT, __nv_bfloat16>(stream, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
      }
      if ((params.n >= kMatMulPackedBf16TcMinN || !params.allow_unrounded_gemv) &&
          params.bf16_tc_supported) {
        if ((params.k >> 5) >= 8) {
          LaunchMatMulPackedBf16TcWarpKSplit<8, 1, OutT>(stream, a, params, y, m_int);
        } else if (params.n <= 2560) {
          LaunchMatMulPackedBf16TcWarpKSplit<4, 1, OutT>(stream, a, params, y, m_int);
        } else {
          LaunchMatMulPackedBf16TcWarpKSplit<4, 2, OutT>(stream, a, params, y, m_int);
        }
        return CUDA_CALL(cudaGetLastError());
      }
    }

    constexpr int kWarpsPerBlock = 8;
    const dim3 grid(static_cast<unsigned int>((params.n + kWarpsPerBlock - 1) / kWarpsPerBlock));

    switch (params.ggml_type) {
      case kGgmlTypeQ4_0:
        LaunchMatMulPackedGemvByM<CudaT, kGgmlTypeQ4_0, OutT>(stream, grid, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
      case kGgmlTypeQ8_0:
        LaunchMatMulPackedGemvByM<CudaT, kGgmlTypeQ8_0, OutT>(stream, grid, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
      case kGgmlTypeQ6_K:
        LaunchMatMulPackedGemvByM<CudaT, kGgmlTypeQ6_K, OutT>(stream, grid, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
      case kGgmlTypeQ5_K:
        LaunchMatMulPackedGemvByM<CudaT, kGgmlTypeQ5_K, OutT>(stream, grid, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
      case kGgmlTypeIQ4_XS:
        LaunchMatMulPackedGemvByM<CudaT, kGgmlTypeIQ4_XS, OutT>(stream, grid, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
      case kGgmlTypeBF16:
        LaunchMatMulPackedGemvByM<CudaT, kGgmlTypeBF16, OutT>(stream, grid, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
      case kGgmlTypePTQ1_0:
        LaunchMatMulPackedGemvByM<CudaT, kGgmlTypePTQ1_0, OutT>(stream, grid, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
      default:
        LaunchMatMulPackedGemvByM<CudaT, -1, OutT>(stream, grid, a, params, y, m_int);
        return CUDA_CALL(cudaGetLastError());
    }
  }

  if constexpr (std::is_same_v<CudaT, __nv_bfloat16>) {
#if defined(COMPILE_HOPPER_TMA_GEMMS)
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
      if (CanUseMatMulPackedBf16Sm90Wgmma(params, m)) {
        return CUDA_CALL(LaunchMatMulPackedBf16Sm90WgmmaCuda(
            stream, a, params, static_cast<float*>(scratch_w), y, static_cast<int>(m)));
      }
    }
#endif
    MatMulPackedParams multi_m_params = params;
    multi_m_params.is_bf16 = true;
    if (CanUseMatMulPackedBf16TcMultiM(multi_m_params, m)) {
      const int m_int = static_cast<int>(m);
      const int num_q6k_halves = params.k >> 7;
      const bool use_kw10_q6k =
          params.ggml_type == gguf_quant::kGgmlTypeQ6_K && params.n < 4096 &&
          num_q6k_halves >= 10 && (num_q6k_halves % 10) == 0;
      const bool use_kw8 = (params.n < 4096) && ((params.k >> 5) >= 8);
      if (m_int <= 16) {
        if (use_kw10_q6k) {
          LaunchMatMulPackedBf16TcMultiM<10, 2, OutT>(stream, a, params, y, m_int);
        } else if (use_kw8) {
          LaunchMatMulPackedBf16TcMultiM<8, 2, OutT>(stream, a, params, y, m_int);
        } else {
          LaunchMatMulPackedBf16TcMultiM<4, 2, OutT>(stream, a, params, y, m_int);
        }
      } else {
        if (use_kw10_q6k) {
          LaunchMatMulPackedBf16TcMultiM<10, 4, OutT>(stream, a, params, y, m_int);
        } else if (use_kw8) {
          LaunchMatMulPackedBf16TcMultiM<8, 4, OutT>(stream, a, params, y, m_int);
        } else {
          LaunchMatMulPackedBf16TcMultiM<4, 4, OutT>(stream, a, params, y, m_int);
        }
      }
      return CUDA_CALL(cudaGetLastError());
    }
  }

  if constexpr (std::is_same_v<CudaT, half>) {
    if (params.fp32_prefill) {
      ORT_RETURN_IF_NOT(scratch_w != nullptr, "MatMulPacked prefill requires non-null scratch_w");
      return LaunchMatMulPackedFp32Prefill<half, OutT>(
          cublas, stream, a, params, static_cast<float*>(scratch_w), y, static_cast<int>(m));
    }
  }

  if constexpr (std::is_same_v<CudaT, __nv_bfloat16> && std::is_same_v<OutT, __nv_bfloat16>) {
    if (CanUseQ8_0W8A8Prefill(params, m) && scratch_w != nullptr &&
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0 && (reinterpret_cast<uintptr_t>(y) & 7u) == 0) {
      {
        const int n = params.n;
        const int k = params.k;
        const int m_int = static_cast<int>(m);
        const int chunk_m = GetQ8_0W8A8ChunkM(n, k, m);
        const size_t w_i8_bytes = Align256MatMulPacked(static_cast<size_t>(n) * k);
        const size_t w_sc_bytes = Align256MatMulPacked(static_cast<size_t>(n) * sizeof(float));
        const size_t a_i8_bytes = Align256MatMulPacked(static_cast<size_t>(chunk_m) * k);
        const size_t a_sc_bytes = Align256MatMulPacked(static_cast<size_t>(chunk_m) * sizeof(float));
        uint8_t* base = static_cast<uint8_t*>(scratch_w);
        int8_t* w_i8 = reinterpret_cast<int8_t*>(base);
        float* w_scales = reinterpret_cast<float*>(base + w_i8_bytes);
        int8_t* a_i8 = reinterpret_cast<int8_t*>(base + w_i8_bytes + w_sc_bytes);
        float* a_scales = reinterpret_cast<float*>(base + w_i8_bytes + w_sc_bytes + a_i8_bytes);
        int32_t* c_i32 = reinterpret_cast<int32_t*>(base + w_i8_bytes + w_sc_bytes + a_i8_bytes + a_sc_bytes);

        MatMulPackedQ8_0ToRowInt8Kernel<<<static_cast<unsigned int>((n + 3) / 4), 128, 0, stream>>>(
            params.b_data, w_i8, w_scales, n, k, params.row_bytes);
        ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

        const int32_t i1 = 1;
        const int32_t i0 = 0;
        for (int row0 = 0; row0 < m_int; row0 += chunk_m) {
          const int cur_m = std::min(chunk_m, m_int - row0);
          const __nv_bfloat16* a_chunk = a + static_cast<int64_t>(row0) * k;
          __nv_bfloat16* y_chunk = y + static_cast<int64_t>(row0) * n;
          MatMulPackedQuantizeBf16RowsToInt8Kernel<<<static_cast<unsigned int>(cur_m), 256, 0, stream>>>(
              a_chunk, a_i8, a_scales, cur_m, k);
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
          CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
              cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, cur_m, k, &i1,
              w_i8, CUDA_R_8I, k, a_i8, CUDA_R_8I, k, &i0,
              c_i32, CUDA_R_32I, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
          const int64_t total_n4 = static_cast<int64_t>(cur_m) * (n >> 2);
          MatMulPackedDequantInt32ToBf16Kernel<<<static_cast<unsigned int>((total_n4 + 255) / 256), 256, 0, stream>>>(
              c_i32, a_scales, w_scales, a_chunk, params.b_data, y_chunk, cur_m, n, k, params.row_bytes);
          ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
        }
        return Status::OK();
      }
    }
  }

  // BF16 weights with BF16 activations and F16 weights with FP16 activations already have A's dtype, so cuBLAS reads them
  // in place instead of after an identity dequantization.
  const bool direct_bf16_weights =
      params.b_data != nullptr && (reinterpret_cast<uintptr_t>(params.b_data) & 15u) == 0 &&
      ((std::is_same_v<CudaT, __nv_bfloat16> && params.ggml_type == gguf_quant::kGgmlTypeBF16) ||
       (std::is_same_v<CudaT, half> && params.ggml_type == gguf_quant::kGgmlTypeF16));
  ORT_RETURN_IF_NOT((direct_bf16_weights && params.global_scale == nullptr) || scratch_w != nullptr,
                    "MatMulPacked prefill requires non-null scratch_w");

  // FP32 compute alone still permits FP16/BF16 split-K reductions.
  cublasMath_t previous_math_mode = CUBLAS_DEFAULT_MATH;
  CUBLAS_RETURN_IF_ERROR(cublasGetMathMode(cublas, &previous_math_mode));
  const auto math_mode = static_cast<cublasMath_t>(
      previous_math_mode | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
  if (math_mode != previous_math_mode) {
    CUBLAS_RETURN_IF_ERROR(cublasSetMathMode(cublas, math_mode));
  }
  auto restore_math_mode = gsl::finally([cublas, math_mode, previous_math_mode]() {
    if (math_mode != previous_math_mode) {
      ORT_IGNORE_RETURN_VALUE(CUBLAS_CALL(cublasSetMathMode(cublas, previous_math_mode)));
    }
  });

  const int max_tile_n = direct_bf16_weights ? params.n : GetMatMulPackedPrefillMaxN(params);
  float* d_zero = nullptr;
  cublasPointerMode_t previous_ptr_mode = CUBLAS_POINTER_MODE_HOST;
  bool using_device_ptr_mode = false;
  if (params.global_scale != nullptr) {
    d_zero = reinterpret_cast<float*>(
        static_cast<CudaT*>(scratch_w) +
        (direct_bf16_weights ? size_t{0} : static_cast<size_t>(SafeInt<size_t>(max_tile_n) * params.k)));
    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(d_zero, 0, sizeof(float), stream));
    CUBLAS_RETURN_IF_ERROR(cublasGetPointerMode(cublas, &previous_ptr_mode));
    if (previous_ptr_mode != CUBLAS_POINTER_MODE_DEVICE) {
      CUBLAS_RETURN_IF_ERROR(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE));
      using_device_ptr_mode = true;
    }
  }
  auto restore_ptr_mode = gsl::finally([cublas, using_device_ptr_mode, previous_ptr_mode]() {
    if (using_device_ptr_mode) {
      ORT_IGNORE_RETURN_VALUE(CUBLAS_CALL(cublasSetPointerMode(cublas, previous_ptr_mode)));
    }
  });

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const float* alpha_ptr = params.global_scale ? params.global_scale : &alpha;
  const float* beta_ptr = params.global_scale ? d_zero : &beta;
  const cudaDataType_t data_type = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
  const cudaDataType_t out_data_type = std::is_same_v<OutT, float> ? CUDA_R_32F : data_type;
  Status gemm_status = Status::OK();
  for (int n0 = 0; n0 < params.n;) {
    MatMulPackedParams tile_params = params;
    tile_params.n = std::min(max_tile_n, params.n - n0);
    tile_params.b_data = params.b_data + static_cast<size_t>(SafeInt<size_t>(n0) * params.row_bytes);
    const void* w_gemm = scratch_w;
    if (direct_bf16_weights) {
      w_gemm = tile_params.b_data;
    } else if constexpr (std::is_same_v<CudaT, __nv_bfloat16>) {
      LaunchMatMulPackedBf16PrefillDequant(stream, tile_params, static_cast<__nv_bfloat16*>(scratch_w));
      gemm_status = CUDA_CALL(cudaGetLastError());
    } else {
      const dim3 grid(static_cast<unsigned int>((tile_params.n + 7) / 8));
      if (tile_params.ggml_type == gguf_quant::kGgmlTypePTQ1_0) {
        MatMulPackedDequantKernel<CudaT, CudaT, gguf_quant::kGgmlTypePTQ1_0>
            <<<grid, 256, 0, stream>>>(tile_params, static_cast<CudaT*>(scratch_w));
      } else {
        MatMulPackedDequantKernel<CudaT><<<grid, 256, 0, stream>>>(tile_params, static_cast<CudaT*>(scratch_w));
      }
      gemm_status = CUDA_CALL(cudaGetLastError());
    }
    if (!gemm_status.IsOK()) break;

    // Column-major [N, M] is row-major [M, N]; retain the full N leading dimension for every tile.
    gemm_status = CUBLAS_CALL(cublasGemmEx(
        cublas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        tile_params.n,
        static_cast<int>(m),
        params.k,
        alpha_ptr,
        w_gemm,
        data_type,
        params.k,
        a,
        data_type,
        params.k,
        beta_ptr,
        y + n0,
        out_data_type,
        params.n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (!gemm_status.IsOK()) break;
    if (params.activation_type != 0) {
      // gridDim.y is limited to 65535, so apply the epilogue in row slices.
      constexpr int64_t kMaxGridRows = 65535;
      for (int64_t m0 = 0; m0 < m && gemm_status.IsOK(); m0 += kMaxGridRows) {
        const dim3 output_grid((static_cast<unsigned int>(tile_params.n) + 255) / 256,
                               static_cast<unsigned int>(std::min<int64_t>(kMaxGridRows, m - m0)));
        OutT* tile_y = y + m0 * params.n + n0;
        MatMulPackedCastTileKernel<OutT, OutT, CudaT><<<output_grid, 256, 0, stream>>>(
            tile_y, tile_y, tile_params.n, params.n, params.n, nullptr, params.activation_type, params.softcap);
        gemm_status = CUDA_CALL(cudaGetLastError());
      }
      if (!gemm_status.IsOK()) break;
    }
    n0 += tile_params.n;
  }
  return gemm_status;
}

}  // namespace

Status GetMatMulPackedWorkspaceBytes(const MatMulPackedParams& params, int64_t m, size_t& workspace_bytes) {
  ORT_RETURN_IF_NOT(params.k > 0 && params.k <= kMatMulPackedMaxDimension &&
                        params.n > 0 && params.n <= kMatMulPackedMaxDimension &&
                        m >= 0 && m <= std::numeric_limits<int>::max(),
                    "MatMulPacked workspace parameters exceed the supported range");
  if (matmul_packed_ptq1::GetPtq1FastWorkspaceBytes(params, m, workspace_bytes)) {
    return Status::OK();
  }
#if defined(COMPILE_HOPPER_TMA_GEMMS)
  if (CanUseMatMulPackedBf16Sm90Wgmma(params, m)) {
    const int split_k = GetMatMulPackedSm90SplitK(params.k, params.n);
    if (split_k == 1) {
      workspace_bytes = 0;
      return Status::OK();
    }
    const SafeInt<size_t> count = SafeInt<size_t>(split_k) * m * params.n;
    ORT_RETURN_IF_NOT(IAllocator::CalcMemSizeForArray(count, sizeof(float), &workspace_bytes) &&
                          workspace_bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()),
                      "MatMulPacked split-K workspace byte size exceeds the supported address range");
    return Status::OK();
  }
#endif
  if (m <= 8 || CanUseMatMulPackedBf16TcMultiM(params, m) ||
      (!params.fp32_prefill &&
       ((params.is_bf16 && params.ggml_type == gguf_quant::kGgmlTypeBF16) ||
        (!params.is_bf16 && params.ggml_type == gguf_quant::kGgmlTypeF16)) &&
       params.global_scale == nullptr && params.b_data != nullptr &&
       (reinterpret_cast<uintptr_t>(params.b_data) & 15u) == 0)) {
    workspace_bytes = 0;
    return Status::OK();
  }
  const size_t tile_n = static_cast<size_t>(GetMatMulPackedPrefillMaxN(params));
  const size_t tile_m = std::min<int64_t>(kMatMulPackedPrefillMTile, m);
  SafeInt<size_t> count = SafeInt<size_t>(tile_n) * params.k;
  if (params.fp32_prefill) {
    count += SafeInt<size_t>(tile_m) * params.k;
    count += SafeInt<size_t>(tile_m) * tile_n;
  }
  const size_t element_bytes = params.fp32_prefill ? sizeof(float) : sizeof(uint16_t);
  if (params.global_scale && !params.fp32_prefill) {
    count += 16;
  }
  ORT_RETURN_IF_NOT(IAllocator::CalcMemSizeForArray(count, element_bytes, &workspace_bytes) &&
                        workspace_bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()),
                    "MatMulPacked workspace byte size exceeds the supported address range");
  if (CanUseQ8_0W8A8Prefill(params, m)) {
    const int chunk_m = GetQ8_0W8A8ChunkM(params.n, params.k, m);
    const size_t w8a8_bytes =
        Align256MatMulPacked(static_cast<size_t>(params.n) * params.k) +
        Align256MatMulPacked(static_cast<size_t>(params.n) * sizeof(float)) +
        Align256MatMulPacked(static_cast<size_t>(chunk_m) * params.k) +
        Align256MatMulPacked(static_cast<size_t>(chunk_m) * sizeof(float)) +
        Align256MatMulPacked(static_cast<size_t>(chunk_m) * params.n * sizeof(int32_t));
    if (w8a8_bytes > workspace_bytes) {
      workspace_bytes = w8a8_bytes;
    }
  }
  return Status::OK();
}

Status GetMatMulPackedBf16KernelSupport(int device_id, bool& supported, bool* sm90_wgmma_supported) {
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
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, MatMulPackedBf16TcWarpKSplitKernel<4, 2, -1>));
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
        const cudaError_t sm90_err = ProbeMatMulPackedBf16Sm90WgmmaKernels();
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

Status StageMatMulPackedHostInput(cudaStream_t stream, const uint32_t* ready,
                                  const void* host_input, void* device_input, size_t bytes) {
  StageHostInput<<<1, 256, 0, stream>>>(ready, static_cast<const uint4*>(host_input),
                                        static_cast<uint4*>(device_input), bytes / sizeof(uint4));
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchMatMulPackedCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedParams& params,
    void* scratch_w,
    void* y,
    int64_t m) {
  if (is_bf16) {
    if (params.output_float) {
      return DispatchMatMulPackedCuda<__nv_bfloat16, float>(
          cublas, stream, true, static_cast<const __nv_bfloat16*>(a), params,
          scratch_w, static_cast<float*>(y), m);
    }
    return DispatchMatMulPackedCuda<__nv_bfloat16, __nv_bfloat16>(
        cublas, stream, true, static_cast<const __nv_bfloat16*>(a), params,
        scratch_w, static_cast<__nv_bfloat16*>(y), m);
  }
  if (params.output_float) {
    return DispatchMatMulPackedCuda<half, float>(
        cublas, stream, false, static_cast<const half*>(a), params,
        scratch_w, static_cast<float*>(y), m);
  }
  return DispatchMatMulPackedCuda<half, half>(
      cublas, stream, false, static_cast<const half*>(a), params,
      scratch_w, static_cast<half*>(y), m);
}

#if defined(_WIN32)
extern "C" __declspec(dllexport)
#else
extern "C" __attribute__((visibility("default")))
#endif
uint64_t
OrtCudaMatMulPackedGetPdlLaunchCount() {
  return g_matmul_packed_pdl_launches.load(std::memory_order_relaxed);
}

#if defined(_WIN32)
extern "C" __declspec(dllexport)
#else
extern "C" __attribute__((visibility("default")))
#endif
int
OrtCudaMatMulPackedIsPdlSupported() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return 0;
  }
  return onnxruntime::cuda::DeviceRunsSm90Kernels(
             device, MatMulPackedFewRowGemvKernel<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, true>)
             ? 1
             : 0;
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
