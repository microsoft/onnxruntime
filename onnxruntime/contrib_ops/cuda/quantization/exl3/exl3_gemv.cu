// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Native EXL3 ("mul1") CUDA decode GEMV (1..32 rows) and grouped GEMV (1..8 projections sharing x), SM80+.
//
// Pipeline:
//   1. Prepare: one warp per (row, 128-element K-block) applies optional pre-scale and normalized 128-point
//      Sylvester Hadamard, computes one power-of-two scale per (row, 128-block) into FP16, packs activations
//      into m16n8k16 B-fragment order, and clears the split-K arrival counters.
//   2. GEMV: each CTA computes 128 output columns (8 warps x 16) over one K-split. Per 128-input chunk,
//      cp.async pipelines code words, activations, and per-block scales into shared memory. Each warp decodes
//      its 16x16 EXL3 tiles in registers directly into m16n8k16 A fragments and accumulates in FP32.
//   3. Reduction & epilogue: split-K partials are summed deterministically in split order by the last CTA
//      arriving at each column block, followed by optional 128-point output Hadamard, post-scale, fused
//      activation epilogue, and typed store.

#include "contrib_ops/cuda/quantization/exl3/exl3_codebook.cuh"
#include "contrib_ops/cuda/quantization/exl3/exl3_kernels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace exl3 {

// Forward declaration of GEMM PTX check (defined in exl3_gemm.cu).
Status CheckGemmKernelPtxSupport(bool& supported);

namespace {

constexpr int kWarpsPerBlock = 8;
constexpr int kThreadsPerBlock = 32 * kWarpsPerBlock;
constexpr int kTilesPerChunk = 8;  // 8 x 16 = 128 inputs per chunk
constexpr int kMaxSmemPerSm = 102400;

inline size_t AlignUp256(size_t bytes) {
  return (bytes + size_t{255}) & ~size_t{255};
}

template <int kRateCode, int kRowGroups, bool kSingleRow>
__host__ __device__ constexpr int GemvStageWords() {
  // Layout per stage: codes [8 warps][8 k-tiles][kTileWords], activations [kRowGroups][8][8 or 64],
  // scales [kRowGroups][8]. Every region is a multiple of 8 uint32 words (32 bytes).
  return kWarpsPerBlock * kTilesPerChunk * RateTraits<kRateCode>::kTileWords +
         kRowGroups * (kTilesPerChunk * (kSingleRow ? 8 : 64) + 8);
}

template <int kRateCode, int kRowGroups, bool kSingleRow>
struct GemvOccupancy {
  static constexpr int kStageBytes = GemvStageWords<kRateCode, kRowGroups, kSingleRow>() * 4;

  static constexpr int PaddedBytes(int stages) {
    return ((stages * kStageBytes + 16 + 255) / 256) * 256 + 1024;
  }

  static constexpr int FitStages(int ctas_per_sm) {
    for (int s = 4; s >= 2; --s) {
      if (ctas_per_sm * PaddedBytes(s) <= kMaxSmemPerSm) {
        return s;
      }
    }
    return 0;
  }

  static constexpr int kBlocksPerSm = kRowGroups >= 4 ? 2 : (FitStages(4) ? 4 : (FitStages(3) ? 3 : 2));
  static constexpr int kStages = kSingleRow ? 2 : (FitStages(kBlocksPerSm) ? FitStages(kBlocksPerSm) : 2);
  static constexpr int kSmemBytes = kStages * kStageBytes;
};

struct GemvKernelArgs {
  const uint32_t* codes;
  int k_tiles;
  int n_tiles;
  const uint32_t* packed_acts;
  const float* act_scales;
  int rows;
  int k_tiles_per_split;
  int splits;
  float* partials;  // [splits][rows][N]
  int* counters;    // [column_blocks]
  void* out;
  ElementType out_type;
  int64_t out_stride;
  const float* post;
  bool had_out;
  EpilogueParams epilogue;
};

__device__ __forceinline__ int AtomicArrive(int* counter) {
  int prev = 0;
  asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(prev) : "l"(counter) : "memory");
  return prev;
}

__device__ __forceinline__ void ClearSplitCounters(int* counters, int count) {
  const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < static_cast<size_t>(count); i += step) {
    counters[i] = 0;
  }
}

__device__ __forceinline__ void FinishGemvColumns(const GemvKernelArgs& args, const float* red, int out_col0,
                                                  int valid_cols) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  float col_scale[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int o = lane + 32 * m;
    const float post_val = (args.post != nullptr && o < valid_cols) ? __ldg(args.post + out_col0 + o) : 1.0f;
    col_scale[m] = (args.had_out ? (0.25f * kInvSqrt128) : 0.25f) * post_val;
  }
  for (int row = warp; row < args.rows; row += kWarpsPerBlock) {
    float v[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int o = lane + 32 * m;
      v[m] = (o < valid_cols) ? red[row * 128 + o] : 0.0f;
    }
    if (args.had_out) {
      Hadamard128Warp(v, lane);
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int o = lane + 32 * m;
      if (o < valid_cols) {
        const float raw = v[m] * col_scale[m];
        const float val = ApplyActivation(raw, args.epilogue.activation_type, args.epilogue.softcap,
                                          args.epilogue.act_round_type);
        StoreElement(args.out, args.out_type, static_cast<int64_t>(row) * args.out_stride + out_col0 + o, val);
      }
    }
  }
}

template <int kRateCode, int kRowGroups, bool kSingleRow>
__device__ __forceinline__ void ExecuteGemvTile(const GemvKernelArgs& args, int col_block, int split) {
  constexpr int kTileWords = RateTraits<kRateCode>::kTileWords;
  constexpr int kCodeWords = kWarpsPerBlock * kTilesPerChunk * kTileWords;
  constexpr int kStageWords = GemvStageWords<kRateCode, kRowGroups, kSingleRow>();
  constexpr int kStages = GemvOccupancy<kRateCode, kRowGroups, kSingleRow>::kStages;
  constexpr int kActWordsPerGroup = kTilesPerChunk * (kSingleRow ? 8 : 64);

  extern __shared__ __align__(16) uint32_t smem[];
  __shared__ int is_last_split;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane & 3;
  const int num_groups = (args.rows + 7) >> 3;

  const int k_tile_begin = split * args.k_tiles_per_split;
  const int k_tile_count = min(args.k_tiles - k_tile_begin, args.k_tiles_per_split);
  const int num_chunks = k_tile_count / kTilesPerChunk;

  const int n_tile0 = col_block * kWarpsPerBlock;
  const int n_tile = n_tile0 + warp;
  const bool warp_active = n_tile < args.n_tiles;

  // Input-tile-major EXL3 layout: tile (k_tile, n_tile) sits at (k_tile * n_tiles + n_tile) * kTileWords.
  constexpr int kCodeUnits = kWarpsPerBlock * 2 * kTileWords;  // 16-byte units across 8 warps x 8 k-tiles
  constexpr int kCodeCopies = (kCodeUnits + kThreadsPerBlock - 1) / kThreadsPerBlock;
  constexpr int kActCopies = (kRowGroups * 128 + kThreadsPerBlock - 1) / kThreadsPerBlock;

  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t* code_src[kCodeCopies];
  uint32_t code_dst[kCodeCopies];
  bool code_valid[kCodeCopies];

#pragma unroll
  for (int i = 0; i < kCodeCopies; ++i) {
    const int unit = static_cast<int>(threadIdx.x) + kThreadsPerBlock * i;
    const int w = unit / (2 * kTileWords);
    const int uu = unit % (2 * kTileWords);
    const int d = (4 * uu) / kTileWords;
    const int word = (4 * uu) % kTileWords;
    code_valid[i] = (unit < kCodeUnits) && (n_tile0 + w < args.n_tiles);
    const int64_t tile_index = static_cast<int64_t>(k_tile_begin + d) * args.n_tiles + (n_tile0 + w);
    code_src[i] = args.codes + tile_index * kTileWords + word;
    code_dst[i] = smem_base + 4u * static_cast<uint32_t>(w * kTilesPerChunk * kTileWords + 4 * uu);
  }

  const int64_t chunk_code_step = static_cast<int64_t>(kTilesPerChunk) * args.n_tiles * kTileWords;
  const uint32_t* act_src =
      args.packed_acts + static_cast<size_t>(k_tile_begin / kTilesPerChunk) * num_groups * (kTilesPerChunk * 64) +
      4 * threadIdx.x;
  const float* scale_src =
      args.act_scales + static_cast<size_t>(k_tile_begin / kTilesPerChunk) * (8 * num_groups) + 4 * threadIdx.x;
  const uint32_t act_dst0 = smem_base + 4u * static_cast<uint32_t>(kCodeWords + 4 * threadIdx.x);
  const uint32_t scale_dst0 =
      smem_base + 4u * static_cast<uint32_t>(kCodeWords + kRowGroups * kActWordsPerGroup + 4 * threadIdx.x);

  auto issue_chunk = [&](uint32_t byte_off) {
#pragma unroll
    for (int i = 0; i < kCodeCopies; ++i) {
      if (code_valid[i]) {
        if constexpr (kSingleRow) {
          CpAsync16PrefetchL2(code_dst[i] + byte_off, code_src[i]);
        } else {
          CpAsync16(code_dst[i] + byte_off, code_src[i]);
        }
      }
      code_src[i] += chunk_code_step;
    }
#pragma unroll
    for (int i = 0; i < kActCopies; ++i) {
      if constexpr (kSingleRow) {
        if (threadIdx.x < 2 * kTilesPerChunk) {
          CpAsync16(act_dst0 + byte_off, act_src + 56 * (threadIdx.x / 2));
        }
      } else if (static_cast<int>(threadIdx.x) + kThreadsPerBlock * i < num_groups * 128) {
        CpAsync16(act_dst0 + byte_off + 4u * static_cast<uint32_t>(128 * kWarpsPerBlock * i),
                  act_src + 128 * kWarpsPerBlock * i);
      }
    }
    if (static_cast<int>(threadIdx.x) < 2 * num_groups) {
      CpAsync16(scale_dst0 + byte_off, scale_src);
    }
    act_src += static_cast<size_t>(num_groups) * (kTilesPerChunk * 64);
    scale_src += static_cast<size_t>(num_groups) * 8;
  };

#pragma unroll 1
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < num_chunks) {
      issue_chunk(4u * static_cast<uint32_t>(kStageWords * s));
    }
    CpAsyncCommit();
  }

  const LaneBitMeta<kRateCode> bit_meta(lane);
  float acc[kRowGroups][4];
#pragma unroll
  for (int r = 0; r < kRowGroups; ++r) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[r][e] = 0.0f;
    }
  }

#pragma unroll 1
  for (int c = 0, cur = 0, next = kStages - 1; c < num_chunks; ++c) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    if (c + kStages - 1 < num_chunks) {
      issue_chunk(4u * static_cast<uint32_t>(kStageWords * next));
    }
    CpAsyncCommit();

    const uint32_t* stage_ptr = smem + cur * kStageWords;
    cur = (cur + 1 == kStages) ? 0 : (cur + 1);
    next = (next + 1 == kStages) ? 0 : (next + 1);

    if (warp_active) {
      float chunk_acc[kRowGroups][4];
#pragma unroll
      for (int r = 0; r < kRowGroups; ++r) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          chunk_acc[r][e] = 0.0f;
        }
      }

      const uint32_t* tile_base = stage_ptr + warp * kTilesPerChunk * kTileWords;
      const uint2* act_b = reinterpret_cast<const uint2*>(stage_ptr + kCodeWords) + (kSingleRow ? q : lane);

#pragma unroll
      for (int d = 0; d < kTilesPerChunk; ++d) {
        uint32_t frag_a[4];
        DecodeMul1Aligned<kRateCode>(tile_base + d * kTileWords, bit_meta, frag_a);
#pragma unroll
        for (int r = 0; r < kRowGroups; ++r) {
          if (r == 0 || r < num_groups) {
            const uint2 bb = act_b[(r * kTilesPerChunk + d) * (kActWordsPerGroup / (2 * kTilesPerChunk))];
            MmaM16N8K16F32(chunk_acc[r], frag_a, bb.x, bb.y);
          }
        }
      }

      const float* scales = reinterpret_cast<const float*>(stage_ptr + kCodeWords + kRowGroups * kActWordsPerGroup);
#pragma unroll
      for (int r = 0; r < kRowGroups; ++r) {
        if (r == 0 || r < num_groups) {
          const float2 s2 = *reinterpret_cast<const float2*>(scales + 8 * r + 2 * q);
          acc[r][0] = fmaf(chunk_acc[r][0], s2.x, acc[r][0]);
          acc[r][1] = fmaf(chunk_acc[r][1], s2.y, acc[r][1]);
          acc[r][2] = fmaf(chunk_acc[r][2], s2.x, acc[r][2]);
          acc[r][3] = fmaf(chunk_acc[r][3], s2.y, acc[r][3]);
        }
      }
    }
  }

  CpAsyncWait<0>();

  const int out_dim = args.n_tiles * 16;
  const int out_col0 = col_block * 128;
  const int valid_cols = min(128, out_dim - out_col0);
  float* red = reinterpret_cast<float*>(smem);
  const bool single_split = (args.splits == 1);
  if (single_split) {
    __syncthreads();
  }

  if (warp_active) {
    float* dst = single_split ? (red - out_col0) : (args.partials + static_cast<size_t>(split) * args.rows * out_dim);
    const int dst_stride = single_split ? 128 : out_dim;
    const int col = 16 * n_tile + (lane >> 2);
#pragma unroll
    for (int r = 0; r < kRowGroups; ++r) {
      if (r < num_groups) {
        const int t0 = 8 * r + 2 * q;
        if (t0 < args.rows) {
          dst[static_cast<size_t>(t0) * dst_stride + col] = acc[r][0];
          dst[static_cast<size_t>(t0) * dst_stride + col + 8] = acc[r][2];
        }
        if (t0 + 1 < args.rows) {
          dst[static_cast<size_t>(t0 + 1) * dst_stride + col] = acc[r][1];
          dst[static_cast<size_t>(t0 + 1) * dst_stride + col + 8] = acc[r][3];
        }
      }
    }
  }

  if (!single_split) {
    __syncthreads();
    if (threadIdx.x == 0) {
      is_last_split = (AtomicArrive(args.counters + col_block) == args.splits - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last_split) {
      return;
    }
    const size_t split_step = static_cast<size_t>(args.rows) * out_dim;
    const float* src_base = args.partials + out_col0;
    for (int i = static_cast<int>(threadIdx.x); i < args.rows * 128; i += kThreadsPerBlock) {
      const int row = i >> 7;
      const int o = i & 127;
      float sum = 0.0f;
      if (o < valid_cols) {
        const float* p = src_base + static_cast<size_t>(row) * out_dim + o;
        int s = 0;
        for (; s + 4 <= args.splits; s += 4) {
          const float v0 = __ldcg(p + s * split_step);
          const float v1 = __ldcg(p + (s + 1) * split_step);
          const float v2 = __ldcg(p + (s + 2) * split_step);
          const float v3 = __ldcg(p + (s + 3) * split_step);
          sum += v0;
          sum += v1;
          sum += v2;
          sum += v3;
        }
        for (; s < args.splits; ++s) {
          sum += __ldcg(p + s * split_step);
        }
      }
      red[i] = sum;
    }
  }

  __syncthreads();
  FinishGemvColumns(args, red, out_col0, valid_cols);
}

template <int kRateCode, int kRowGroups, bool kSingleRow>
__global__ void __launch_bounds__(kThreadsPerBlock, (GemvOccupancy<kRateCode, kRowGroups, kSingleRow>::kBlocksPerSm))
    Exl3GemvKernel(GemvKernelArgs args) {
  LaunchDependentGrids();
  if constexpr (kSingleRow) {
    args.rows = 1;
  }
  ExecuteGemvTile<kRateCode, kRowGroups, kSingleRow>(args, static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y));
}

struct GemvGroupSameRateArgs {
  int count;
  int cb_offset[kMaxGroupMembers + 1];
  GemvKernelArgs members[kMaxGroupMembers];
};

template <int kRateCode, int kRowGroups, bool kSingleRow>
__global__ void __launch_bounds__(kThreadsPerBlock, (GemvOccupancy<kRateCode, kRowGroups, kSingleRow>::kBlocksPerSm))
    Exl3GemvGroupSameRateKernel(const __grid_constant__ GemvGroupSameRateArgs group) {
  LaunchDependentGrids();
  int member = 0;
#pragma unroll
  for (int i = 1; i < kMaxGroupMembers; ++i) {
    if (i < group.count && static_cast<int>(blockIdx.x) >= group.cb_offset[i]) {
      member = i;
    }
  }
  const GemvKernelArgs& m_args = group.members[member];
  if (static_cast<int>(blockIdx.y) >= m_args.splits) {
    return;
  }
  const int local_cb = static_cast<int>(blockIdx.x) - group.cb_offset[member];
  if constexpr (kSingleRow) {
    GemvKernelArgs single = m_args;
    single.rows = 1;
    ExecuteGemvTile<kRateCode, kRowGroups, true>(single, local_cb, static_cast<int>(blockIdx.y));
  } else {
    ExecuteGemvTile<kRateCode, kRowGroups, false>(m_args, local_cb, static_cast<int>(blockIdx.y));
  }
}

struct GemvGroupMixedArgs {
  int count;
  int cta_offset[kMaxGroupMembers + 1];
  int rate_codes[kMaxGroupMembers];
  GemvKernelArgs members[kMaxGroupMembers];
};

__global__ void __launch_bounds__(kThreadsPerBlock, 4)
    Exl3GemvGroupMixedSingleRowKernel(const __grid_constant__ GemvGroupMixedArgs group) {
  LaunchDependentGrids();
  int member = 0;
  for (int i = 1; i < group.count; ++i) {
    if (static_cast<int>(blockIdx.x) >= group.cta_offset[i]) {
      member = i;
    }
  }
  GemvKernelArgs args = group.members[member];
  args.rows = 1;
  const int local_cta = static_cast<int>(blockIdx.x) - group.cta_offset[member];
  const int num_cbs = (args.n_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int col_block = local_cta % num_cbs;
  const int split = local_cta / num_cbs;
  switch (group.rate_codes[member]) {
    case 1:
      ExecuteGemvTile<1, 1, true>(args, col_block, split);
      break;
    case 2:
      ExecuteGemvTile<2, 1, true>(args, col_block, split);
      break;
    case 3:
      ExecuteGemvTile<3, 1, true>(args, col_block, split);
      break;
    case 4:
      ExecuteGemvTile<4, 1, true>(args, col_block, split);
      break;
    case 5:
      ExecuteGemvTile<5, 1, true>(args, col_block, split);
      break;
    case 6:
      ExecuteGemvTile<6, 1, true>(args, col_block, split);
      break;
    case 7:
      ExecuteGemvTile<7, 1, true>(args, col_block, split);
      break;
    case 8:
      ExecuteGemvTile<8, 1, true>(args, col_block, split);
      break;
    case 9:
      ExecuteGemvTile<9, 1, true>(args, col_block, split);
      break;
    case 10:
      ExecuteGemvTile<10, 1, true>(args, col_block, split);
      break;
  }
}

// ---- Activation prepare kernels ----------------------------------------------------------------

__device__ __forceinline__ void PrepareOneBlock128(const float (&raw_x)[4], int row, int block_idx, int num_groups,
                                                   const float* __restrict__ pre, bool had_in,
                                                   __half* __restrict__ packed_acts, float* __restrict__ act_scales) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int k0 = 128 * block_idx;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = lane + 32 * i;
    v[i] = (pre != nullptr) ? (raw_x[i] * __ldg(pre + k0 + k)) : raw_x[i];
  }
  if (had_in) {
    Hadamard128Warp(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] *= kInvSqrt128;
    }
  }
  const float max_abs = WarpMax(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
  int exp_val = 0;
  frexpf((max_abs > 0.0f && max_abs <= 3.0e38f) ? max_abs : 1.0f, &exp_val);
  const int shift = 14 - exp_val;
  __half* dst = packed_acts + ((static_cast<size_t>(block_idx * num_groups + (row >> 3)) * 64) + (row & 7)) * 16;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = lane + 32 * i;
    dst[(k >> 4) * 128 + BFragmentHalfIndex(k & 15)] = __float2half_rn(ldexpf(v[i], shift));
  }
  if (lane == 0) {
    act_scales[static_cast<size_t>(block_idx) * 8 * num_groups + row] = ldexpf(1.0f, -shift);
  }
}

template <typename InT>
__global__ void __launch_bounds__(256) PrepareGemvActivationsKernel(const InT* __restrict__ x, int64_t x_stride,
                                                                    int rows, int k, const float* __restrict__ pre,
                                                                    bool had_in, __half* __restrict__ packed_acts,
                                                                    float* __restrict__ act_scales, int* counters,
                                                                    int counter_count) {
  ClearSplitCounters(counters, counter_count);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int num_blocks = k >> 7;
  const int item = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (item >= rows * num_blocks) {
    return;
  }
  const int row = item / num_blocks;
  const int blk = item - row * num_blocks;
  const InT* row_ptr = x + static_cast<int64_t>(row) * x_stride + 128 * blk;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = ToFloat32<InT>(row_ptr[lane + 32 * i]);
  }
  PrepareOneBlock128(v, row, blk, (rows + 7) >> 3, pre, had_in, packed_acts, act_scales);
}

struct PrepareGroupArgs {
  int count;
  const float* pre[kMaxGroupMembers];
  __half* packed_acts[kMaxGroupMembers];
  float* act_scales[kMaxGroupMembers];
  bool had_in[kMaxGroupMembers];
};

template <typename InT>
__global__ void __launch_bounds__(256) PrepareGemvGroupActivationsKernel(const InT* __restrict__ x, int64_t x_stride,
                                                                         int rows, int k,
                                                                         const __grid_constant__ PrepareGroupArgs p,
                                                                         int* counters, int counter_count) {
  if (blockIdx.y == 0) {
    ClearSplitCounters(counters, counter_count);
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int num_blocks = k >> 7;
  const int item = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (item >= rows * num_blocks) {
    return;
  }
  const int row = item / num_blocks;
  const int blk = item - row * num_blocks;
  const InT* row_ptr = x + static_cast<int64_t>(row) * x_stride + 128 * blk;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = ToFloat32<InT>(row_ptr[lane + 32 * i]);
  }
  const int num_groups = (rows + 7) >> 3;
  for (int m = static_cast<int>(blockIdx.y); m < p.count; m += static_cast<int>(gridDim.y)) {
    PrepareOneBlock128(v, row, blk, num_groups, p.pre[m], p.had_in[m], p.packed_acts[m], p.act_scales[m]);
  }
}

// ---- Host-side planning & launch dispatch ------------------------------------------------------

int MaxGemvSplits(int rows) {
  const int num_groups = (rows + 7) / 8;
  return std::max(2, 16 / num_groups);
}

int SelectGemvSplitTiles(const DeviceInfo& dev, int k_tiles, int n_tiles, int rows) {
  const int sm_count = std::max(1, dev.sm_count);
  const int num_cbs = (n_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock;
  int target_ctas = 2 * sm_count;
  if ((dev.sm_arch == 89 || dev.sm_arch >= 120) && rows <= 8) {
    if (num_cbs >= (sm_count * 3) / 4) {
      target_ctas = 4 * sm_count;
    } else if (k_tiles > 320) {
      target_ctas = 3 * sm_count;
    }
  }
  int kb = std::min(k_tiles, 128);
  const int max_s = MaxGemvSplits(rows);
  while (kb > kTilesPerChunk) {
    const int next_kb = kb - kTilesPerChunk;
    const int next_splits = (k_tiles + next_kb - 1) / next_kb;
    if (num_cbs * ((k_tiles + kb - 1) / kb) >= target_ctas || next_splits > max_s) {
      break;
    }
    kb = next_kb;
  }
  return kb;
}

struct GemvWorkspaceLayout {
  size_t counters_off{0};
  size_t acts_off{0};
  size_t scales_off{0};
  size_t partials_off{0};
  size_t total_bytes{0};
};

GemvWorkspaceLayout ComputeGemvLayout(int k, int n, int rows) {
  const int k_tiles = k / 16;
  const int num_groups = (rows + 7) / 8;
  const int max_splits = std::max((k_tiles + 127) / 128, MaxGemvSplits(rows));
  GemvWorkspaceLayout layout{};
  layout.counters_off = 0;
  layout.acts_off = kGemvCounterBytes;
  layout.scales_off = layout.acts_off + AlignUp256(static_cast<size_t>(k / 128) * num_groups * 2048);
  layout.partials_off =
      layout.scales_off + AlignUp256(static_cast<size_t>(k / 128) * 8 * num_groups * sizeof(float));
  layout.total_bytes =
      layout.partials_off + AlignUp256(static_cast<size_t>(max_splits) * rows * n * sizeof(float));
  return layout;
}

size_t ComputeGroupLayout(int count, const MatrixView* mats, int rows, size_t* acts_off, size_t* scales_off,
                          size_t* partials_off) {
  size_t offset = kGemvCounterBytes;
  for (int i = 0; i < count; ++i) {
    const GemvWorkspaceLayout l = ComputeGemvLayout(mats[i].k, mats[i].n, rows);
    acts_off[i] = offset;
    offset += l.scales_off - l.acts_off;
    scales_off[i] = offset;
    offset += l.partials_off - l.scales_off;
    partials_off[i] = offset;
    offset += l.total_bytes - l.partials_off;
  }
  return offset;
}

template <auto Kernel>
Status ConfigureKernelSmem(int smem_bytes) {
  static std::atomic<bool> configured[64] = {};
  int dev = 0;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 64 && configured[dev].load(std::memory_order_acquire)) {
    return Status::OK();
  }
  CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  if (dev >= 0 && dev < 64) {
    configured[dev].store(true, std::memory_order_release);
  }
  return Status::OK();
}

template <int kRateCode, int kRowGroups, bool kSingleRow>
Status LaunchGemvVariant(const GemvKernelArgs& args, int num_cbs, cudaStream_t stream) {
  constexpr int kSmemBytes = GemvOccupancy<kRateCode, kRowGroups, kSingleRow>::kSmemBytes;
  ORT_RETURN_IF_ERROR((ConfigureKernelSmem<Exl3GemvKernel<kRateCode, kRowGroups, kSingleRow>>(kSmemBytes)));
  Exl3GemvKernel<kRateCode, kRowGroups, kSingleRow>
      <<<dim3(static_cast<unsigned>(num_cbs), static_cast<unsigned>(args.splits)), kThreadsPerBlock, kSmemBytes,
         stream>>>(args);
  return CUDA_CALL(cudaGetLastError());
}

template <int kRateCode>
Status LaunchGemvForRate(const GemvKernelArgs& args, int num_cbs, cudaStream_t stream) {
  const int num_groups = (args.rows + 7) / 8;
  if (args.rows == 1) return LaunchGemvVariant<kRateCode, 1, true>(args, num_cbs, stream);
  if (num_groups <= 1) return LaunchGemvVariant<kRateCode, 1, false>(args, num_cbs, stream);
  if (num_groups <= 2) return LaunchGemvVariant<kRateCode, 2, false>(args, num_cbs, stream);
  return LaunchGemvVariant<kRateCode, 4, false>(args, num_cbs, stream);
}

template <int kRateCode, int kRowGroups, bool kSingleRow>
Status LaunchGroupSameRateVariant(const GemvGroupSameRateArgs& group, int max_splits, cudaStream_t stream) {
  constexpr int kSmemBytes = GemvOccupancy<kRateCode, kRowGroups, kSingleRow>::kSmemBytes;
  ORT_RETURN_IF_ERROR(
      (ConfigureKernelSmem<Exl3GemvGroupSameRateKernel<kRateCode, kRowGroups, kSingleRow>>(kSmemBytes)));
  Exl3GemvGroupSameRateKernel<kRateCode, kRowGroups, kSingleRow>
      <<<dim3(static_cast<unsigned>(group.cb_offset[group.count]), static_cast<unsigned>(max_splits)), kThreadsPerBlock,
         kSmemBytes, stream>>>(group);
  return CUDA_CALL(cudaGetLastError());
}

template <int kRateCode>
Status LaunchGroupSameRateForRate(const GemvGroupSameRateArgs& group, int rows, int max_splits, cudaStream_t stream) {
  const int num_groups = (rows + 7) / 8;
  if (rows == 1) return LaunchGroupSameRateVariant<kRateCode, 1, true>(group, max_splits, stream);
  if (num_groups <= 1) return LaunchGroupSameRateVariant<kRateCode, 1, false>(group, max_splits, stream);
  if (num_groups <= 2) return LaunchGroupSameRateVariant<kRateCode, 2, false>(group, max_splits, stream);
  return LaunchGroupSameRateVariant<kRateCode, 4, false>(group, max_splits, stream);
}

Status ValidateMatrixView(const MatrixView& mat, const char* fn) {
  ORT_RETURN_IF_NOT(mat.codes != nullptr, fn, ": null codes pointer");
  ORT_RETURN_IF_NOT((reinterpret_cast<uintptr_t>(mat.codes) & 15u) == 0, fn, ": codes must be 16-byte aligned");
  ORT_RETURN_IF_NOT(mat.rate_code >= 1 && mat.rate_code <= 10, fn, ": unsupported EXL3 rate code ", mat.rate_code);
  ORT_RETURN_IF_NOT(mat.k > 0 && (mat.k % 128) == 0 && mat.n > 0 && (mat.n % 16) == 0, fn,
                    ": K must be a positive multiple of 128 and N of 16");
  ORT_RETURN_IF_NOT(!mat.had_out || (mat.n % 128) == 0, fn, ": output 128-point Hadamard requires N % 128 == 0");
  return Status::OK();
}

}  // namespace

Status CheckKernelPtxSupport(int device_id, bool& supported) {
  int prev_device = -1;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&prev_device));
  auto restore = gsl::finally([prev_device, device_id]() {
    if (prev_device != device_id) {
      ORT_IGNORE_RETURN_VALUE(CUDA_CALL(cudaSetDevice(prev_device)));
    }
  });
  if (prev_device != device_id) {
    CUDA_RETURN_IF_ERROR(cudaSetDevice(device_id));
  }
  const bool gemv_ok = onnxruntime::cuda::KernelImagesAtLeast(80, Exl3GemvKernel<1, 1, true>);
  bool gemm_ok = false;
  ORT_RETURN_IF_ERROR(CheckGemmKernelPtxSupport(gemm_ok));
  supported = gemv_ok && gemm_ok;
  return Status::OK();
}

size_t GetGemvWorkspaceBytes(int k, int n, int rows) {
  if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % 16) != 0 || rows < 1 || rows > kMaxGemvRows) {
    return 0;
  }
  return ComputeGemvLayout(k, n, rows).total_bytes;
}

Status LaunchGemv(cudaStream_t stream,
                  const DeviceInfo& dev,
                  const MatrixView& mat,
                  const void* x,
                  ElementType x_type,
                  int64_t x_stride,
                  int rows,
                  void* out,
                  ElementType out_type,
                  int64_t out_stride,
                  const EpilogueParams& epilogue,
                  void* workspace,
                  size_t workspace_bytes) {
  ORT_RETURN_IF_ERROR(ValidateMatrixView(mat, "exl3::LaunchGemv"));
  ORT_RETURN_IF_NOT(rows >= 1 && rows <= kMaxGemvRows && x != nullptr && out != nullptr &&
                        x_stride >= mat.k && out_stride >= mat.n,
                    "exl3::LaunchGemv: invalid rows, pointers, or strides");
  ORT_RETURN_IF_NOT(dev.sm_arch >= 80, "exl3::LaunchGemv: requires SM80 or newer");
  const int num_cbs = (mat.n / 16 + kWarpsPerBlock - 1) / kWarpsPerBlock;
  ORT_RETURN_IF_NOT(static_cast<size_t>(num_cbs) <= kGemvCounterBytes / sizeof(int),
                    "exl3::LaunchGemv: N exceeds split counter capacity");

  const GemvWorkspaceLayout layout = ComputeGemvLayout(mat.k, mat.n, rows);
  ORT_RETURN_IF_NOT(workspace != nullptr && workspace_bytes >= layout.total_bytes &&
                        (reinterpret_cast<uintptr_t>(workspace) & 255u) == 0,
                    "exl3::LaunchGemv: workspace too small or not 256-byte aligned");

  char* ws = static_cast<char*>(workspace);
  int* counters = reinterpret_cast<int*>(ws + layout.counters_off);
  __half* packed_acts = reinterpret_cast<__half*>(ws + layout.acts_off);
  float* act_scales = reinterpret_cast<float*>(ws + layout.scales_off);

  const int prep_warps = (rows == 1) ? 1 : 8;
  const unsigned prep_blocks = static_cast<unsigned>((rows * (mat.k / 128) + prep_warps - 1) / prep_warps);
  switch (x_type) {
    case ElementType::kFloat32:
      PrepareGemvActivationsKernel<float><<<prep_blocks, 32 * prep_warps, 0, stream>>>(
          static_cast<const float*>(x), x_stride, rows, mat.k, mat.pre, mat.had_in, packed_acts, act_scales, counters,
          num_cbs);
      break;
    case ElementType::kBFloat16:
      PrepareGemvActivationsKernel<__nv_bfloat16><<<prep_blocks, 32 * prep_warps, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(x), x_stride, rows, mat.k, mat.pre, mat.had_in, packed_acts, act_scales,
          counters, num_cbs);
      break;
    default:
      PrepareGemvActivationsKernel<__half><<<prep_blocks, 32 * prep_warps, 0, stream>>>(
          static_cast<const __half*>(x), x_stride, rows, mat.k, mat.pre, mat.had_in, packed_acts, act_scales, counters,
          num_cbs);
      break;
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  const int k_tiles = mat.k / 16;
  const int n_tiles = mat.n / 16;
  const int kb = SelectGemvSplitTiles(dev, k_tiles, n_tiles, rows);
  GemvKernelArgs args{};
  args.codes = reinterpret_cast<const uint32_t*>(mat.codes);
  args.k_tiles = k_tiles;
  args.n_tiles = n_tiles;
  args.packed_acts = reinterpret_cast<const uint32_t*>(packed_acts);
  args.act_scales = act_scales;
  args.rows = rows;
  args.k_tiles_per_split = kb;
  args.splits = (k_tiles + kb - 1) / kb;
  args.partials = reinterpret_cast<float*>(ws + layout.partials_off);
  args.counters = counters;
  args.out = out;
  args.out_type = out_type;
  args.out_stride = out_stride;
  args.post = mat.post;
  args.had_out = mat.had_out;
  args.epilogue = epilogue;

  switch (mat.rate_code) {
    case 1:
      return LaunchGemvForRate<1>(args, num_cbs, stream);
    case 2:
      return LaunchGemvForRate<2>(args, num_cbs, stream);
    case 3:
      return LaunchGemvForRate<3>(args, num_cbs, stream);
    case 4:
      return LaunchGemvForRate<4>(args, num_cbs, stream);
    case 5:
      return LaunchGemvForRate<5>(args, num_cbs, stream);
    case 6:
      return LaunchGemvForRate<6>(args, num_cbs, stream);
    case 7:
      return LaunchGemvForRate<7>(args, num_cbs, stream);
    case 8:
      return LaunchGemvForRate<8>(args, num_cbs, stream);
    case 9:
      return LaunchGemvForRate<9>(args, num_cbs, stream);
    case 10:
      return LaunchGemvForRate<10>(args, num_cbs, stream);
    default:
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "exl3::LaunchGemv: unsupported rate ", mat.rate_code);
  }
}

size_t GetGemvGroupWorkspaceBytes(int count, const MatrixView* mats, int rows) {
  if (count < 1 || count > kMaxGroupMembers || mats == nullptr || rows < 1 || rows > kMaxGemvRows) {
    return 0;
  }
  for (int i = 0; i < count; ++i) {
    if (mats[i].k <= 0 || mats[i].n <= 0 || (mats[i].k % 128) != 0 || (mats[i].n % 16) != 0 ||
        mats[i].k != mats[0].k) {
      return 0;
    }
  }
  size_t acts_off[kMaxGroupMembers];
  size_t scales_off[kMaxGroupMembers];
  size_t partials_off[kMaxGroupMembers];
  return ComputeGroupLayout(count, mats, rows, acts_off, scales_off, partials_off);
}

Status LaunchGemvGroup(cudaStream_t stream,
                       const DeviceInfo& dev,
                       int count,
                       const MatrixView* mats,
                       const void* x,
                       ElementType x_type,
                       int64_t x_stride,
                       int rows,
                       void* const* outs,
                       ElementType out_type,
                       const int64_t* out_strides,
                       void* workspace,
                       size_t workspace_bytes) {
  ORT_RETURN_IF_NOT(count >= 1 && count <= kMaxGroupMembers && mats != nullptr && outs != nullptr,
                    "exl3::LaunchGemvGroup: invalid member count or arrays");
  ORT_RETURN_IF_NOT(dev.sm_arch >= 80, "exl3::LaunchGemvGroup: requires SM80 or newer");

  int total_cbs = 0;
  for (int i = 0; i < count; ++i) {
    ORT_RETURN_IF_ERROR(ValidateMatrixView(mats[i], "exl3::LaunchGemvGroup"));
    const int64_t os = (out_strides != nullptr) ? out_strides[i] : mats[i].n;
    ORT_RETURN_IF_NOT(mats[i].k == mats[0].k && outs[i] != nullptr && os >= mats[i].n,
                      "exl3::LaunchGemvGroup: mismatched K or invalid output stride at member ", i);
    total_cbs += (mats[i].n / 16 + kWarpsPerBlock - 1) / kWarpsPerBlock;
  }
  const int k = mats[0].k;
  ORT_RETURN_IF_NOT(rows >= 1 && rows <= kMaxGemvRows && x != nullptr && x_stride >= k,
                    "exl3::LaunchGemvGroup: invalid rows or input x");
  ORT_RETURN_IF_NOT(static_cast<size_t>(total_cbs) <= kGemvCounterBytes / sizeof(int),
                    "exl3::LaunchGemvGroup: total outputs exceed split counter capacity");

  size_t acts_off[kMaxGroupMembers];
  size_t scales_off[kMaxGroupMembers];
  size_t partials_off[kMaxGroupMembers];
  const size_t required_bytes = ComputeGroupLayout(count, mats, rows, acts_off, scales_off, partials_off);
  ORT_RETURN_IF_NOT(workspace != nullptr && workspace_bytes >= required_bytes &&
                        (reinterpret_cast<uintptr_t>(workspace) & 255u) == 0,
                    "exl3::LaunchGemvGroup: workspace too small or not 256-byte aligned");

  char* ws = static_cast<char*>(workspace);
  int* counters = reinterpret_cast<int*>(ws);

  PrepareGroupArgs prep{};
  prep.count = count;
  for (int i = 0; i < count; ++i) {
    prep.pre[i] = mats[i].pre;
    prep.packed_acts[i] = reinterpret_cast<__half*>(ws + acts_off[i]);
    prep.act_scales[i] = reinterpret_cast<float*>(ws + scales_off[i]);
    prep.had_in[i] = mats[i].had_in;
  }

  const int prep_warps = (rows == 1) ? 1 : 8;
  const dim3 prep_grid(static_cast<unsigned>((rows * (k / 128) + prep_warps - 1) / prep_warps),
                       static_cast<unsigned>((rows == 1) ? count : 1));
  switch (x_type) {
    case ElementType::kFloat32:
      PrepareGemvGroupActivationsKernel<float>
          <<<prep_grid, 32 * prep_warps, 0, stream>>>(static_cast<const float*>(x), x_stride, rows, k, prep, counters,
                                                      total_cbs);
      break;
    case ElementType::kBFloat16:
      PrepareGemvGroupActivationsKernel<__nv_bfloat16>
          <<<prep_grid, 32 * prep_warps, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), x_stride, rows, k, prep,
                                                      counters, total_cbs);
      break;
    default:
      PrepareGemvGroupActivationsKernel<__half>
          <<<prep_grid, 32 * prep_warps, 0, stream>>>(static_cast<const __half*>(x), x_stride, rows, k, prep, counters,
                                                      total_cbs);
      break;
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  GemvKernelArgs member_args[kMaxGroupMembers]{};
  int member_cbs[kMaxGroupMembers]{};
  for (int i = 0, cb_cursor = 0; i < count; ++i) {
    const int k_tiles = k / 16;
    const int n_tiles = mats[i].n / 16;
    const int kb = SelectGemvSplitTiles(dev, k_tiles, n_tiles, rows);
    GemvKernelArgs& a = member_args[i];
    a.codes = reinterpret_cast<const uint32_t*>(mats[i].codes);
    a.k_tiles = k_tiles;
    a.n_tiles = n_tiles;
    a.packed_acts = reinterpret_cast<const uint32_t*>(ws + acts_off[i]);
    a.act_scales = reinterpret_cast<const float*>(ws + scales_off[i]);
    a.rows = rows;
    a.k_tiles_per_split = kb;
    a.splits = (k_tiles + kb - 1) / kb;
    a.partials = reinterpret_cast<float*>(ws + partials_off[i]);
    a.counters = counters + cb_cursor;
    a.out = outs[i];
    a.out_type = out_type;
    a.out_stride = (out_strides != nullptr) ? out_strides[i] : mats[i].n;
    a.post = mats[i].post;
    a.had_out = mats[i].had_out;
    a.epilogue = EpilogueParams{};
    member_cbs[i] = (n_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock;
    cb_cursor += member_cbs[i];
  }

  // Single-row mixed-rate groups launch all members in one fused grid (all 10 rates fit in 48 KB SMEM).
  bool mixed_rates = false;
  for (int i = 1; i < count; ++i) {
    mixed_rates |= (mats[i].rate_code != mats[0].rate_code);
  }
  if (rows == 1 && mixed_rates) {
    constexpr int kSingleRowSmem[11] = {
        0,
        GemvOccupancy<1, 1, true>::kSmemBytes,
        GemvOccupancy<2, 1, true>::kSmemBytes,
        GemvOccupancy<3, 1, true>::kSmemBytes,
        GemvOccupancy<4, 1, true>::kSmemBytes,
        GemvOccupancy<5, 1, true>::kSmemBytes,
        GemvOccupancy<6, 1, true>::kSmemBytes,
        GemvOccupancy<7, 1, true>::kSmemBytes,
        GemvOccupancy<8, 1, true>::kSmemBytes,
        GemvOccupancy<9, 1, true>::kSmemBytes,
        GemvOccupancy<10, 1, true>::kSmemBytes,
    };
    static_assert(GemvOccupancy<8, 1, true>::kSmemBytes <= 49152, "Mixed single-row group fits in default 48 KB SMEM");

    GemvGroupMixedArgs mixed{};
    mixed.count = count;
    int max_smem = 0;
    for (int i = 0; i < count; ++i) {
      mixed.members[i] = member_args[i];
      mixed.cta_offset[i + 1] = mixed.cta_offset[i] + member_cbs[i] * member_args[i].splits;
      mixed.rate_codes[i] = mats[i].rate_code;
      max_smem = std::max(max_smem, kSingleRowSmem[mats[i].rate_code]);
    }
    Exl3GemvGroupMixedSingleRowKernel<<<static_cast<unsigned>(mixed.cta_offset[count]), kThreadsPerBlock, max_smem,
                                        stream>>>(mixed);
    return CUDA_CALL(cudaGetLastError());
  }

  bool dispatched[kMaxGroupMembers] = {};
  for (int i = 0; i < count; ++i) {
    if (dispatched[i]) continue;
    GemvGroupSameRateArgs same{};
    int max_splits = 0;
    for (int j = i; j < count; ++j) {
      if (dispatched[j] || mats[j].rate_code != mats[i].rate_code) continue;
      dispatched[j] = true;
      same.members[same.count++] = member_args[j];
    }
    for (int m = 0, cb_cursor = 0; m < same.count; ++m) {
      same.cb_offset[m] = cb_cursor;
      cb_cursor += (same.members[m].n_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock;
      same.cb_offset[m + 1] = cb_cursor;
      max_splits = std::max(max_splits, same.members[m].splits);
    }
    Status status;
    switch (mats[i].rate_code) {
      case 1:
        status = LaunchGroupSameRateForRate<1>(same, rows, max_splits, stream);
        break;
      case 2:
        status = LaunchGroupSameRateForRate<2>(same, rows, max_splits, stream);
        break;
      case 3:
        status = LaunchGroupSameRateForRate<3>(same, rows, max_splits, stream);
        break;
      case 4:
        status = LaunchGroupSameRateForRate<4>(same, rows, max_splits, stream);
        break;
      case 5:
        status = LaunchGroupSameRateForRate<5>(same, rows, max_splits, stream);
        break;
      case 6:
        status = LaunchGroupSameRateForRate<6>(same, rows, max_splits, stream);
        break;
      case 7:
        status = LaunchGroupSameRateForRate<7>(same, rows, max_splits, stream);
        break;
      case 8:
        status = LaunchGroupSameRateForRate<8>(same, rows, max_splits, stream);
        break;
      case 9:
        status = LaunchGroupSameRateForRate<9>(same, rows, max_splits, stream);
        break;
      case 10:
        status = LaunchGroupSameRateForRate<10>(same, rows, max_splits, stream);
        break;
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "exl3::LaunchGemvGroup: unsupported rate ",
                               mats[i].rate_code);
    }
    ORT_RETURN_IF_ERROR(status);
  }
  return Status::OK();
}

}  // namespace exl3
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
