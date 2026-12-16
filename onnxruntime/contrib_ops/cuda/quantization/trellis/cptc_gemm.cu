// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// INT8-table CPTC CUDA prefill GEMM (any rows >= 1), SM80+.
//
// Pipeline:
//   1. Prologue: one warp per (row, 128-element K-block) applies optional pre-scale and normalized 128-point
//      Sylvester Hadamard, quantizes the 128-element block symmetrically to signed INT8 (amax / 127), and packs
//      activations directly into m16n8k32.row.col.s32.s8.s8.s32 B-fragment order (zero runtime shuffles, half
//      the activation DRAM/SMEM traffic of FP16).
//   2. Fused IMMA GEMM: each CTA owns 128 output columns (8 warps x 16) x (64 or 128) rows over all of K
//      (or one split). cp.async multi-buffers packed CPTC codes, INT8 activations, and per-128-block scales;
//      each warp decodes pairs of 16x16 CPTC tiles through a 128-entry SMEM LUT into m16n8k32 INT8 A fragments,
//      accumulates in exact INT32, and scales into FP32 per 128-element K-block.
//   3. Epilogue (in-CTA for splits == 1, or ReduceCptcGemmSplitsKernel for splits > 1): applies optional
//      128-point output Hadamard, CPTC scale (1/32), post-scale, fused activation, and typed store.

#include "contrib_ops/cuda/quantization/trellis/cptc_codebook.cuh"
#include "contrib_ops/cuda/quantization/trellis/trellis_kernels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace trellis {

namespace {

constexpr int kCptcWarpsPerBlock = 8;
constexpr int kCptcThreadsPerBlock = 32 * kCptcWarpsPerBlock;
constexpr int kCptcEpilogueStride = 132;  // 128 + 4 floats for conflict-free fragment stores
constexpr int kCptcMaxSmemPerSm = 102400;
constexpr int kCptcMaxSmemPerCta = 101376 - 64;
constexpr int kCptcStaticSmemReserve = 512;  // __shared__ uint32_t cptc_lut[128]
constexpr int kCptcMaxSplits = 16;

inline size_t AlignUp256(size_t bytes) {
  return (bytes + size_t{255}) & ~size_t{255};
}

__device__ __forceinline__ float CptcFastIntToFloatScaled(int32_t c) {
  // Exact for |c| < 2^21; multiplying by kCptcInvScale (1/32 = 2^-5) shifts the exponent bias from
  // 0x4B400000 (1.5 * 2^23) to 0x48C00000 (1.5 * 2^18 = 393216.0f), keeping tiny activation scales exact.
  static_assert(kCptcInvScale == 1.0f / 32.0f, "CptcFastIntToFloatScaled assumes kCptcInvScale == 1/32");
  return __uint_as_float(static_cast<uint32_t>(c) + 0x48C00000u) - 393216.0f;
}

template <int kRateCode, int kRowsPerBlock, int kBlocksPerSm>
struct CptcGemmStagePlan {
  static constexpr int kTileWords = RateTraits<kRateCode>::kTileWords;
  static constexpr int kStageTiles = 8;  // 8 x 16 = 128 inputs (4 IMMA pairs) per stage
  static constexpr int kGroupsPerBlock = kRowsPerBlock / 8;
  static constexpr int kCodeWords = kCptcWarpsPerBlock * kStageTiles * kTileWords;
  static constexpr int kActWords = kGroupsPerBlock * 256;  // 8 rows x 128 bytes = 1024 B = 256 u32
  static constexpr int kScaleWords = kGroupsPerBlock * 8;  // 8 floats per group
  static constexpr int kStageWords = kCodeWords + kActWords + kScaleWords;
  static constexpr int kStageBytes = kStageWords * 4;

  static constexpr int FitStages() {
    for (int s = 4; s >= 2; --s) {
      const int total = s * kStageBytes + kCptcStaticSmemReserve;
      const int padded = ((total + 255) / 256) * 256 + 1024;
      if (kBlocksPerSm * padded <= kCptcMaxSmemPerSm && total <= kCptcMaxSmemPerCta) {
        return s;
      }
    }
    return 2;
  }

  static constexpr int kStages = FitStages();
  static constexpr int kEpilogueBytes = 32 * kCptcEpilogueStride * static_cast<int>(sizeof(float));
  static constexpr int kSmemBytes = (kStages * kStageBytes > kEpilogueBytes) ? (kStages * kStageBytes) : kEpilogueBytes;
  static_assert(kSmemBytes + kCptcStaticSmemReserve <= kCptcMaxSmemPerCta,
                "CPTC GEMM stage plan exceeds per-CTA shared memory cap");
};

struct CptcGemmKernelArgs {
  const uint32_t* codes;
  int k_tiles;
  int n_tiles;
  const uint32_t* packed_acts;
  const float* act_scales;
  int rows;
  int num_groups;
  int k_blocks_per_split;
  int splits;
  float* partials;  // [splits][rows][N] when splits > 1
  const float* post;
  bool had_out;
  void* out;
  ElementType out_type;
  int64_t out_stride;
  EpilogueParams epilogue;
};

// ---- Prologue kernel (per-128-block INT8 activation quantization into m16n8k32 B-fragment layout) ----

template <typename InT>
__global__ void __launch_bounds__(256) PrepareCptcGemmActivationsKernel(const InT* __restrict__ x, int64_t x_stride,
                                                                        int rows, int num_groups, int k,
                                                                        const float* __restrict__ pre, bool had_in,
                                                                        int8_t* __restrict__ packed_acts,
                                                                        float* __restrict__ act_scales) {
  const int warp_id = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int num_blocks = k >> 7;
  const int padded_rows = num_groups * 8;
  if (warp_id >= padded_rows * num_blocks) {
    return;
  }
  const int row = warp_id / num_blocks;
  const int blk = warp_id - row * num_blocks;
  const int grp = row >> 3;
  const int g = row & 7;

  int8_t* grp_dst = packed_acts + (static_cast<size_t>(blk) * num_groups + grp) * 1024;
  float* scale_dst = act_scales + static_cast<size_t>(blk) * padded_rows + row;

  const bool valid_row = row < rows;
  float v[4]{};
  if (valid_row) {
    const int k0 = blk * 128;
    const InT* row_ptr = x + static_cast<int64_t>(row) * x_stride + k0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = lane + 32 * i;
      float val = ToFloat32<InT>(row_ptr[col]);
      if (pre != nullptr) {
        val *= __ldg(pre + k0 + col);
      }
      v[i] = val;
    }
    if (had_in) {
      Hadamard128Warp(v, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] *= kInvSqrt128;
      }
    }
  }
  PackCptcImmaActivationRow(v, valid_row, lane, g, grp_dst, scale_dst);
}

// ---- Epilogue & split-K reduction --------------------------------------------------------------

__device__ __forceinline__ void LoadCptcColumnScales(const CptcGemmKernelArgs& args, int out_col0, int valid_cols,
                                                     float (&col_scale)[4]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int o = lane + 32 * m;
    const float post_val = (args.post != nullptr && o < valid_cols) ? __ldg(args.post + out_col0 + o) : 1.0f;
    col_scale[m] = (args.had_out ? kInvSqrt128 : 1.0f) * post_val;
  }
}

__device__ __forceinline__ void FinishCptcGemmRow(const CptcGemmKernelArgs& args, float (&v)[4],
                                                  const float (&col_scale)[4], int row, int out_col0, int valid_cols) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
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

__global__ void __launch_bounds__(256) ReduceCptcGemmSplitsKernel(const CptcGemmKernelArgs args) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int num_cbs = (args.n_tiles + kCptcWarpsPerBlock - 1) / kCptcWarpsPerBlock;
  const int64_t item = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (item >= static_cast<int64_t>(args.rows) * num_cbs) {
    return;
  }
  const int row = static_cast<int>(item / num_cbs);
  const int out_col0 = static_cast<int>(item - static_cast<int64_t>(row) * num_cbs) * 128;
  const int out_dim = args.n_tiles * 16;
  const int valid_cols = min(128, out_dim - out_col0);
  const size_t split_step = static_cast<size_t>(args.rows) * out_dim;

  float v[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int o = lane + 32 * m;
    float sum = 0.0f;
    if (o < valid_cols) {
      const float* p = args.partials + static_cast<size_t>(row) * out_dim + out_col0 + o;
      for (int s = 0; s < args.splits; ++s) {
        sum += __ldcg(p + s * split_step);
      }
    }
    v[m] = sum;
  }
  float col_scale[4];
  LoadCptcColumnScales(args, out_col0, valid_cols, col_scale);
  FinishCptcGemmRow(args, v, col_scale, row, out_col0, valid_cols);
}

// ---- Fused INT8 IMMA prefill GEMM kernel -------------------------------------------------------

template <int kRateCode, int kRowsPerBlock, int kBlocksPerSm>
__global__ void __launch_bounds__(kCptcThreadsPerBlock, kBlocksPerSm) CptcGemmKernel(const CptcGemmKernelArgs args) {
  using Plan = CptcGemmStagePlan<kRateCode, kRowsPerBlock, kBlocksPerSm>;
  constexpr int kTileWords = Plan::kTileWords;
  constexpr int kStageTiles = Plan::kStageTiles;  // 8 k-tiles = 128 K-elements
  constexpr int kCodeWords = Plan::kCodeWords;
  constexpr int kActWords = Plan::kActWords;
  constexpr int kStageWords = Plan::kStageWords;
  constexpr int kStages = Plan::kStages;
  constexpr int kGroupsPerBlock = Plan::kGroupsPerBlock;

  extern __shared__ __align__(16) uint32_t smem[];
  __shared__ uint32_t cptc_lut[128];
  InitCptcInt8Lut(cptc_lut);

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int q = lane & 3;
  const int row_block = static_cast<int>(blockIdx.x);
  const int col_block = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int n_tile0 = col_block * kCptcWarpsPerBlock;
  const int group0 = row_block * kGroupsPerBlock;

  const int active_groups = min(kGroupsPerBlock, args.num_groups - group0);
  const bool warp_active = (n_tile0 + warp) < args.n_tiles;
  const int num_k_blocks = args.k_tiles >> 3;
  const int blk0 = split * args.k_blocks_per_split;
  const int num_stages = min(args.k_blocks_per_split, num_k_blocks - blk0);

  constexpr int kTileUnits = kStageTiles * kTileWords / 4;
  constexpr int kCodeUnits = kCptcWarpsPerBlock * kTileUnits;
  constexpr int kCodeCopies = (kCodeUnits + kCptcThreadsPerBlock - 1) / kCptcThreadsPerBlock;
  constexpr int kActUnits = kGroupsPerBlock * 64;
  constexpr int kActCopies = kActUnits / kCptcThreadsPerBlock;
  constexpr int kScaleUnits = kGroupsPerBlock * 2;  // 16 or 32 16-byte copies
  static_assert((kActUnits % kCptcThreadsPerBlock) == 0, "CPTC GEMM act copy geometry mismatch");

  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int64_t stage_code_step = static_cast<int64_t>(kStageTiles) * args.n_tiles * kTileWords;
  const size_t block_act_step = static_cast<size_t>(args.num_groups) * 256;  // uint32 words
  const size_t block_scale_step = static_cast<size_t>(args.num_groups) * 8;  // floats

  // Recompute cp.async addresses in 128-row 2-CTA/SM mode to keep register pressure well under 128.
  constexpr bool kRecomputeAddrs = (kRowsPerBlock >= 128 && kBlocksPerSm >= 2);
  constexpr int kPreCodeSlots = kRecomputeAddrs ? 1 : kCodeCopies;
  constexpr int kPreActSlots = kRecomputeAddrs ? 1 : kActCopies;
  [[maybe_unused]] const uint32_t* code_src[kPreCodeSlots];
  [[maybe_unused]] uint32_t code_dst[kPreCodeSlots];
  [[maybe_unused]] bool code_ok[kPreCodeSlots];
  [[maybe_unused]] int act_src_off[kPreActSlots];
  [[maybe_unused]] uint32_t act_dst[kPreActSlots];
  [[maybe_unused]] bool act_ok[kPreActSlots];

  if constexpr (!kRecomputeAddrs) {
#pragma unroll
    for (int i = 0; i < kCodeCopies; ++i) {
      const int u = static_cast<int>(threadIdx.x) + kCptcThreadsPerBlock * i;
      const int w = u / kTileUnits;
      const int uu = u % kTileUnits;
      const int d = uu / (kTileWords / 4);
      const int word = 4 * (uu % (kTileWords / 4));
      code_ok[i] = (u < kCodeUnits) && (n_tile0 + w < args.n_tiles);
      const int64_t tile_idx = static_cast<int64_t>(d) * args.n_tiles + (n_tile0 + w);
      code_src[i] = args.codes + tile_idx * kTileWords + word;
      code_dst[i] = smem_base + 4u * static_cast<uint32_t>(w * kStageTiles * kTileWords + 4 * uu);
    }
#pragma unroll
    for (int i = 0; i < kActCopies; ++i) {
      const int u = static_cast<int>(threadIdx.x) + kCptcThreadsPerBlock * i;
      const int r = u >> 6;
      const int w = u & 63;
      act_ok[i] = (r < active_groups);
      act_src_off[i] = (group0 + r) * 256 + 4 * w;
      act_dst[i] = smem_base + 4u * static_cast<uint32_t>(kCodeWords + r * 256 + 4 * w);
    }
  }

  auto issue_stage = [&](int local_stage, int buf_idx) {
    const int global_blk = blk0 + local_stage;
    const uint32_t byte_off = 4u * static_cast<uint32_t>(kStageWords * buf_idx);
    const uint32_t* act_chunk = args.packed_acts + static_cast<size_t>(global_blk) * block_act_step;
    const float* scale_chunk = args.act_scales + static_cast<size_t>(global_blk) * block_scale_step + group0 * 8;
    if constexpr (!kRecomputeAddrs) {
#pragma unroll
      for (int i = 0; i < kCodeCopies; ++i) {
        if (code_ok[i]) {
          CpAsync16(code_dst[i] + byte_off, code_src[i] + global_blk * stage_code_step);
        }
      }
#pragma unroll
      for (int i = 0; i < kActCopies; ++i) {
        if (act_ok[i]) {
          CpAsync16(act_dst[i] + byte_off, act_chunk + act_src_off[i]);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kCodeCopies; ++i) {
        const int u = static_cast<int>(threadIdx.x) + kCptcThreadsPerBlock * i;
        if (u < kCodeUnits) {
          const int w = u / kTileUnits;
          const int uu = u % kTileUnits;
          if (n_tile0 + w < args.n_tiles) {
            const int d = uu / (kTileWords / 4);
            const int word = 4 * (uu % (kTileWords / 4));
            const int64_t tile_idx = static_cast<int64_t>(d) * args.n_tiles + (n_tile0 + w);
            const uint32_t* src = args.codes + tile_idx * kTileWords + word + global_blk * stage_code_step;
            const uint32_t dst = smem_base + byte_off + 4u * static_cast<uint32_t>(w * kStageTiles * kTileWords + 4 * uu);
            CpAsync16(dst, src);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < kActCopies; ++i) {
        const int u = static_cast<int>(threadIdx.x) + kCptcThreadsPerBlock * i;
        const int r = u >> 6;
        const int w = u & 63;
        if (r < active_groups) {
          const uint32_t dst = smem_base + byte_off + 4u * static_cast<uint32_t>(kCodeWords + r * 256 + 4 * w);
          CpAsync16(dst, act_chunk + (group0 + r) * 256 + 4 * w);
        }
      }
    }
    if (static_cast<int>(threadIdx.x) < active_groups * 2) {
      const uint32_t s_dst =
          smem_base + byte_off + 4u * static_cast<uint32_t>(kCodeWords + kActWords + 4 * static_cast<int>(threadIdx.x));
      CpAsync16(s_dst, scale_chunk + 4 * static_cast<int>(threadIdx.x));
    }
  };

#pragma unroll 1
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < num_stages) {
      issue_stage(s, s);
    }
    CpAsyncCommit();
  }

  const LaneBitMeta<kRateCode> bit_meta(lane);
  float acc[kGroupsPerBlock][4];
#pragma unroll
  for (int r = 0; r < kGroupsPerBlock; ++r) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[r][e] = 0.0f;
    }
  }

  auto run_k_loop = [&](auto full_tile_tag) {
    constexpr bool kFullGroups = decltype(full_tile_tag)::value;
#pragma unroll 1
    for (int c = 0, cur = 0, next = kStages - 1; c < num_stages; ++c) {
      CpAsyncWait<kStages - 2>();
      __syncthreads();
      if (c + kStages - 1 < num_stages) {
        issue_stage(c + kStages - 1, next);
      }
      CpAsyncCommit();

      const uint32_t* stage_ptr = smem + cur * kStageWords;
      cur = (cur + 1 == kStages) ? 0 : (cur + 1);
      next = (next + 1 == kStages) ? 0 : (next + 1);
      if (!warp_active) continue;

      const uint32_t* tile_base = stage_ptr + warp * kStageTiles * kTileWords;
      const uint2* act_b = reinterpret_cast<const uint2*>(stage_ptr + kCodeWords) + lane;
      const float* scales = reinterpret_cast<const float*>(stage_ptr + kCodeWords + kActWords);

      if constexpr (kRecomputeAddrs) {
        // 128-row, 2-CTA/SM mode: decode 2 IMMA pairs (64 K-elements) at a time and flush a single 4-reg int32
        // accumulator per row group to stay zero-spill under the 128-reg budget.
#pragma unroll 1
        for (int half_blk = 0; half_blk < 2; ++half_blk) {
          const int p0 = half_blk * 2;
          uint32_t af0[4];
          uint32_t af1[4];
          DecodeCptcInt8PairAligned<kRateCode>(tile_base + (2 * p0) * kTileWords,
                                               tile_base + (2 * p0 + 1) * kTileWords, bit_meta, cptc_lut, af0);
          DecodeCptcInt8PairAligned<kRateCode>(tile_base + (2 * p0 + 2) * kTileWords,
                                               tile_base + (2 * p0 + 3) * kTileWords, bit_meta, cptc_lut, af1);
#pragma unroll
          for (int r = 0; r < kGroupsPerBlock; ++r) {
            if (kFullGroups || r < active_groups) {
              int32_t gacc[4] = {0, 0, 0, 0};
              const uint2 bb0 = act_b[(r * 4 + p0) * 32];
              const uint2 bb1 = act_b[(r * 4 + p0 + 1) * 32];
              MmaM16N8K32S8(gacc, af0, bb0.x, bb0.y);
              MmaM16N8K32S8(gacc, af1, bb1.x, bb1.y);
              const float2 s2 = *reinterpret_cast<const float2*>(scales + 8 * r + 2 * q);
              acc[r][0] = fmaf(CptcFastIntToFloatScaled(gacc[0]), s2.x, acc[r][0]);
              acc[r][1] = fmaf(CptcFastIntToFloatScaled(gacc[1]), s2.y, acc[r][1]);
              acc[r][2] = fmaf(CptcFastIntToFloatScaled(gacc[2]), s2.x, acc[r][2]);
              acc[r][3] = fmaf(CptcFastIntToFloatScaled(gacc[3]), s2.y, acc[r][3]);
            }
          }
        }
      } else {
        int32_t gacc[kGroupsPerBlock][4];
#pragma unroll
        for (int r = 0; r < kGroupsPerBlock; ++r) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            gacc[r][e] = 0;
          }
        }
        uint32_t af[4];
        DecodeCptcInt8PairAligned<kRateCode>(tile_base, tile_base + kTileWords, bit_meta, cptc_lut, af);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint32_t next_af[4];
          if (p + 1 < 4) {
            DecodeCptcInt8PairAligned<kRateCode>(tile_base + (2 * (p + 1)) * kTileWords,
                                                 tile_base + (2 * (p + 1) + 1) * kTileWords, bit_meta, cptc_lut,
                                                 next_af);
          }
#pragma unroll
          for (int r = 0; r < kGroupsPerBlock; ++r) {
            if (kFullGroups || r < active_groups) {
              const uint2 bb = act_b[(r * 4 + p) * 32];
              MmaM16N8K32S8(gacc[r], af, bb.x, bb.y);
            }
          }
          if (p + 1 < 4) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              af[e] = next_af[e];
            }
          }
        }
#pragma unroll
        for (int r = 0; r < kGroupsPerBlock; ++r) {
          if (kFullGroups || r < active_groups) {
            const float2 s2 = *reinterpret_cast<const float2*>(scales + 8 * r + 2 * q);
            acc[r][0] = fmaf(CptcFastIntToFloatScaled(gacc[r][0]), s2.x, acc[r][0]);
            acc[r][1] = fmaf(CptcFastIntToFloatScaled(gacc[r][1]), s2.y, acc[r][1]);
            acc[r][2] = fmaf(CptcFastIntToFloatScaled(gacc[r][2]), s2.x, acc[r][2]);
            acc[r][3] = fmaf(CptcFastIntToFloatScaled(gacc[r][3]), s2.y, acc[r][3]);
          }
        }
      }
    }
  };

  if (active_groups == kGroupsPerBlock) {
    run_k_loop(std::true_type{});
  } else {
    run_k_loop(std::false_type{});
  }

  CpAsyncWait<0>();

  const int out_dim = args.n_tiles * 16;
  const int out_col0 = col_block * 128;
  const int valid_cols = min(128, out_dim - out_col0);

  if (args.splits > 1) {
    if (!warp_active) return;
    float* dst = args.partials + static_cast<size_t>(split) * args.rows * out_dim;
    const int col = 16 * (n_tile0 + warp) + g;
#pragma unroll
    for (int r = 0; r < kGroupsPerBlock; ++r) {
      if (r < active_groups) {
        const int t0 = 8 * (group0 + r) + 2 * q;
        if (t0 < args.rows) {
          dst[static_cast<size_t>(t0) * out_dim + col] = acc[r][0];
          dst[static_cast<size_t>(t0) * out_dim + col + 8] = acc[r][2];
        }
        if (t0 + 1 < args.rows) {
          dst[static_cast<size_t>(t0 + 1) * out_dim + col] = acc[r][1];
          dst[static_cast<size_t>(t0 + 1) * out_dim + col + 8] = acc[r][3];
        }
      }
    }
    return;
  }

  __syncthreads();
  float* red = reinterpret_cast<float*>(smem);
  float col_scale[4];
  LoadCptcColumnScales(args, out_col0, valid_cols, col_scale);

  const int out_local = 16 * warp + g;
  const int base_row = group0 * 8;
  const int rows_in_block = min(kRowsPerBlock, args.rows - base_row);

#pragma unroll
  for (int sub = 0; sub < kRowsPerBlock / 32; ++sub) {
    if (sub * 32 >= rows_in_block) break;
    if (warp_active) {
#pragma unroll
      for (int lr = 0; lr < 4; ++lr) {
        const int r = sub * 4 + lr;
        const int tl = 8 * lr + 2 * q;
        red[tl * kCptcEpilogueStride + out_local] = acc[r][0];
        red[(tl + 1) * kCptcEpilogueStride + out_local] = acc[r][1];
        red[tl * kCptcEpilogueStride + out_local + 8] = acc[r][2];
        red[(tl + 1) * kCptcEpilogueStride + out_local + 8] = acc[r][3];
      }
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int lm = warp + pass * kCptcWarpsPerBlock;
      const int row = base_row + sub * 32 + lm;
      if (row < args.rows) {
        float v[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int o = lane + 32 * m;
          v[m] = (o < valid_cols) ? red[lm * kCptcEpilogueStride + o] : 0.0f;
        }
        FinishCptcGemmRow(args, v, col_scale, row, out_col0, valid_cols);
      }
    }
    __syncthreads();
  }
}

// ---- Host dispatch & workspace planning --------------------------------------------------------

enum class CptcGemmTiling : int {
  k64x2 = 0,   // 64 rows x 128 cols, 2 CTAs/SM
  k128x2 = 1,  // 128 rows x 128 cols, 2 CTAs/SM (rates 1..4, 9, 10)
  k128x1 = 2,  // 128 rows x 128 cols, 1 CTA/SM (rates 5..8)
};

CptcGemmTiling SelectCptcTiling(const DeviceInfo& dev, int rate_code, int n, int rows) {
  const int num_cbs = (n / 16 + kCptcWarpsPerBlock - 1) / kCptcWarpsPerBlock;
  const int ctas_128 = ((rows + 127) / 128) * num_cbs;
  // Rate 4 requires > 100 KiB SMEM for 2 CTAs/SM at 128 rows; keep rate 4 on k64x2/k128x1 so 2-block occupancy fits.
  const bool fits_128x2 = (rate_code <= 3 || rate_code >= 9);
  if (rows >= 128 && ctas_128 >= dev.sm_count) {
    return fits_128x2 ? CptcGemmTiling::k128x2 : CptcGemmTiling::k128x1;
  }
  return CptcGemmTiling::k64x2;
}

int SelectCptcGemmSplits(const DeviceInfo& dev, int k, int n, int rows, int rows_per_block) {
  const int num_k_blocks = k / 128;
  const int num_cbs = (n / 16 + kCptcWarpsPerBlock - 1) / kCptcWarpsPerBlock;
  const int base_ctas = ((rows + rows_per_block - 1) / rows_per_block) * num_cbs;
  if (base_ctas >= dev.sm_count || num_k_blocks < 4) {
    return 1;
  }
  const int target = std::min(kCptcMaxSplits, std::max(1, (dev.sm_count + base_ctas - 1) / base_ctas));
  int splits = std::min(target, num_k_blocks / 2);
  while (splits > 1 && (num_k_blocks / splits) < 2) {
    --splits;
  }
  return std::max(1, splits);
}

struct CptcGemmWorkspaceLayout {
  size_t acts_off{0};
  size_t scales_off{0};
  size_t partials_off{0};
  size_t total_bytes{0};
};

CptcGemmWorkspaceLayout ComputeCptcGemmLayout(const DeviceInfo& dev, int k, int n, int rows) {
  const int num_groups = (rows + 7) / 8;
  const int num_k_blocks = k / 128;
  const int max_splits = std::max(SelectCptcGemmSplits(dev, k, n, rows, 64),
                                  SelectCptcGemmSplits(dev, k, n, rows, 128));
  CptcGemmWorkspaceLayout layout{};
  layout.acts_off = 0;
  layout.scales_off = AlignUp256(static_cast<size_t>(num_k_blocks) * num_groups * 1024);
  layout.partials_off =
      layout.scales_off + AlignUp256(static_cast<size_t>(num_k_blocks) * 8 * num_groups * sizeof(float));
  const size_t partials_bytes =
      (max_splits > 1) ? AlignUp256(static_cast<size_t>(max_splits) * rows * n * sizeof(float)) : size_t{0};
  layout.total_bytes = layout.partials_off + partials_bytes;
  return layout;
}

template <auto Kernel>
Status ConfigureCptcGemmSmem(int smem_bytes) {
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

template <int kRateCode, int kRowsPerBlock, int kBlocksPerSm>
Status LaunchCptcGemmVariant(const CptcGemmKernelArgs& args, int num_cbs, cudaStream_t stream) {
  constexpr int kSmemBytes = CptcGemmStagePlan<kRateCode, kRowsPerBlock, kBlocksPerSm>::kSmemBytes;
  ORT_RETURN_IF_ERROR((ConfigureCptcGemmSmem<CptcGemmKernel<kRateCode, kRowsPerBlock, kBlocksPerSm>>(kSmemBytes)));
  const unsigned row_blocks = static_cast<unsigned>((args.rows + kRowsPerBlock - 1) / kRowsPerBlock);
  CptcGemmKernel<kRateCode, kRowsPerBlock, kBlocksPerSm>
      <<<dim3(row_blocks, static_cast<unsigned>(num_cbs), static_cast<unsigned>(args.splits)), kCptcThreadsPerBlock,
         kSmemBytes, stream>>>(args);
  return CUDA_CALL(cudaGetLastError());
}

template <int kRateCode>
Status LaunchCptcGemmForRate(const CptcGemmKernelArgs& args, CptcGemmTiling tiling, int num_cbs, cudaStream_t stream) {
  if constexpr (kRateCode <= 4 || kRateCode >= 9) {
    if (tiling == CptcGemmTiling::k128x2) {
      return LaunchCptcGemmVariant<kRateCode, 128, 2>(args, num_cbs, stream);
    }
  } else {
    if (tiling == CptcGemmTiling::k128x1) {
      return LaunchCptcGemmVariant<kRateCode, 128, 1>(args, num_cbs, stream);
    }
  }
  return LaunchCptcGemmVariant<kRateCode, 64, 2>(args, num_cbs, stream);
}

}  // namespace

Status CheckCptcGemmKernelPtxSupport(bool& supported) {
  supported = onnxruntime::cuda::KernelImagesAtLeast(80, CptcGemmKernel<1, 64, 2>);
  return Status::OK();
}

size_t GetCptcGemmWorkspaceBytes(const DeviceInfo& dev, int k, int n, int rows) {
  if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % 16) != 0 || rows < 1) {
    return 0;
  }
  return ComputeCptcGemmLayout(dev, k, n, rows).total_bytes;
}

Status LaunchCptcGemm(cudaStream_t stream,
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
  ORT_RETURN_IF_NOT(mat.codes != nullptr && (reinterpret_cast<uintptr_t>(mat.codes) & 15u) == 0,
                    "trellis::LaunchCptcGemm: codes must be non-null and 16-byte aligned");
  ORT_RETURN_IF_NOT(mat.rate_code >= 1 && mat.rate_code <= 10, "trellis::LaunchCptcGemm: unsupported rate ",
                    mat.rate_code);
  ORT_RETURN_IF_NOT(mat.k > 0 && (mat.k % 128) == 0 && mat.n > 0 && (mat.n % 16) == 0 &&
                        (!mat.had_out || (mat.n % 128) == 0),
                    "trellis::LaunchCptcGemm: invalid matrix dimensions");
  ORT_RETURN_IF_NOT(rows >= 1 && x != nullptr && out != nullptr && x_stride >= mat.k && out_stride >= mat.n,
                    "trellis::LaunchCptcGemm: invalid rows, pointers, or strides");
  ORT_RETURN_IF_NOT(dev.sm_arch >= 80, "trellis::LaunchCptcGemm: requires SM80 or newer");

  const CptcGemmWorkspaceLayout layout = ComputeCptcGemmLayout(dev, mat.k, mat.n, rows);
  ORT_RETURN_IF_NOT(workspace != nullptr && workspace_bytes >= layout.total_bytes &&
                        (reinterpret_cast<uintptr_t>(workspace) & 255u) == 0,
                    "trellis::LaunchCptcGemm: workspace too small or not 256-byte aligned");

  char* ws = static_cast<char*>(workspace);
  int8_t* packed_acts = reinterpret_cast<int8_t*>(ws + layout.acts_off);
  float* act_scales = reinterpret_cast<float*>(ws + layout.scales_off);
  const int num_groups = (rows + 7) / 8;
  const int num_k_blocks = mat.k / 128;

  const unsigned prep_blocks = static_cast<unsigned>((num_groups * 8 * num_k_blocks + 7) / 8);
  switch (x_type) {
    case ElementType::kFloat32:
      PrepareCptcGemmActivationsKernel<float><<<prep_blocks, 256, 0, stream>>>(
          static_cast<const float*>(x), x_stride, rows, num_groups, mat.k, mat.pre, mat.had_in, packed_acts,
          act_scales);
      break;
    case ElementType::kBFloat16:
      PrepareCptcGemmActivationsKernel<__nv_bfloat16><<<prep_blocks, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(x), x_stride, rows, num_groups, mat.k, mat.pre, mat.had_in, packed_acts,
          act_scales);
      break;
    default:
      PrepareCptcGemmActivationsKernel<__half><<<prep_blocks, 256, 0, stream>>>(
          static_cast<const __half*>(x), x_stride, rows, num_groups, mat.k, mat.pre, mat.had_in, packed_acts,
          act_scales);
      break;
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  const CptcGemmTiling tiling = SelectCptcTiling(dev, mat.rate_code, mat.n, rows);
  const int rows_per_block = (tiling == CptcGemmTiling::k64x2) ? 64 : 128;
  const int splits = SelectCptcGemmSplits(dev, mat.k, mat.n, rows, rows_per_block);
  const int k_blocks_per_split = (num_k_blocks + splits - 1) / splits;
  const int actual_splits = (num_k_blocks + k_blocks_per_split - 1) / k_blocks_per_split;

  const int n_tiles = mat.n / 16;
  const int num_cbs = (n_tiles + kCptcWarpsPerBlock - 1) / kCptcWarpsPerBlock;

  CptcGemmKernelArgs args{};
  args.codes = reinterpret_cast<const uint32_t*>(mat.codes);
  args.k_tiles = mat.k / 16;
  args.n_tiles = n_tiles;
  args.packed_acts = reinterpret_cast<const uint32_t*>(packed_acts);
  args.act_scales = act_scales;
  args.rows = rows;
  args.num_groups = num_groups;
  args.k_blocks_per_split = k_blocks_per_split;
  args.splits = actual_splits;
  args.partials = reinterpret_cast<float*>(ws + layout.partials_off);
  args.post = mat.post;
  args.had_out = mat.had_out;
  args.out = out;
  args.out_type = out_type;
  args.out_stride = out_stride;
  args.epilogue = epilogue;

  Status status;
  switch (mat.rate_code) {
    case 1:
      status = LaunchCptcGemmForRate<1>(args, tiling, num_cbs, stream);
      break;
    case 2:
      status = LaunchCptcGemmForRate<2>(args, tiling, num_cbs, stream);
      break;
    case 3:
      status = LaunchCptcGemmForRate<3>(args, tiling, num_cbs, stream);
      break;
    case 4:
      status = LaunchCptcGemmForRate<4>(args, tiling, num_cbs, stream);
      break;
    case 5:
      status = LaunchCptcGemmForRate<5>(args, tiling, num_cbs, stream);
      break;
    case 6:
      status = LaunchCptcGemmForRate<6>(args, tiling, num_cbs, stream);
      break;
    case 7:
      status = LaunchCptcGemmForRate<7>(args, tiling, num_cbs, stream);
      break;
    case 8:
      status = LaunchCptcGemmForRate<8>(args, tiling, num_cbs, stream);
      break;
    case 9:
      status = LaunchCptcGemmForRate<9>(args, tiling, num_cbs, stream);
      break;
    case 10:
      status = LaunchCptcGemmForRate<10>(args, tiling, num_cbs, stream);
      break;
    default:
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "trellis::LaunchCptcGemm: unsupported rate ", mat.rate_code);
  }
  ORT_RETURN_IF_ERROR(status);

  if (actual_splits > 1) {
    const int64_t total_items = static_cast<int64_t>(rows) * num_cbs;
    const unsigned red_blocks = static_cast<unsigned>((total_items + 7) / 8);
    ReduceCptcGemmSplitsKernel<<<red_blocks, 256, 0, stream>>>(args);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
  }
  return Status::OK();
}

}  // namespace trellis
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
