// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Native EXL3 ("mul1") CUDA prefill GEMM (any rows >= 1), SM80+.
//
// Pipeline:
//   1. Prologue: one 8-warp CTA per row applies optional pre-scale and normalized 128-point Sylvester
//      Hadamard, determines one per-row power-of-two FP16 scale, and writes packed activations in
//      m16n8k16 B-fragment order ([128-block][row-group][k-tile][token][16]).
//   2. Fused GEMM: each CTA owns 128 output columns (8 warps x 16) x (64 or 128) rows over all of K
//      (or one split). cp.async double/multi-buffers codes and activations; each warp decodes 16x16 EXL3
//      tiles in registers directly into m16n8k16 A fragments with zero decoded-weight DRAM traffic.
//      On Ada SM89 and Blackwell SM120+, rows >= 33 use full-rate FP16-accumulate MMA flushed to FP32 every
//      2 k-tiles (with true 1x weights and EXP_TARGET = 3, worst-case 32-term sum <= 884 << 65504).
//   3. Epilogue (in-CTA for splits == 1, or ReduceGemmSplitsKernel for splits > 1): applies optional
//      128-point output Hadamard, row scale, post-scale, fused activation, and typed store.

#include "contrib_ops/cuda/quantization/trellis/exl3_codebook.cuh"
#include "contrib_ops/cuda/quantization/trellis/trellis_kernels.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace trellis {

namespace {

constexpr int kWarpsPerBlock = 8;
constexpr int kThreadsPerBlock = 32 * kWarpsPerBlock;
constexpr int kEpilogueStride = 132;  // 128 + 4 floats for conflict-free fragment stores
constexpr int kMaxSmemPerSm = 102400;
constexpr int kMaxSmemPerCta = 101376 - 64;
constexpr int kPrologueSmemBudget = 48 * 1024 - 256;
constexpr int kMaxSplits = 16;

inline size_t AlignUp256(size_t bytes) {
  return (bytes + size_t{255}) & ~size_t{255};
}

enum class GemmTiling : int {
  k64x8 = 0,
  k128x8 = 1,
  k128x4 = 2,
};

template <int kRateCode, int kRowsPerBlock, int kStageTiles, int kBlocksPerSm>
struct GemmStagePlan {
  static constexpr int kTileWords = RateTraits<kRateCode>::kTileWords;
  static constexpr int kCodeWords = kWarpsPerBlock * kStageTiles * kTileWords;
  static constexpr int kStageWords = kCodeWords + (kRowsPerBlock / 8) * kStageTiles * 64;
  static constexpr int kStageBytes = kStageWords * 4;

  static constexpr int FitStages() {
    for (int s = 4; s >= 2; --s) {
      const int padded = ((s * kStageBytes + 255) / 256) * 256 + 1024;
      if (kBlocksPerSm * padded <= kMaxSmemPerSm && s * kStageBytes <= kMaxSmemPerCta) {
        return s;
      }
    }
    return 2;
  }

  static constexpr int kStages = FitStages();
  static constexpr int kEpilogueBytes = 32 * kEpilogueStride * static_cast<int>(sizeof(float));
  static constexpr int kSmemBytes = (kStages * kStageBytes > kEpilogueBytes) ? (kStages * kStageBytes) : kEpilogueBytes;
  static_assert(kSmemBytes <= kMaxSmemPerCta, "EXL3 GEMM stage plan exceeds per-CTA shared memory cap");
};

struct GemmKernelArgs {
  const uint32_t* codes;
  int k_tiles;
  int n_tiles;
  const uint32_t* packed_acts;
  const float* row_scales;
  int rows;
  int num_groups;
  int k_tiles_per_split;
  int splits;
  float* partials;  // [splits][rows][N] when splits > 1
  const float* post;
  bool had_out;
  void* out;
  ElementType out_type;
  int64_t out_stride;
  EpilogueParams epilogue;
};

// ---- Prologue kernel ---------------------------------------------------------------------------

template <typename InT, int kExpTarget>
__global__ void __launch_bounds__(256) PrepareGemmActivationsKernel(const InT* __restrict__ x, int64_t x_stride, int k,
                                                                    const float* __restrict__ pre, bool had_in,
                                                                    __half* __restrict__ packed_acts,
                                                                    float* __restrict__ row_scales, int num_groups,
                                                                    bool use_smem_buf) {
  extern __shared__ float row_buf[];
  __shared__ float warp_max_vals[8];

  const int row = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int num_blocks = k >> 7;
  const InT* row_ptr = x + static_cast<int64_t>(row) * x_stride;

  auto transform_block = [&](int blk, float (&v)[4]) {
    const int k0 = 128 * blk;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = k0 + lane + 32 * i;
      float val = ToFloat32<InT>(row_ptr[col]);
      if (pre != nullptr) {
        val *= __ldg(pre + col);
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
  };

  float max_abs = 0.0f;
  for (int blk = warp; blk < num_blocks; blk += 8) {
    float v[4];
    transform_block(blk, v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      max_abs = fmaxf(max_abs, fabsf(v[i]));
      if (use_smem_buf) {
        row_buf[128 * blk + lane + 32 * i] = v[i];
      }
    }
  }
  max_abs = WarpMax(max_abs);
  if (lane == 0) {
    warp_max_vals[warp] = max_abs;
  }
  __syncthreads();

  max_abs = warp_max_vals[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) {
    max_abs = fmaxf(max_abs, warp_max_vals[w]);
  }
  int exp_val = 0;
  frexpf((max_abs > 0.0f && max_abs <= 3.0e38f) ? max_abs : 1.0f, &exp_val);
  const int shift = kExpTarget - exp_val;
  if (threadIdx.x == 0) {
    row_scales[row] = ldexpf(1.0f, -shift);
  }

  __half* row_dst = packed_acts + static_cast<size_t>(row >> 3) * 1024 + (row & 7) * 16;
  const size_t block_step = static_cast<size_t>(num_groups) * 1024;
  for (int blk = warp; blk < num_blocks; blk += 8) {
    float v[4];
    if (use_smem_buf) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = row_buf[128 * blk + lane + 32 * i];
      }
    } else {
      transform_block(blk, v);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = lane + 32 * i;
      row_dst[blk * block_step + (col >> 4) * 128 + BFragmentHalfIndex(col & 15)] =
          __float2half_rn(ldexpf(v[i], shift));
    }
  }
}

// ---- Epilogue & split-K reduction --------------------------------------------------------------

__device__ __forceinline__ void LoadColumnScales(const GemmKernelArgs& args, int out_col0, int valid_cols,
                                                 float (&col_scale)[4]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int o = lane + 32 * m;
    const float post_val = (args.post != nullptr && o < valid_cols) ? __ldg(args.post + out_col0 + o) : 1.0f;
    col_scale[m] = (args.had_out ? (0.25f * kInvSqrt128) : 0.25f) * post_val;
  }
}

__device__ __forceinline__ void FinishGemmRow(const GemmKernelArgs& args, float (&v)[4], const float (&col_scale)[4],
                                              int row, int out_col0, int valid_cols) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (args.had_out) {
    Hadamard128Warp(v, lane);
  }
  const float r_scale = __ldg(args.row_scales + row);
  // r_scale is a power of two that undoes the activation prologue's exponent shift. Fold it into the exponent of the
  // column scale and apply both with one ldexpf, so the product only overflows when the final value does; multiplying
  // by the column (post) scale first could overflow a value that the row scale brings back into range.
  int r_exp = 0;
  frexpf(r_scale, &r_exp);  // r_scale == 0.5 * 2^r_exp
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int o = lane + 32 * m;
    if (o < valid_cols) {
      int c_exp = 0;
      const float c_man = frexpf(col_scale[m], &c_exp);
      const float raw = ldexpf(v[m] * c_man, c_exp + r_exp - 1);
      const float val = ApplyActivation(raw, args.epilogue.activation_type, args.epilogue.softcap,
                                        args.epilogue.act_round_type);
      StoreElement(args.out, args.out_type, static_cast<int64_t>(row) * args.out_stride + out_col0 + o, val);
    }
  }
}

__global__ void __launch_bounds__(256) ReduceGemmSplitsKernel(const GemmKernelArgs args) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int num_cbs = (args.n_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock;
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
  LoadColumnScales(args, out_col0, valid_cols, col_scale);
  FinishGemmRow(args, v, col_scale, row, out_col0, valid_cols);
}

// ---- Fused prefill GEMM kernel -----------------------------------------------------------------

template <int kRateCode, int kRowsPerBlock, int kStageTiles, int kBlocksPerSm, bool kUseFp16Acc>
__global__ void __launch_bounds__(kThreadsPerBlock, kBlocksPerSm) Exl3GemmKernel(const GemmKernelArgs args) {
  using Plan = GemmStagePlan<kRateCode, kRowsPerBlock, kStageTiles, kBlocksPerSm>;
  constexpr int kTileWords = Plan::kTileWords;
  constexpr int kCodeWords = Plan::kCodeWords;
  constexpr int kStageWords = Plan::kStageWords;
  constexpr int kStages = Plan::kStages;
  constexpr int kGroupsPerBlock = kRowsPerBlock / 8;

  extern __shared__ __align__(16) uint32_t smem[];

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int q = lane & 3;
  const int row_block = static_cast<int>(blockIdx.x);
  const int col_block = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int n_tile0 = col_block * kWarpsPerBlock;
  const int group0 = row_block * kGroupsPerBlock;

  const int active_groups = min(kGroupsPerBlock, args.num_groups - group0);
  const bool warp_active = (n_tile0 + warp) < args.n_tiles;
  const int stage0 = (split * args.k_tiles_per_split) / kStageTiles;
  const int num_stages = min(args.k_tiles_per_split, args.k_tiles - split * args.k_tiles_per_split) / kStageTiles;

  constexpr int kTileUnits = kStageTiles * kTileWords / 4;
  constexpr int kCodeUnits = kWarpsPerBlock * kTileUnits;
  constexpr int kCodeCopies = (kCodeUnits + kThreadsPerBlock - 1) / kThreadsPerBlock;
  constexpr int kActUnits = kStageTiles * 16;
  constexpr int kActCopies = (kGroupsPerBlock * kActUnits) / kThreadsPerBlock;
  static_assert((kGroupsPerBlock * kActUnits) % kThreadsPerBlock == 0 && (kStageTiles == 4 || kStageTiles == 8),
                "EXL3 GEMM stage copy geometry mismatch");

  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

  // T128x4 (two 128-row CTAs/SM, 128-reg cap) recomputes cp.async addresses per stage to stay zero-spill;
  // T64x8 and T128x8 keep precomputed address arrays in registers for lower ALU overhead.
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
      const int u = static_cast<int>(threadIdx.x) + kThreadsPerBlock * i;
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
      const int u = static_cast<int>(threadIdx.x) + kThreadsPerBlock * i;
      const int r = u / kActUnits;
      const int w = u % kActUnits;
      act_ok[i] = (r < active_groups);
      act_src_off[i] = (group0 + r) * 512 + 4 * w;
      act_dst[i] = smem_base + 4u * static_cast<uint32_t>(kCodeWords + r * kStageTiles * 64 + 4 * w);
    }
  }

  const int64_t stage_code_step = static_cast<int64_t>(kStageTiles) * args.n_tiles * kTileWords;
  const size_t block128_act_step = static_cast<size_t>(args.num_groups) * 512;

  auto issue_stage = [&](int local_stage, int buf_idx) {
    const int global_stage = stage0 + local_stage;
    const uint32_t byte_off = 4u * static_cast<uint32_t>(kStageWords * buf_idx);
    const uint32_t* act_chunk =
        args.packed_acts + static_cast<size_t>((global_stage * kStageTiles) / 8) * block128_act_step +
        ((global_stage * kStageTiles) % 8) * 64;
    if constexpr (!kRecomputeAddrs) {
#pragma unroll
      for (int i = 0; i < kCodeCopies; ++i) {
        if (code_ok[i]) {
          CpAsync16(code_dst[i] + byte_off, code_src[i] + global_stage * stage_code_step);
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
        const int u = static_cast<int>(threadIdx.x) + kThreadsPerBlock * i;
        if (u < kCodeUnits) {
          const int w = u / kTileUnits;
          const int uu = u % kTileUnits;
          if (n_tile0 + w < args.n_tiles) {
            const int d = uu / (kTileWords / 4);
            const int word = 4 * (uu % (kTileWords / 4));
            const int64_t tile_idx = static_cast<int64_t>(d) * args.n_tiles + (n_tile0 + w);
            const uint32_t* src = args.codes + tile_idx * kTileWords + word + global_stage * stage_code_step;
            const uint32_t dst = smem_base + byte_off + 4u * static_cast<uint32_t>(w * kStageTiles * kTileWords + 4 * uu);
            CpAsync16(dst, src);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < kActCopies; ++i) {
        const int u = static_cast<int>(threadIdx.x) + kThreadsPerBlock * i;
        const int r = u / kActUnits;
        const int w = u % kActUnits;
        if (r < active_groups) {
          const uint32_t dst = smem_base + byte_off + 4u * static_cast<uint32_t>(kCodeWords + r * kStageTiles * 64 + 4 * w);
          CpAsync16(dst, act_chunk + (group0 + r) * 512 + 4 * w);
        }
      }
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

      if constexpr (kUseFp16Acc && kRecomputeAddrs) {
        // Paired 2-k-tile loop uses a single 2-reg FP16 accumulator instead of hacc[16][2] to stay zero-spill in T128x4.
#pragma unroll 1
        for (int d = 0; d < kStageTiles; d += 2) {
          uint32_t af0[4];
          uint32_t af1[4];
          DecodeMul1Aligned<kRateCode>(tile_base + d * kTileWords, bit_meta, af0);
          DecodeMul1Aligned<kRateCode>(tile_base + (d + 1) * kTileWords, bit_meta, af1);
#pragma unroll
          for (int r = 0; r < kGroupsPerBlock; ++r) {
            if (kFullGroups || r < active_groups) {
              uint32_t hacc[2] = {0u, 0u};
              const uint2 bb0 = act_b[(r * kStageTiles + d) * 32];
              const uint2 bb1 = act_b[(r * kStageTiles + d + 1) * 32];
              MmaM16N8K16F16(hacc, af0, bb0.x, bb0.y);
              MmaM16N8K16F16(hacc, af1, bb1.x, bb1.y);
              const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[0]));
              const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[1]));
              acc[r][0] += f0.x;
              acc[r][1] += f0.y;
              acc[r][2] += f1.x;
              acc[r][3] += f1.y;
            }
          }
        }
      } else if constexpr (kUseFp16Acc) {
        uint32_t af[4];
        DecodeMul1Aligned<kRateCode>(tile_base, bit_meta, af);
        uint32_t hacc[kGroupsPerBlock][2];
#pragma unroll
        for (int r = 0; r < kGroupsPerBlock; ++r) {
          hacc[r][0] = 0u;
          hacc[r][1] = 0u;
        }
#pragma unroll
        for (int d = 0; d < kStageTiles; ++d) {
          uint32_t next_af[4];
          if (d + 1 < kStageTiles) {
            DecodeMul1Aligned<kRateCode>(tile_base + (d + 1) * kTileWords, bit_meta, next_af);
          }
#pragma unroll
          for (int r = 0; r < kGroupsPerBlock; ++r) {
            if (kFullGroups || r < active_groups) {
              const uint2 bb = act_b[(r * kStageTiles + d) * 32];
              MmaM16N8K16F16(hacc[r], af, bb.x, bb.y);
            }
          }
          if ((d & 1) == 1) {
#pragma unroll
            for (int r = 0; r < kGroupsPerBlock; ++r) {
              const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][0]));
              const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[r][1]));
              acc[r][0] += f0.x;
              acc[r][1] += f0.y;
              acc[r][2] += f1.x;
              acc[r][3] += f1.y;
              if (d + 1 < kStageTiles) {
                hacc[r][0] = 0u;
                hacc[r][1] = 0u;
              }
            }
          }
          if (d + 1 < kStageTiles) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              af[e] = next_af[e];
            }
          }
        }
      } else {
        uint32_t af[4];
        DecodeMul1Aligned<kRateCode>(tile_base, bit_meta, af);
#pragma unroll
        for (int d = 0; d < kStageTiles; ++d) {
          uint32_t next_af[4];
          if (d + 1 < kStageTiles) {
            DecodeMul1Aligned<kRateCode>(tile_base + (d + 1) * kTileWords, bit_meta, next_af);
          }
#pragma unroll
          for (int r = 0; r < kGroupsPerBlock; ++r) {
            if (kFullGroups || r < active_groups) {
              const uint2 bb = act_b[(r * kStageTiles + d) * 32];
              MmaM16N8K16F32(acc[r], af, bb.x, bb.y);
            }
          }
          if (d + 1 < kStageTiles) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              af[e] = next_af[e];
            }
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
  float col_scale[4];
  LoadColumnScales(args, out_col0, valid_cols, col_scale);
  float* part_dst = (args.splits > 1) ? (args.partials + static_cast<size_t>(split) * args.rows * out_dim + out_col0)
                                      : nullptr;
  float* red = reinterpret_cast<float*>(smem);
  __syncthreads();

#pragma unroll
  for (int pass = 0; pass < kRowsPerBlock / 32; ++pass) {
#pragma unroll
    for (int r = 0; r < kGroupsPerBlock; ++r) {
      if (r / 4 != pass) continue;
      const int tl = (r % 4) * 8 + 2 * q;
      const int ol = warp * 16 + g;
      red[tl * kEpilogueStride + ol] = acc[r][0];
      red[(tl + 1) * kEpilogueStride + ol] = acc[r][1];
      red[tl * kEpilogueStride + ol + 8] = acc[r][2];
      red[(tl + 1) * kEpilogueStride + ol + 8] = acc[r][3];
    }
    __syncthreads();
    for (int tl = warp; tl < 32; tl += kWarpsPerBlock) {
      const int row = row_block * kRowsPerBlock + pass * 32 + tl;
      if (row >= args.rows) break;
      float v[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        v[m] = red[tl * kEpilogueStride + lane + 32 * m];
      }
      if (part_dst != nullptr) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (lane + 32 * m < valid_cols) {
            part_dst[static_cast<size_t>(row) * out_dim + lane + 32 * m] = v[m];
          }
        }
      } else {
        FinishGemmRow(args, v, col_scale, row, out_col0, valid_cols);
      }
    }
    __syncthreads();
  }
}

// ---- Host-side tiling, split-K & launch dispatch -----------------------------------------------

template <auto Kernel>
Status ConfigureGemmKernelSmem(int smem_bytes) {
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

template <int kRateCode, int kRowsPerBlock, int kStageTiles, int kBlocksPerSm, bool kUseFp16Acc>
Status LaunchGemmVariant(const GemmKernelArgs& args, cudaStream_t stream) {
  constexpr int kSmemBytes = GemmStagePlan<kRateCode, kRowsPerBlock, kStageTiles, kBlocksPerSm>::kSmemBytes;
  ORT_RETURN_IF_ERROR(
      (ConfigureGemmKernelSmem<Exl3GemmKernel<kRateCode, kRowsPerBlock, kStageTiles, kBlocksPerSm, kUseFp16Acc>>(
          kSmemBytes)));
  const dim3 grid(static_cast<unsigned>((args.rows + kRowsPerBlock - 1) / kRowsPerBlock),
                  static_cast<unsigned>((args.n_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock),
                  static_cast<unsigned>(args.splits));
  Exl3GemmKernel<kRateCode, kRowsPerBlock, kStageTiles, kBlocksPerSm, kUseFp16Acc>
      <<<grid, kThreadsPerBlock, kSmemBytes, stream>>>(args);
  if (args.splits > 1) {
    const int64_t items = static_cast<int64_t>(args.rows) * ((args.n_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock);
    ReduceGemmSplitsKernel<<<static_cast<unsigned>((items + 7) / 8), 256, 0, stream>>>(args);
  }
  return CUDA_CALL(cudaGetLastError());
}

template <int kRateCode, bool kUseFp16Acc>
Status LaunchGemmForTiling(const GemmKernelArgs& args, GemmTiling tiling, cudaStream_t stream) {
  if (tiling == GemmTiling::k128x4) {
    return LaunchGemmVariant<kRateCode, 128, 4, 2, kUseFp16Acc>(args, stream);
  }
  if (tiling == GemmTiling::k128x8) {
    return LaunchGemmVariant<kRateCode, 128, 8, 1, kUseFp16Acc>(args, stream);
  }
  return LaunchGemmVariant<kRateCode, 64, 8, 2, kUseFp16Acc>(args, stream);
}

template <int kRateCode>
Status LaunchGemmForRate(const GemmKernelArgs& args, GemmTiling tiling, bool use_fp16_acc, cudaStream_t stream) {
  if (use_fp16_acc) {
    return LaunchGemmForTiling<kRateCode, true>(args, tiling, stream);
  }
  return LaunchGemmForTiling<kRateCode, false>(args, tiling, stream);
}

GemmTiling PickGemmTiling(const DeviceInfo& dev, int rate_code, int rows, int n_tiles, int splits, int kb) {
  const int sm_count = std::max(1, dev.sm_count);
  const int num_cbs = (n_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int c128 = num_cbs * ((rows + 127) / 128) * splits;
  const int c64 = num_cbs * ((rows + 63) / 64) * splits;
  auto wave_load = [&](int ctas, float pair_cost, float single_cost) {
    const int waves = (ctas + sm_count - 1) / sm_count;
    return static_cast<float>(waves / 2) * pair_cost + static_cast<float>(waves % 2) * single_cost;
  };

  if (dev.sm_arch == 89 || dev.sm_arch >= 120) {
    if (rows <= 64) return GemmTiling::k64x8;
    if (rate_code >= 5 && rate_code <= 8) {
      if (c128 >= 2 * sm_count) return GemmTiling::k128x4;
      // Below two T128x4 waves, compare fitted cost across T64x8 / T128x4 / T128x8 with 10% hysteresis.
      const float k_f = static_cast<float>(kb);
      const int w64 = (c64 + sm_count - 1) / sm_count;
      const int w128 = (c128 + sm_count - 1) / sm_count;
      const float cost[3] = {
          static_cast<float>(w64) * (8.0f + 0.65f * k_f),
          static_cast<float>(w128 / 2) * (16.0f + 1.5f * k_f) + static_cast<float>(w128 % 2) * (16.0f + 1.2f * k_f),
          static_cast<float>(w128) * (24.0f + k_f),
      };
      constexpr GemmTiling kChoices[3] = {GemmTiling::k64x8, GemmTiling::k128x4, GemmTiling::k128x8};
      int best = 0;
      for (int i = 1; i < 3; ++i) {
        if (cost[i] < cost[best]) best = i;
      }
      const int simple = (c128 < sm_count) ? 0 : 1;
      return kChoices[(cost[simple] <= cost[best] * 1.1f) ? simple : best];
    }
    if (c128 < sm_count) return GemmTiling::k64x8;
    if (c128 >= 2 * sm_count) return GemmTiling::k128x4;
    const float t_128x8 = static_cast<float>((c128 + sm_count - 1) / sm_count) * 1.15f;
    const float t_128x4 = wave_load(c128, 1.55f, 0.90f);
    const float t_64x8 = wave_load(c64, 0.90f, 0.50f);
    if (t_64x8 <= t_128x4 && t_64x8 <= t_128x8) return GemmTiling::k64x8;
    return (t_128x8 < t_128x4) ? GemmTiling::k128x8 : GemmTiling::k128x4;
  }

  const float t_128x8 = static_cast<float>((c128 + sm_count - 1) / sm_count);
  const float t_128x4 = wave_load(c128, 1.8f, 1.03f);
  const float t_64x8 = wave_load(c64, 1.1f, 0.6f);
  if (t_64x8 < t_128x4 && t_64x8 < t_128x8) return GemmTiling::k64x8;
  return (t_128x8 < t_128x4) ? GemmTiling::k128x8 : GemmTiling::k128x4;
}

int SelectGemmSplits(const DeviceInfo& dev, int k_tiles, int n_tiles, int rows, int& kb_out) {
  const int sm_count = std::max(1, dev.sm_count);
  const int num_cbs = (n_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int64_t base_ctas = static_cast<int64_t>(num_cbs) * ((rows + 63) / 64);
  int splits = static_cast<int>(std::min<int64_t>(kMaxSplits, (2 * sm_count) / base_ctas));
  splits = std::min(splits, k_tiles / 32);
  if (splits < 1) splits = 1;

  // Deep-K narrow-N wave-tail mitigation (e.g. ffn_down at M=1024).
  if (splits == 1 && k_tiles >= 1024 && rows >= 128) {
    const int64_t c128 = static_cast<int64_t>(num_cbs) * ((rows + 127) / 128);
    const int64_t wave = 2 * static_cast<int64_t>(sm_count);
    const int64_t rem = c128 % wave;
    if (c128 > wave && c128 <= 4 * wave && rem > 0 && rem <= sm_count / 2) {
      splits = 2;
    }
  }
  kb_out = (((k_tiles + splits - 1) / splits + 7) / 8) * 8;
  return (k_tiles + kb_out - 1) / kb_out;
}

struct GemmWorkspaceLayout {
  size_t acts_off{0};
  size_t scales_off{0};
  size_t partials_off{0};
  size_t total_bytes{0};
  int kb{0};
  int splits{1};
};

GemmWorkspaceLayout ComputeGemmLayout(const DeviceInfo& dev, int k, int n, int rows) {
  const size_t num_groups = static_cast<size_t>((rows + 7) / 8);
  GemmWorkspaceLayout l{};
  l.splits = SelectGemmSplits(dev, k / 16, n / 16, rows, l.kb);
  l.acts_off = 0;
  l.scales_off = AlignUp256(static_cast<size_t>(k / 128) * num_groups * 2048);
  l.partials_off = l.scales_off + AlignUp256(static_cast<size_t>(rows) * sizeof(float));
  l.total_bytes = l.partials_off + (l.splits > 1 ? AlignUp256(static_cast<size_t>(l.splits) * rows * n * sizeof(float))
                                                 : size_t{0});
  return l;
}

template <int kExpTarget>
Status LaunchGemmPrologue(const void* x, ElementType x_type, int64_t x_stride, int rows, int k, const float* pre,
                          bool had_in, __half* packed_acts, float* row_scales, int num_groups, bool use_smem_buf,
                          size_t smem_bytes, cudaStream_t stream) {
  switch (x_type) {
    case ElementType::kFloat32:
      PrepareGemmActivationsKernel<float, kExpTarget><<<static_cast<unsigned>(rows), 256, smem_bytes, stream>>>(
          static_cast<const float*>(x), x_stride, k, pre, had_in, packed_acts, row_scales, num_groups, use_smem_buf);
      break;
    case ElementType::kBFloat16:
      PrepareGemmActivationsKernel<__nv_bfloat16, kExpTarget>
          <<<static_cast<unsigned>(rows), 256, smem_bytes, stream>>>(
              static_cast<const __nv_bfloat16*>(x), x_stride, k, pre, had_in, packed_acts, row_scales, num_groups,
              use_smem_buf);
      break;
    default:
      PrepareGemmActivationsKernel<__half, kExpTarget><<<static_cast<unsigned>(rows), 256, smem_bytes, stream>>>(
          static_cast<const __half*>(x), x_stride, k, pre, had_in, packed_acts, row_scales, num_groups, use_smem_buf);
      break;
  }
  return CUDA_CALL(cudaGetLastError());
}

}  // namespace

Status CheckGemmKernelPtxSupport(bool& supported) {
  supported = onnxruntime::cuda::KernelImagesAtLeast(80, Exl3GemmKernel<1, 64, 8, 2, false>);
  return Status::OK();
}

size_t GetGemmWorkspaceBytes(const DeviceInfo& dev, int k, int n, int rows) {
  if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % 16) != 0 || rows < 1) {
    return 0;
  }
  return ComputeGemmLayout(dev, k, n, rows).total_bytes;
}

Status LaunchGemm(cudaStream_t stream,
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
                    "trellis::LaunchGemm: codes must be non-null and 16-byte aligned");
  ORT_RETURN_IF_NOT(mat.rate_code >= 1 && mat.rate_code <= 10, "trellis::LaunchGemm: unsupported rate ", mat.rate_code);
  ORT_RETURN_IF_NOT(mat.k > 0 && (mat.k % 128) == 0 && mat.n > 0 && (mat.n % 16) == 0,
                    "trellis::LaunchGemm: invalid K or N");
  ORT_RETURN_IF_NOT(!mat.had_out || (mat.n % 128) == 0, "trellis::LaunchGemm: output Hadamard requires N % 128 == 0");
  ORT_RETURN_IF_NOT(rows >= 1 && x != nullptr && out != nullptr && x_stride >= mat.k && out_stride >= mat.n,
                    "trellis::LaunchGemm: invalid rows, pointers, or strides");
  ORT_RETURN_IF_NOT(dev.sm_arch >= 80, "trellis::LaunchGemm: requires SM80 or newer");
  ORT_RETURN_IF_NOT((mat.n / 16 + kWarpsPerBlock - 1) / kWarpsPerBlock <= 65535,
                    "trellis::LaunchGemm: N exceeds grid dimension limit");

  const GemmWorkspaceLayout layout = ComputeGemmLayout(dev, mat.k, mat.n, rows);
  ORT_RETURN_IF_NOT(workspace != nullptr && workspace_bytes >= layout.total_bytes &&
                        (reinterpret_cast<uintptr_t>(workspace) & 255u) == 0,
                    "trellis::LaunchGemm: workspace too small or not 256-byte aligned");

  char* ws = static_cast<char*>(workspace);
  __half* packed_acts = reinterpret_cast<__half*>(ws + layout.acts_off);
  float* row_scales = reinterpret_cast<float*>(ws + layout.scales_off);
  const int num_groups = (rows + 7) / 8;

  const bool use_smem_buf = (static_cast<size_t>(mat.k) * sizeof(float) <= static_cast<size_t>(kPrologueSmemBudget));
  const size_t prologue_smem = use_smem_buf ? static_cast<size_t>(mat.k) * sizeof(float) : size_t{0};
  const bool use_fp16_acc = (dev.sm_arch == 89 || dev.sm_arch >= 120) && rows >= 33;

  // With 4x-scaled EXL3 mul1 weights (|4w| <= 13.8125), EXP_TARGET = 1 puts max|x_scaled| in [1, 2),
  // guaranteeing 32-term FP16-acc partial sums <= 884 << 65504 with zero overflow and exact parity.
  if (use_fp16_acc) {
    ORT_RETURN_IF_ERROR(LaunchGemmPrologue<1>(x, x_type, x_stride, rows, mat.k, mat.pre, mat.had_in, packed_acts,
                                              row_scales, num_groups, use_smem_buf, prologue_smem, stream));
  } else {
    ORT_RETURN_IF_ERROR(LaunchGemmPrologue<14>(x, x_type, x_stride, rows, mat.k, mat.pre, mat.had_in, packed_acts,
                                               row_scales, num_groups, use_smem_buf, prologue_smem, stream));
  }

  GemmKernelArgs args{};
  args.codes = reinterpret_cast<const uint32_t*>(mat.codes);
  args.k_tiles = mat.k / 16;
  args.n_tiles = mat.n / 16;
  args.packed_acts = reinterpret_cast<const uint32_t*>(packed_acts);
  args.row_scales = row_scales;
  args.rows = rows;
  args.num_groups = num_groups;
  args.k_tiles_per_split = layout.kb;
  args.splits = layout.splits;
  args.partials = reinterpret_cast<float*>(ws + layout.partials_off);
  args.post = mat.post;
  args.had_out = mat.had_out;
  args.out = out;
  args.out_type = out_type;
  args.out_stride = out_stride;
  args.epilogue = epilogue;

  const GemmTiling tiling = PickGemmTiling(dev, mat.rate_code, rows, args.n_tiles, args.splits, args.k_tiles_per_split);
  switch (mat.rate_code) {
    case 1:
      return LaunchGemmForRate<1>(args, tiling, use_fp16_acc, stream);
    case 2:
      return LaunchGemmForRate<2>(args, tiling, use_fp16_acc, stream);
    case 3:
      return LaunchGemmForRate<3>(args, tiling, use_fp16_acc, stream);
    case 4:
      return LaunchGemmForRate<4>(args, tiling, use_fp16_acc, stream);
    case 5:
      return LaunchGemmForRate<5>(args, tiling, use_fp16_acc, stream);
    case 6:
      return LaunchGemmForRate<6>(args, tiling, use_fp16_acc, stream);
    case 7:
      return LaunchGemmForRate<7>(args, tiling, use_fp16_acc, stream);
    case 8:
      return LaunchGemmForRate<8>(args, tiling, use_fp16_acc, stream);
    case 9:
      return LaunchGemmForRate<9>(args, tiling, use_fp16_acc, stream);
    case 10:
      return LaunchGemmForRate<10>(args, tiling, use_fp16_acc, stream);
    default:
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "trellis::LaunchGemm: unsupported rate ", mat.rate_code);
  }
}

}  // namespace trellis
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
