// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/llm/fpA_intB_gemv/w8a8_prefill.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <gsl/util>

#include "contrib_ops/cuda/llm/common/global_access_sm120.cuh"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/int8_dequant.cuh"
#include "core/common/common.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::llm::kernels::w8a8_prefill {
namespace {

using common::LoadGlobal32;
using common::StoreGlobal32;
using fpA_intB_gemv::dequant::Convert;
using fpA_intB_gemv::dequant::LoadWeights;
using fpA_intB_gemv::dequant::QuantizeFloatToInt8;
using fpA_intB_gemv::dequant::RequantChunkToInt8x16;
using fpA_intB_gemv::dequant::WordMaxAbsSigned;

constexpr int kWarpRows = 64;     // rows and columns of the output a warp computes at a time
constexpr int kWarpColumns = 64;  // the output exchange of MultiplyKernel is written for this width
constexpr int kTileRows = 4 * kWarpRows;
constexpr int kTileColumns = 2 * kWarpColumns;
constexpr int kStepValues = 64;  // K values per pipeline stage, two MMAs
constexpr int kRowPieceBytes = kTileRows * kStepValues;
constexpr int kColumnPieceBytes = kTileColumns * kStepValues;
constexpr int kColumnScaleOffset = kColumnPieceBytes + kRowPieceBytes;
constexpr int kRowScaleOffset = kColumnScaleOffset + kTileColumns * static_cast<int>(sizeof(float));
constexpr int kStageBytes = kRowScaleOffset + kTileRows * static_cast<int>(sizeof(float));
constexpr int kStages = 3;
constexpr int kHandOverSteps = 5;  // time to pass the sums of a tile to another block, in K steps
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kUnitBytes = 512;  // 16 bytes per lane
constexpr int kBarrierOffset = kStages * kStageBytes;
constexpr int kSharedMemoryBytes = kBarrierOffset + 2 * kStages * static_cast<int>(sizeof(uint64_t));
constexpr int kAccumulators = kWarpRows * kWarpColumns / 32;
constexpr int kPartialBytes = kThreads * kAccumulators * static_cast<int>(sizeof(int32_t));

constexpr int kQuantizeThreads = 512;

// The INT8 copies are stored in MMA fragment order, one contiguous piece per tile row (or column) and K step of 64
// values, so that a pipeline stage is two copies and a lane loads its fragments of a unit with one access:
//   weights: unit = column % kTileColumns / 8, lane = column % 8 * 4 + k % 64 / 16, byte k % 16
//   rows:    unit = row % kTileRows / 16 * 2 + k % 16 / 8, lane = row % 8 * 4 + k % 64 / 16,
//            word k % 8 / 4 * 2 + row % 16 / 8, byte k % 4
// MMA h of a step multiplies the values with k % 16 / 8 == h; the order of K inside an MMA is free.
__host__ __device__ constexpr size_t PieceOffset(int tile, int step, int num_steps, int piece_bytes) {
  return (static_cast<size_t>(tile) * num_steps + step) * piece_bytes;
}

struct KernelArgs {
  const void* input;
  const uint8_t* weights;
  const void* weight_scales;
  void* output;
  int8_t* rows_i8;
  float* row_scales;
  int8_t* weights_i8;
  float* column_scales;
  int32_t* partial_sums;
  int* hand_overs;  // per block and warp, for the tile that starts in the block: K steps claimed, K steps stored
  int num_rows;
  int n;
  int k;
  int block_size;
  int num_blocks;
  int grain;
  bool columns_first;
};

// 16 K values of a column, k % 64 / 16 == chunk of a K step, as INT8 codes (value + 128) in the byte order of the INT8
// layout. A line of the INT4 layout has 4 columns x 64 values, value + 8 in a nibble: nibble i of word w in its 16-byte
// chunks is K offset 8 * (i % 4) + 2 * w + i / 4.
template <int Bits>
struct WeightColumn {
  const uint8_t* source;
  int chunk;

  __device__ __forceinline__ WeightColumn(const uint8_t* weights, int k, int column, int chunk_of_step)
      : chunk(chunk_of_step) {
    constexpr int kInterleavedColumns = 16 / Bits;
    source = weights + static_cast<size_t>(column / kInterleavedColumns) * 2 * k +
             column % kInterleavedColumns * (128 / kInterleavedColumns) + (Bits == 4 ? chunk >> 1 : chunk) * 16;
  }
  __device__ __forceinline__ uint4 Load(int step) const {
    uint4 codes = LoadWeights(source + static_cast<size_t>(step) * 128);
    if constexpr (Bits == 4) {
      const auto expand = [&](uint32_t word) {
        word >>= (chunk & 1) * 8;
        return ((word & 0x000F000Fu) | ((word & 0x00F000F0u) << 4)) + 0x78787878u;
      };
      codes = make_uint4(expand(codes.x), expand(codes.y), expand(codes.z), expand(codes.w));
    }
    return codes;
  }
};

// Weights to one INT8 scale per column. A block handles 8 columns: lane = (column, 16 values), warp = K step. The
// values and scales are those of DequantizeInt8InterleavedToRowInt8Kernel.
template <typename T, int Bits>
__global__ void __launch_bounds__(kQuantizeThreads) QuantizeWeightsKernel(KernelArgs args) {
  asm volatile("griddepcontrol.launch_dependents;");
  constexpr int kMaxSteps = 4096 / kStepValues * 32 / kQuantizeThreads;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int steps = args.k / kStepValues;
  const int column = static_cast<int>(blockIdx.x) * 8 + (lane >> 2);
  const int chunk = lane & 3;
  const WeightColumn<Bits> weights(args.weights, args.k, column, chunk);
  const uint16_t* scales = static_cast<const uint16_t*>(args.weight_scales);
  const auto load_scale = [&](int step) {
    const int block = (step * kStepValues + chunk * 16) / args.block_size;
    return Convert<T>::ToFloat(__ldg(scales + static_cast<size_t>(block) * args.n + column));
  };

  uint4 cached[kMaxSteps];
  float cached_scales[kMaxSteps];
  uint32_t magnitude = 0;
  const bool cache = steps <= kMaxSteps * kQuantizeThreads / 32;
  const auto take_max = [&](const uint4& codes, float scale) {
    const int largest = max(max(WordMaxAbsSigned(codes.x), WordMaxAbsSigned(codes.y)),
                            max(WordMaxAbsSigned(codes.z), WordMaxAbsSigned(codes.w)));
    magnitude = max(magnitude, __float_as_uint(fabsf(scale * static_cast<float>(largest))));
  };
  if (cache) {
#pragma unroll
    for (int i = 0; i < kMaxSteps; ++i) {
      const int step = warp + i * (kQuantizeThreads / 32);
      if (step < steps) {
        cached[i] = weights.Load(step);
        cached_scales[i] = load_scale(step);
      }
    }
#pragma unroll
    for (int i = 0; i < kMaxSteps; ++i) {
      if (warp + i * (kQuantizeThreads / 32) < steps) {
        take_max(cached[i], cached_scales[i]);
      }
    }
  } else {
    for (int step = warp; step < steps; step += kQuantizeThreads / 32) {
      take_max(weights.Load(step), load_scale(step));
    }
  }
  magnitude = max(magnitude, __shfl_xor_sync(0xFFFFFFFFu, magnitude, 1));
  magnitude = max(magnitude, __shfl_xor_sync(0xFFFFFFFFu, magnitude, 2));

  __shared__ uint32_t warp_magnitude[kQuantizeThreads / 32][8];
  if (chunk == 0) {
    warp_magnitude[warp][lane >> 2] = magnitude;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kQuantizeThreads / 32; ++i) {
    magnitude = max(magnitude, warp_magnitude[i][lane >> 2]);
  }
  const float column_max = __uint_as_float(magnitude);
  if (warp == 0 && chunk == 0) {
    // A finite block scale can also overflow when the dequantized weight is rounded back to T.
    const float rounded = Convert<T>::Round(column_max);
    args.column_scales[column] = isfinite(rounded) ? column_max * (1.0f / 127.0f) : rounded;
  }
  const float inverse = column_max > 0.0f && isfinite(column_max) ? 127.0f / column_max : 0.0f;

  int8_t* target = args.weights_i8 + PieceOffset(column / kTileColumns, 0, steps, kColumnPieceBytes) +
                   (column % kTileColumns >> 3) * kUnitBytes + lane * 16;
  const auto store = [&](int step, const uint4& codes, float scale) {
    *reinterpret_cast<uint4*>(target + static_cast<size_t>(step) * kColumnPieceBytes) =
        RequantChunkToInt8x16(codes, inverse != 0.0f ? scale * inverse : 0.0f);
  };
  if (cache) {
#pragma unroll
    for (int i = 0; i < kMaxSteps; ++i) {
      const int step = warp + i * (kQuantizeThreads / 32);
      if (step < steps) {
        store(step, cached[i], cached_scales[i]);
      }
    }
  } else {
    for (int step = warp; step < steps; step += kQuantizeThreads / 32) {
      store(step, weights.Load(step), load_scale(step));
    }
  }
}

__device__ __forceinline__ uint32_t MaxU16x2(uint32_t a, uint32_t b) {
  uint32_t result;
  asm("max.u16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
  return result;
}

// round(value * inverse) of four values as INT8. For |x| <= 2^22, x + 1.5 * 2^23 rounds x to an integer, ties to even,
// and has its two's complement in the low bits. The inverse of a maximum below 127 / FLT_MAX is infinite; those products
// need the clamp.
template <typename T>
__device__ __forceinline__ uint32_t QuantizeRowValues(uint32_t values01, uint32_t values23, float inverse) {
  const float products[4] = {__fmul_rn(Convert<T>::ToFloat(static_cast<uint16_t>(values01 & 0xFFFFu)), inverse),
                             __fmul_rn(Convert<T>::ToFloat(static_cast<uint16_t>(values01 >> 16)), inverse),
                             __fmul_rn(Convert<T>::ToFloat(static_cast<uint16_t>(values23 & 0xFFFFu)), inverse),
                             __fmul_rn(Convert<T>::ToFloat(static_cast<uint16_t>(values23 >> 16)), inverse)};
  uint32_t codes[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    codes[i] = isfinite(inverse) ? __float_as_uint(__fadd_rn(products[i], 12582912.0f))
                                 : static_cast<uint32_t>(QuantizeFloatToInt8(products[i]));
  }
  return __byte_perm(__byte_perm(codes[0], codes[1], 0x0040), __byte_perm(codes[2], codes[3], 0x0040), 0x5410);
}

// Rows to one INT8 scale per row. A block handles 16 rows: lane = (row pair, 16 values), warp = K step. The values and
// scales are those of QuantizeRowsToInt8Kernel, except for the values of NaN and infinite rows, which nothing uses.
// Rows of the last tile past num_rows are zero or not written, and no output depends on them. CachedSteps > 0 keeps the
// K steps of a warp in registers, 0 reads them twice.
template <typename T, int CachedSteps>
__global__ void __launch_bounds__(kQuantizeThreads) QuantizeRowsKernel(KernelArgs args) {
  asm volatile("griddepcontrol.launch_dependents;");
  constexpr int kWarpStride = kQuantizeThreads / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int steps = args.k / kStepValues;
  const int first_row = static_cast<int>(blockIdx.x) * 16;
  const int row_in_block = lane >> 2;
  const int chunk = lane & 3;
  const uint16_t* source = static_cast<const uint16_t*>(args.input) +
                           static_cast<size_t>(first_row + row_in_block) * args.k + chunk * 16;

  uint32_t cached[CachedSteps > 0 ? CachedSteps : 1][2][8];
  const auto load = [&](uint32_t (&words)[2][8], int step) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (first_row + row_in_block + 8 * half < args.num_rows) {
        LoadGlobal32(words[half], source + static_cast<size_t>(8 * half) * args.k + step * kStepValues);
      } else {
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          words[half][w] = 0;
        }
      }
    }
  };
  // Magnitudes as integers order NaNs above infinity, so one reduction also flags NaN rows. Low half: row_in_block,
  // high half: row_in_block + 8.
  uint32_t magnitudes = 0;
  const auto take_max = [&](const uint32_t (&words)[2][8]) {
    uint32_t largest[2] = {0, 0};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        largest[half] = MaxU16x2(largest[half], words[half][w] & 0x7FFF7FFFu);
      }
    }
    magnitudes = MaxU16x2(magnitudes, MaxU16x2((largest[0] & 0xFFFFu) | (largest[1] << 16),
                                               (largest[0] >> 16) | (largest[1] & 0xFFFF0000u)));
  };
  if constexpr (CachedSteps > 0) {
#pragma unroll
    for (int i = 0; i < CachedSteps; ++i) {
      if (warp + i * kWarpStride < steps) {
        load(cached[i], warp + i * kWarpStride);
      }
    }
#pragma unroll
    for (int i = 0; i < CachedSteps; ++i) {
      if (warp + i * kWarpStride < steps) {
        take_max(cached[i]);
      }
    }
  } else {
    for (int step = warp; step < steps; step += kWarpStride) {
      load(cached[0], step);
      take_max(cached[0]);
    }
  }
  magnitudes = MaxU16x2(magnitudes, __shfl_xor_sync(0xFFFFFFFFu, magnitudes, 1));
  magnitudes = MaxU16x2(magnitudes, __shfl_xor_sync(0xFFFFFFFFu, magnitudes, 2));
  __shared__ uint32_t warp_magnitudes[kWarpStride][8];
  if (chunk == 0) {
    warp_magnitudes[warp][row_in_block] = magnitudes;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kWarpStride; ++i) {
    magnitudes = MaxU16x2(magnitudes, warp_magnitudes[i][row_in_block]);
  }
  float inverse[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float row_max = Convert<T>::ToFloat(static_cast<uint16_t>((magnitudes >> (16 * half)) & 0xFFFFu));
    if (warp == 0 && chunk == 0) {
      args.row_scales[first_row + row_in_block + 8 * half] = row_max * (1.0f / 127.0f);
    }
    inverse[half] = row_max > 0.0f && isfinite(row_max) ? 127.0f / row_max : 0.0f;
  }

  int8_t* target = args.rows_i8 + PieceOffset(first_row / kTileRows, 0, steps, kRowPieceBytes) +
                   (first_row % kTileRows >> 4) * 2 * kUnitBytes + lane * 16;
  const auto store = [&](const uint32_t (&words)[2][8], int step) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      *reinterpret_cast<uint4*>(target + static_cast<size_t>(step) * kRowPieceBytes + h * kUnitBytes) =
          make_uint4(QuantizeRowValues<T>(words[0][4 * h], words[0][4 * h + 1], inverse[0]),
                     QuantizeRowValues<T>(words[1][4 * h], words[1][4 * h + 1], inverse[1]),
                     QuantizeRowValues<T>(words[0][4 * h + 2], words[0][4 * h + 3], inverse[0]),
                     QuantizeRowValues<T>(words[1][4 * h + 2], words[1][4 * h + 3], inverse[1]));
    }
  };
  if constexpr (CachedSteps > 0) {
#pragma unroll
    for (int i = 0; i < CachedSteps; ++i) {
      if (warp + i * kWarpStride < steps) {
        store(cached[i], warp + i * kWarpStride);
      }
    }
  } else {
    for (int step = warp; step < steps; step += kWarpStride) {
      load(cached[0], step);
      store(cached[0], step);
    }
  }
  if (blockIdx.x == 0) {
    for (int i = static_cast<int>(threadIdx.x); i < args.num_blocks * kWarps * 2; i += kQuantizeThreads) {
      args.hand_overs[i] = 0;
    }
  }
  // The weights are quantized by the grid before this one, which may still run. The multiplication waits for this grid
  // only.
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void BarrierInit(uint32_t address, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" : : "r"(address), "r"(count) : "memory");
}
__device__ __forceinline__ void BarrierExpectBytes(uint32_t address, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" : : "r"(address), "r"(bytes) : "memory");
}
__device__ __forceinline__ void BarrierArrive(uint32_t address) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" : : "r"(address) : "memory");
}
__device__ __forceinline__ void BarrierWait(uint32_t address, int parity) {
  uint32_t done;
  do {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n"
        "}"
        : "=r"(done) : "r"(address), "r"(parity) : "memory");
  } while (done == 0);
}
__device__ __forceinline__ void BulkCopy(uint32_t target, const void* source, uint32_t bytes, uint32_t barrier) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               : : "r"(target), "l"(source), "r"(bytes), "r"(barrier) : "memory");
}

// accumulators += (16 x 32 INT8) * (32 x 8 INT8), exact in INT32 for K <= (2^31 - 1) / 127^2
__device__ __forceinline__ void MultiplyAccumulate(int (&accumulators)[4], const uint4& rows, const uint2& weights) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(accumulators[0]), "+r"(accumulators[1]), "+r"(accumulators[2]), "+r"(accumulators[3])
      : "r"(rows.x), "r"(rows.y), "r"(rows.z), "r"(rows.w), "r"(weights.x), "r"(weights.y));
}

__device__ __forceinline__ uint4 LoadShared16(uint32_t address) {
  uint4 value;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "r"(address) : "memory");
  return value;
}

__device__ __forceinline__ uint2 LoadShared8(uint32_t address) {
  uint2 value;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(value.x), "=r"(value.y) : "r"(address) : "memory");
  return value;
}
__device__ __forceinline__ float LoadShared4(uint32_t address) {
  float value;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(value) : "r"(address) : "memory");
  return value;
}

// A range of K steps of one tile.
struct Segment {
  int row_tile;
  int column_tile;
  int first_step;
  int end_step;
};

// The tiles x K steps are one sequence that is cut into num_blocks equal ranges, so all SMs finish together. INT32 sums
// are exact, so the cuts do not change a bit. A block starts with the tile that the next block continues and ends with
// the one that the block before it started, so the sums of a cut tile are usually complete when its last block needs them
// (see AddOtherBlocks). If the column index runs fastest, blocks of different row tiles tend to read the same weights at
// the same time, which a small L2 cache needs; otherwise a block keeps its weights for as many tiles as it can.
struct Schedule {
  int steps;
  bool columns_first;
  int tiles_per_line;
  int first_tile;
  int first_tile_step;
  int end_tile;
  int end_tile_step;
  int num_segments;
  int first_tile_block;  // the block with the first K step of first_tile

  __device__ __forceinline__ Schedule(const KernelArgs& args, int block) {
    steps = args.k / kStepValues;
    const int row_tiles = (args.num_rows + kTileRows - 1) / kTileRows;
    const int column_tiles = (args.n + kTileColumns - 1) / kTileColumns;
    columns_first = args.columns_first;
    tiles_per_line = columns_first ? column_tiles : row_tiles;
    const int64_t total = static_cast<int64_t>(row_tiles) * column_tiles * steps / args.grain;
    const int first = static_cast<int>(total * block / args.num_blocks) * args.grain;
    const int end = static_cast<int>(total * (block + 1) / args.num_blocks) * args.grain;
    first_tile = first / steps;
    first_tile_step = first - first_tile * steps;
    end_tile = end / steps;
    end_tile_step = end - end_tile * steps;
    num_segments = end_tile - first_tile + (end_tile_step != 0 ? 1 : 0);
    // Only a sequence of single K steps (grain 1) cuts tiles. The last block that starts at or before step s is the
    // largest one below (s + 1) * num_blocks / total.
    first_tile_block = first_tile_step == 0
                           ? block
                           : static_cast<int>(((static_cast<int64_t>(first_tile) * steps + 1) * args.num_blocks +
                                               total - 1) /
                                              total) -
                                 1;
  }
  __device__ __forceinline__ Segment operator[](int index) const {
    // The tile cut at the end of the range goes first and the one cut at its begin last.
    const int cut_end = end_tile_step != 0 ? 1 : 0;
    const int cut_begin = first_tile_step != 0 ? 1 : 0;
    int tile;
    if (index < cut_end) {
      tile = end_tile;
    } else if (cut_begin && index == num_segments - 1) {
      tile = first_tile;
    } else {
      tile = first_tile + cut_begin + index - cut_end;
    }
    Segment segment;
    const int line = tile / tiles_per_line;
    const int position = tile - line * tiles_per_line;
    segment.row_tile = columns_first ? line : position;
    segment.column_tile = columns_first ? position : line;
    segment.first_step = tile == first_tile ? first_tile_step : 0;
    segment.end_step = tile == end_tile ? end_tile_step : steps;
    return segment;
  }
};

// Issues the copies of one stage after the other, ahead of their use.
struct Loader {
  int segment_index = 0;
  int step = 0;
  int issued = 0;
  Segment segment;

  __device__ __forceinline__ Loader(const Schedule& schedule) : segment(schedule[0]) { step = segment.first_step; }
  __device__ __forceinline__ void Issue(const KernelArgs& args, const Schedule& schedule, uint32_t shared) {
    if (segment_index == schedule.num_segments) {
      return;
    }
    const int slot = issued % kStages;
    const uint32_t full = shared + kBarrierOffset + slot * 8;
    if (issued >= kStages) {
      BarrierWait(full + kStages * 8, (issued / kStages - 1) & 1);
    }
    // The scales arrive with the last K step: any block of a tile can be the one that writes its output.
    const bool last = step + 1 == segment.end_step;
    BarrierExpectBytes(full, last ? kStageBytes : kColumnScaleOffset);
    const uint32_t target = shared + slot * kStageBytes;
    if (last) {
      BulkCopy(target + kColumnScaleOffset, args.column_scales + segment.column_tile * kTileColumns,
               kRowScaleOffset - kColumnScaleOffset, full);
      BulkCopy(target + kRowScaleOffset, args.row_scales + segment.row_tile * kTileRows, kStageBytes - kRowScaleOffset,
               full);
    }
    BulkCopy(target, args.weights_i8 + PieceOffset(segment.column_tile, step, schedule.steps, kColumnPieceBytes),
             kColumnPieceBytes, full);
    BulkCopy(target + kColumnPieceBytes,
             args.rows_i8 + PieceOffset(segment.row_tile, step, schedule.steps, kRowPieceBytes), kRowPieceBytes, full);
    ++issued;
    if (++step == segment.end_step && ++segment_index < schedule.num_segments) {
      segment = schedule[segment_index];
      step = segment.first_step;
    }
  }
};

// Lanes of a pair (part differs in bit `distance`) swap words: the lower lane keeps low and gets the other low, the
// upper lane keeps high and gets the other high.
__device__ __forceinline__ void ExchangePairs(uint32_t& low, uint32_t& high, int part, int distance) {
  const bool upper = (part & distance) != 0;
  const uint32_t received = __shfl_xor_sync(0xFFFFFFFFu, upper ? low : high, distance);
  low = upper ? received : low;
  high = upper ? high : received;
}

// The floating-point projection of ProjectNonFinite for either weight layout.
template <typename T, int Bits>
__device__ __forceinline__ float ProjectUnquantized(const KernelArgs& args, int row, int column) {
  const uint16_t* input = static_cast<const uint16_t*>(args.input) + static_cast<size_t>(row) * args.k;
  const uint16_t* scales = static_cast<const uint16_t*>(args.weight_scales) + column;
  float sum = 0.0f;
  for (int first = 0; first < args.k; first += 16) {
    const uint4 codes =
        WeightColumn<Bits>(args.weights, args.k, column, first % kStepValues / 16).Load(first / kStepValues);
    const uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
    const float scale = Convert<T>::ToFloat(scales[static_cast<size_t>(first / args.block_size) * args.n]);
    for (int i = 0; i < 16; ++i) {
      const int byte = i & 3;
      const int code = static_cast<int>((words[i >> 2] >> (8 * byte)) & 0xFFu) - 128;
      const float weight = Convert<T>::Round(static_cast<float>(code) * scale);
      sum = fmaf(Convert<T>::ToFloat(input[first + (i >> 2) * 2 + (byte & 1) * 8 + (byte >> 1)]), weight, sum);
    }
  }
  return sum;
}

// Outputs with a NaN or infinite scale on either side, from the unquantized operands.
template <typename T, int Bits>
__device__ __noinline__ void StoreNonFinite(const KernelArgs& args, int row, int first_column, int lane_column) {
  const float row_scale = args.row_scales[row];
  for (int tile = 0; tile < kWarpColumns / 8; ++tile) {
    for (int i = 0; i < 2; ++i) {
      const int column = first_column + tile * 8 + lane_column + i;
      if (column >= args.n) {
        return;
      }
      const float column_scale = args.column_scales[column];
      if (isfinite(row_scale) && isfinite(column_scale)) {
        continue;
      }
      const float value = isnan(row_scale)      ? row_scale
                          : isnan(column_scale) ? column_scale
                                                : ProjectUnquantized<T, Bits>(args, row, column);
      const uint32_t packed = Convert<T>::Pack(value, value);
      reinterpret_cast<uint16_t*>(args.output)[static_cast<size_t>(row) * args.n + column] =
          static_cast<uint16_t>(packed & 0xFFFFu);
    }
  }
}

using TileSums = int[kWarpRows / 16][kWarpColumns / 8][4];

// Completes the sums of a warp for a tile that several blocks share. The blocks get here in any order. Each one claims its
// K steps, adds the sums of those that claimed before it, and stores the result for the next one, until the last one has
// all of them and returns true. A block waits only for blocks that have claimed the tile, which therefore run already, so
// this cannot deadlock in whatever order and however few at a time the blocks are scheduled.
__device__ __forceinline__ bool AddOtherBlocks(const KernelArgs& args, TileSums& sums, int first_block, int own_steps,
                                               int all_steps, int warp, int lane) {
  const int slot = first_block * kWarps + warp;
  int* claimed = args.hand_overs + 2 * slot;
  int* stored = claimed + 1;
  int before = lane == 0 ? atomicAdd(claimed, own_steps) : 0;
  before = __shfl_sync(0xFFFFFFFFu, before, 0);
  int4* memory = reinterpret_cast<int4*>(args.partial_sums) + static_cast<size_t>(slot) * kAccumulators * 8 + lane;
  if (before > 0) {
    int available;
    do {
      asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(available) : "l"(stored) : "memory");
    } while (available != before);
#pragma unroll
    for (int m = 0; m < kWarpRows / 16; ++m) {
#pragma unroll
      for (int c = 0; c < kWarpColumns / 8; ++c) {
        const int4 other = memory[(m * (kWarpColumns / 8) + c) * 32];
        sums[m][c][0] += other.x;
        sums[m][c][1] += other.y;
        sums[m][c][2] += other.z;
        sums[m][c][3] += other.w;
      }
    }
  }
  if (before + own_steps == all_steps) {
    return true;
  }
  __syncwarp();  // every lane has read the sums that this overwrites
#pragma unroll
  for (int m = 0; m < kWarpRows / 16; ++m) {
#pragma unroll
    for (int c = 0; c < kWarpColumns / 8; ++c) {
      memory[(m * (kWarpColumns / 8) + c) * 32] =
          make_int4(sums[m][c][0], sums[m][c][1], sums[m][c][2], sums[m][c][3]);
    }
  }
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  __syncwarp();
  if (lane == 0) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;" : : "l"(stored), "r"(before + own_steps) : "memory");
  }
  return false;
}

// One block per SM. Every warp computes its 64 x 64 part of a tile from shared memory at its own pace: a stage only
// waits for its copies, and is refilled when the last warp has left it.
template <typename T, int Bits>
__global__ void __launch_bounds__(kThreads, 1) MultiplyKernel(KernelArgs args) {
  extern __shared__ __align__(128) uint8_t shared_memory[];
  const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(shared_memory));
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_row = (warp >> 1) * kWarpRows;  // neighboring warps are on different sub-cores
  const int warp_column = (warp & 1) * kWarpColumns;

  if (tid == 0) {
#pragma unroll
    for (int slot = 0; slot < kStages; ++slot) {
      BarrierInit(shared + kBarrierOffset + slot * 8, 1);
      BarrierInit(shared + kBarrierOffset + (kStages + slot) * 8, kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const Schedule schedule(args, static_cast<int>(blockIdx.x));
  Loader loader(schedule);
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < kStages - 1; ++i) {
      loader.Issue(args, schedule, shared);
    }
  }

  const uint32_t weight_units = shared + (warp_column >> 3) * kUnitBytes + lane * 16;
  const uint32_t row_units = shared + kColumnPieceBytes + (warp_row >> 4) * 2 * kUnitBytes + lane * 16;
  const int part = lane & 3;
  int slot = 0;
  int parity = 0;
  for (int index = 0; index < schedule.num_segments; ++index) {
    const Segment segment = schedule[index];
    const int first_row = segment.row_tile * kTileRows + warp_row;
    const int first_column = segment.column_tile * kTileColumns + warp_column;
    const bool active = first_row < args.num_rows && first_column < args.n;
    TileSums sums;
#pragma unroll
    for (int m = 0; m < kWarpRows / 16; ++m) {
#pragma unroll
      for (int c = 0; c < kWarpColumns / 8; ++c) {
        sums[m][c][0] = sums[m][c][1] = sums[m][c][2] = sums[m][c][3] = 0;
      }
    }

    float2 column_scales[kWarpColumns / 8];
    float row_scales[kWarpRows / 8];
    for (int step = segment.first_step; step < segment.end_step; ++step) {
      const uint32_t stage = slot * kStageBytes;
      const uint32_t full = shared + kBarrierOffset + slot * 8;
      BarrierWait(full, parity);
      if (active) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint2 weights[kWarpColumns / 8];
          uint4 rows[kWarpRows / 16];
#pragma unroll
          for (int c = 0; c < kWarpColumns / 8; ++c) {
            weights[c] = LoadShared8(weight_units + stage + c * kUnitBytes + h * 8);
          }
#pragma unroll
          for (int m = 0; m < kWarpRows / 16; ++m) {
            rows[m] = LoadShared16(row_units + stage + (2 * m + h) * kUnitBytes);
          }
#pragma unroll
          for (int m = 0; m < kWarpRows / 16; ++m) {
#pragma unroll
            for (int c = 0; c < kWarpColumns / 8; ++c) {
              MultiplyAccumulate(sums[m][c], rows[m], weights[c]);
            }
          }
        }
      }
      if (step + 1 == segment.end_step) {
#pragma unroll
        for (int c = 0; c < kWarpColumns / 8; ++c) {
          const uint2 pair = LoadShared8(shared + stage + kColumnScaleOffset + (warp_column + c * 8 + part * 2) * 4);
          column_scales[c] = make_float2(__uint_as_float(pair.x), __uint_as_float(pair.y));
        }
#pragma unroll
        for (int i = 0; i < kWarpRows / 8; ++i) {
          row_scales[i] = LoadShared4(shared + stage + kRowScaleOffset + (warp_row + i * 8 + (lane >> 2)) * 4);
        }
      }
      __syncwarp();  // lane 0 releases the stage for all lanes
      if (lane == 0) {
        BarrierArrive(full + kStages * 8);
        if (warp == 0) {
          loader.Issue(args, schedule, shared);
        }
      }
      if (++slot == kStages) {
        slot = 0;
        parity ^= 1;
      }
    }

    if (!active) {
      continue;
    }
    const int own_steps = segment.end_step - segment.first_step;
    if (own_steps != schedule.steps) {
      const int first_block = segment.first_step == 0 ? static_cast<int>(blockIdx.x) : schedule.first_tile_block;
      if (!AddOtherBlocks(args, sums, first_block, own_steps, schedule.steps, warp, lane)) {
        continue;
      }
    }

    // A lane has two columns of each of the 8 x 8 tiles of its rows. The four lanes of a row exchange them so that each
    // stores 16 neighboring columns at once.
    bool finite = true;
#pragma unroll
    for (int c = 0; c < kWarpColumns / 8; ++c) {
      finite = finite && (first_column + c * 8 >= args.n ||
                          (isfinite(column_scales[c].x) && isfinite(column_scales[c].y)));
    }
#pragma unroll
    for (int half_tile = 0; half_tile < kWarpRows / 8; ++half_tile) {
      const int m = half_tile >> 1;
      const int half = half_tile & 1;
      const int row = first_row + half_tile * 8 + (lane >> 2);
      const float row_scale = row_scales[half_tile];
      finite = finite && (row >= args.num_rows || isfinite(row_scale));
      T* target = static_cast<T*>(args.output) + static_cast<size_t>(row) * args.n + first_column;
      uint32_t pairs[kWarpColumns / 8];
#pragma unroll
      for (int c = 0; c < kWarpColumns / 8; ++c) {
        pairs[c] = Convert<T>::Pack(static_cast<float>(sums[m][c][2 * half]) * row_scale * column_scales[c].x,
                                    static_cast<float>(sums[m][c][2 * half + 1]) * row_scale * column_scales[c].y);
      }
      // Lane `part` gets tiles 2 * part and 2 * part + 1.
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ExchangePairs(pairs[i], pairs[i + 4], part, 2);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        ExchangePairs(pairs[i], pairs[i + 2], part, 1);
        ExchangePairs(pairs[i + 4], pairs[i + 6], part, 1);
      }
      if (row < args.num_rows && first_column + part * 16 < args.n) {
        // Word 2 * i + j is from lane i and tile j.
        StoreGlobal32(target + part * 16, pairs[0], pairs[2], pairs[4], pairs[6], pairs[1], pairs[3], pairs[5],
                      pairs[7]);
      }
    }
    if (!__all_sync(0xFFFFFFFFu, finite)) {
      __syncwarp();
      for (int half_tile = 0; half_tile < kWarpRows / 8; ++half_tile) {
        const int row = first_row + half_tile * 8 + (lane >> 2);
        if (row < args.num_rows) {
          StoreNonFinite<T, Bits>(args, row, first_column, part * 2);
        }
      }
    }
  }
}

constexpr size_t Align(size_t bytes) { return (bytes + 255) & ~size_t{255}; }

struct Layout {
  size_t rows_i8;
  size_t row_scales;
  size_t weights_i8;
  size_t column_scales;
  size_t partial_sums;
  size_t hand_overs;
  size_t total;
};

Layout GetLayout(int num_rows, int n, int k, int num_blocks) {
  const size_t rows = static_cast<size_t>((num_rows + kTileRows - 1) / kTileRows) * kTileRows;
  const size_t columns = static_cast<size_t>((n + kTileColumns - 1) / kTileColumns) * kTileColumns;
  Layout layout{};
  layout.rows_i8 = 0;
  layout.row_scales = layout.rows_i8 + Align(rows * k);
  layout.weights_i8 = layout.row_scales + Align(rows * sizeof(float));
  layout.column_scales = layout.weights_i8 + Align(columns * k);
  layout.partial_sums = layout.column_scales + Align(columns * sizeof(float));
  layout.hand_overs = layout.partial_sums + Align(static_cast<size_t>(num_blocks) * kPartialBytes);
  layout.total = layout.hand_overs + Align(static_cast<size_t>(num_blocks) * kWarps * 2 * sizeof(int));
  return layout;
}

struct Partition {
  int num_blocks;
  int grain;  // K steps per unit of work that stays in one block
};

// Whole tiles per block if the SMs are busy enough with them, else the cut into K ranges that is done first.
Partition GetPartition(int num_rows, int n, int k, int num_sms) {
  const int steps = k / kStepValues;
  const int tiles = ((num_rows + kTileRows - 1) / kTileRows) * ((n + kTileColumns - 1) / kTileColumns);
  const int tiles_per_block = (tiles + num_sms - 1) / num_sms;
  Partition best{(tiles + tiles_per_block - 1) / tiles_per_block, steps};
  int best_time = tiles_per_block * steps;
  const auto consider = [&](int num_blocks, int hand_overs) {
    const int time = (tiles * steps + num_blocks - 1) / num_blocks + hand_overs * kHandOverSteps;
    if (time < best_time) {
      best_time = time;
      best = {num_blocks, 1};
    }
  };
  for (int blocks_per_tile = 2; blocks_per_tile * tiles <= num_sms && blocks_per_tile <= steps; ++blocks_per_tile) {
    consider(blocks_per_tile * tiles, blocks_per_tile - 1);
  }
  if (num_sms <= tiles * steps) {
    consider(num_sms, (num_sms + tiles - 1) / tiles);
  }
  return best;
}

void LaunchGrid(void (*kernel)(KernelArgs), int num_blocks, int num_threads, size_t shared_memory, bool overlap,
                cudaStream_t stream, const KernelArgs& args) {
  cudaLaunchConfig_t config{};
  config.gridDim = num_blocks;
  config.blockDim = num_threads;
  config.dynamicSmemBytes = shared_memory;
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = overlap ? 1 : 0;
  if (shared_memory != 0) {
    CUDA_CALL_THROW(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(shared_memory)));
  }
  CUDA_CALL_THROW(cudaLaunchKernelEx(&config, kernel, args));
}

template <typename T, int Bits>
void LaunchTyped(KernelArgs args, int max_rows, int num_sms, cudaStream_t stream) {
  const int total_rows = args.num_rows;
  for (int first_row = 0; first_row < total_rows; first_row += max_rows) {
    args.num_rows = std::min(max_rows, total_rows - first_row);
    const Partition partition = GetPartition(args.num_rows, args.n, args.k, num_sms);
    args.num_blocks = partition.num_blocks;
    args.grain = partition.grain;
    if (first_row == 0) {
      LaunchGrid(QuantizeWeightsKernel<T, Bits>, args.n / 8, kQuantizeThreads, 0, false, stream, args);
    }
    void (*quantize_rows)(KernelArgs) = args.k <= 2048   ? QuantizeRowsKernel<T, 2>
                                        : args.k <= 4096 ? QuantizeRowsKernel<T, 4>
                                                         : QuantizeRowsKernel<T, 0>;
    // Later launches reuse the memory of the rows, which the multiplication before them still reads.
    LaunchGrid(quantize_rows, (args.num_rows + 15) / 16, kQuantizeThreads, 0, first_row == 0, stream, args);
    LaunchGrid(MultiplyKernel<T, Bits>, args.num_blocks, kThreads, kSharedMemoryBytes, true, stream, args);
    args.input = static_cast<const uint16_t*>(args.input) + static_cast<size_t>(max_rows) * args.k;
    args.output = static_cast<uint16_t*>(args.output) + static_cast<size_t>(max_rows) * args.n;
  }
}

int GetMaxRowsPerLaunch(int k, bool integrated) {
  // All rows are read again for every column tile, so their INT8 copy has to stay in the L2 cache.
  const int bytes = (integrated ? 8 : 32) * 1024 * 1024;
  return std::max(bytes / k / kTileRows, 4) * kTileRows;
}

}  // namespace

bool IsSupported(int n, int k, int block_size) {
  return n % 16 == 0 && k % kStepValues == 0 && block_size >= 16 && (block_size & (block_size - 1)) == 0 &&
         k % block_size == 0;
}

bool IsAvailable(int device) {
  // CUDA reports the attributes of a kernel for the image on the current device.
  int previous_device = -1;
  if (cudaGetDevice(&previous_device) != cudaSuccess ||
      (previous_device != device && cudaSetDevice(device) != cudaSuccess)) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  const auto restore_device = gsl::finally([previous_device, device]() {
    if (previous_device != device) {
      ORT_IGNORE_RETURN_VALUE(CUDA_CALL(cudaSetDevice(previous_device)));
    }
  });
  static onnxruntime::cuda::CudaPerDeviceFlag available;
  return available.Get(
      [](int /*device*/) { return onnxruntime::cuda::KernelImagesAtLeast(120, MultiplyKernel<__nv_bfloat16, 8>); });
}

size_t GetWorkspaceSize(int64_t num_rows, int n, int k, int num_sms, bool integrated) {
  const int64_t rows = std::min<int64_t>(num_rows, GetMaxRowsPerLaunch(k, integrated));
  return GetLayout(static_cast<int>(rows), n, k, num_sms).total;
}

void Launch(const Params& params, void* workspace, int num_sms, bool integrated, cudaStream_t stream) {
  const int max_rows = GetMaxRowsPerLaunch(params.k, integrated);
  const Layout layout = GetLayout(std::min(params.num_rows, max_rows), params.n, params.k, num_sms);
  uint8_t* base = static_cast<uint8_t*>(workspace);
  KernelArgs args{};
  args.input = params.input;
  args.weights = params.weights;
  args.weight_scales = params.weight_scales;
  args.output = params.output;
  args.rows_i8 = reinterpret_cast<int8_t*>(base + layout.rows_i8);
  args.row_scales = reinterpret_cast<float*>(base + layout.row_scales);
  args.weights_i8 = reinterpret_cast<int8_t*>(base + layout.weights_i8);
  args.column_scales = reinterpret_cast<float*>(base + layout.column_scales);
  args.partial_sums = reinterpret_cast<int32_t*>(base + layout.partial_sums);
  args.hand_overs = reinterpret_cast<int*>(base + layout.hand_overs);
  args.num_rows = params.num_rows;
  args.n = params.n;
  args.k = params.k;
  args.block_size = params.block_size;
  args.columns_first = integrated;
  if (params.is_bf16) {
    params.weight_bits == 4 ? LaunchTyped<__nv_bfloat16, 4>(args, max_rows, num_sms, stream)
                            : LaunchTyped<__nv_bfloat16, 8>(args, max_rows, num_sms, stream);
  } else {
    params.weight_bits == 4 ? LaunchTyped<half, 4>(args, max_rows, num_sms, stream)
                            : LaunchTyped<half, 8>(args, max_rows, num_sms, stream);
  }
}

}  // namespace onnxruntime::llm::kernels::w8a8_prefill
