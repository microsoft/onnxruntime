// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Split-KV GQA verification with Hopper warpgroup MMAs (wgmma): a speculative verify step has up to 32 query tokens of a
// request, so one KV head's 16-row query group gives up to 512 query rows over the same keys. Each block takes four
// query tokens (64 rows), one KV head and one KV split, and walks its split in tiles of 128 keys. The keys and values
// of a tile are loaded and converted (to BF16 and FP16) once for the four tokens, and one m64n128 warpgroup MMA chain replaces
// sixteen m16n8 tiles per token, so a tile takes about a quarter of the instructions of PagedGqaDecodeKernel.
//
// Tiles in shared memory use the 128-byte swizzled layout: the loads are contiguous along the head dimension, and the
// XOR of the row index into the 16-byte chunk index spreads both a row's chunks and a chunk's rows over the banks.
// Without it the stores took 8 times the shared-memory cycles, or the loads 5 times the L1 cycles, and either one
// bounded the kernel.
//
// Compiled at 90a only (cmake/onnxruntime_cuda_source_filters.cmake); PlanPagedGqaDecode selects it on SM 9.0.

#include "contrib_ops/cuda/bert/paged_gqa_decode.h"
#include "contrib_ops/cuda/bert/paged_gqa_decode.cuh"

#include <cfloat>
#include <cstdint>

#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

using namespace paged_gqa;

constexpr int kTokens = kPagedGqaVerifyBlockTokens;  // query tokens of a block, one per warp
constexpr int kKeys = kPagedGqaVerifyTileKeys;       // keys of a tile
constexpr int kChunks = kKeys / 16;                  // 16-byte cache chunks of K (and of V) per thread and tile
constexpr int kQueryRows = kTokens * kRows;

// D (64 rows x 128 columns, FP32): warp w holds rows 16 w .. 16 w + 15; d[4 j + 2 h + c] is row g + 8 h, column
// 8 j + 2 t + c of lane (g, t), as mma.sync's m16n8 fragments.
__device__ __forceinline__ void WgmmaQK(float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(desc_a), "l"(desc_b));
}

// A from registers (mma.sync's m16n8k16 A fragment per warp), B [k = keys][n = dims] row-major (transposed).
__device__ __forceinline__ void WgmmaPV(float (&d)[64], const uint32_t (&a)[4], uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, {%64, %65, %66, %67}, %68, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}

__device__ __forceinline__ void WgmmaFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }

__device__ __forceinline__ void WgmmaCommitAndWait() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

// Descriptor of a 128-byte swizzled tile. `lead_bytes` is the distance between its 64-column panels (row-major B only).
__device__ __forceinline__ uint64_t TileDescriptor(const void* tile, int lead_bytes) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
  return static_cast<uint64_t>((addr >> 4) & 0x3FFF) | (static_cast<uint64_t>((lead_bytes >> 4) & 0x3FFF) << 16) |
         (static_cast<uint64_t>(1024 >> 4) << 32) | (1ull << 62);
}

// A [rows][128] FP16 tile is two panels of 64 columns. The 16-byte chunk c (of 16 per row) of row r is chunk
// (c % 8) ^ (r % 8) of the panel's 128-byte row r.
__device__ __forceinline__ half* TileChunk(half* tile, int rows, int r, int c) {
  return tile + (c >> 3) * rows * 64 + r * 64 + (((c & 7) ^ (r & 7)) * 8);
}

// The step's cache slots are written by the prologue, so these loads must stay behind PdlWait(): volatile, because the
// compiler may move a plain asm or an __ldg load (read-only data) across it.
__device__ __forceinline__ uint4 LoadCacheChunk(const uint8_t* ptr) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

// 16 INT8 values of one row (dims [16 dc, 16 dc + 16)) -> two chunks, in BF16 for the keys and FP16 for the values.
// Lanes of the second panel store their halves in the opposite order, so the eight lanes of a row hit eight different
// 16-byte bank groups.
template <bool kBf16>
__device__ __forceinline__ void StoreConverted(half* tile, const uint4& v, int row, int dc) {
  const int swap = dc >> 2;
  const auto convert = [](uint32_t codes, uint32_t& lo, uint32_t& hi) {
    if constexpr (kBf16) {
      Int8x4ToBf16x2x2(codes, lo, hi);
    } else {
      Int8x4ToHalf2x2(codes, lo, hi);
    }
  };
  uint4 a, b;
  convert(swap ? v.z : v.x, a.x, a.y);
  convert(swap ? v.w : v.y, a.z, a.w);
  convert(swap ? v.x : v.z, b.x, b.y);
  convert(swap ? v.y : v.w, b.z, b.w);
  *reinterpret_cast<uint4*>(TileChunk(tile, kKeys, row, 2 * dc + swap)) = a;
  *reinterpret_cast<uint4*>(TileChunk(tile, kKeys, row, 2 * dc + 1 - swap)) = b;
}

struct TokenRange {
  RequestRange range;
  bool active;  // false for the padding tokens of the last block
};

// Dynamic shared memory of a block: the tiles take 80 KB, and a kernel may declare only 48 KB statically. The kernel has no
// static shared variables, so this starts at the aligned base of the shared window.
struct alignas(1024) BlockTiles {
  half q[kQueryRows * kHead];
  half k[kKeys * kHead];
  half v[kKeys * kHead];
  TokenRange token_ranges[kTokens];
};
extern __shared__ __align__(1024) unsigned char block_tiles[];

// Grid (splits, kv heads, token blocks). Every block writes the unnormalized partial of its rows (split maximum -inf when
// it saw no key), which PagedGqaDecodeCombineKernel merges.
__global__ void __launch_bounds__(128, 2) PagedGqaVerifySm90Kernel(const PagedGqaDecodeParams p) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int split = static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  const int q = static_cast<int>(blockIdx.z) * kTokens + warp;
  const int group = p.num_heads / p.kv_heads;

  BlockTiles& tiles = *reinterpret_cast<BlockTiles*>(block_tiles);
  half* const q_tile = tiles.q;
  half* const k_tile = tiles.k;
  half* const v_tile = tiles.v;
  TokenRange* const token_ranges = tiles.token_ranges;

  // As in PagedGqaDecodeKernel: with metadata_ready the range lookup overlaps the producer of Q and the cache.
  if (!p.metadata_ready) onnxruntime::cuda::PdlWait();
  {
    TokenRange r{};
    if (q < p.tokens) {
      r.range = GetRange(p, q);
      r.active = true;
    }
    if (lane == 0) token_ranges[warp] = r;
  }
  if (p.metadata_ready) onnxruntime::cuda::PdlWait();
  const ScoreScale score_scale = SplitScoreScale(p.scale, p.qk_scale_mult != nullptr ? *p.qk_scale_mult : 1.0f);

  // Q: warp w copies its token's rows, in BF16 and with their part of the scale, to rows 16 w + r. Eight consecutive
  // lanes cover one 128-byte row of a panel. Not __ldg: Q's producer may still be running before PdlWait(), and ptxas
  // hoisted read-only loads above it.
  {
    const __nv_bfloat16* rows =
        p.query + (static_cast<int64_t>(q) * p.num_heads + static_cast<int64_t>(hk) * group) * kHead;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = lane + 32 * i;
      const int r = c >> 4;
      const uint4 v = q < p.tokens && r < group ? *reinterpret_cast<const uint4*>(rows + r * kHead + (c & 15) * 8)
                                                : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(TileChunk(q_tile, kQueryRows, kRows * warp + r, c & 15)) =
          make_uint4(MulBf16x2(v.x, score_scale.query), MulBf16x2(v.y, score_scale.query),
                     MulBf16x2(v.z, score_scale.query), MulBf16x2(v.w, score_scale.query));
    }
  }
  __syncthreads();

  const uint64_t q_desc = TileDescriptor(q_tile, 16);
  const uint64_t k_desc = TileDescriptor(k_tile, 16);
  const uint64_t v_desc = TileDescriptor(v_tile, kKeys * 128);
  const TokenRange self = token_ranges[warp];
  const RequestRange& me = self.range;
  float m[2] = {-INFINITY, -INFINITY};  // running max (log2 domain) of rows g and g + 8
  float l[2] = {0.0f, 0.0f};
  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.0f;

  const int64_t head_stride = static_cast<int64_t>(p.kv_heads) * kHead;  // bytes between consecutive cache slots
  const uint8_t* const key_cache = static_cast<const uint8_t*>(p.key_cache);
  const uint8_t* const value_cache = static_cast<const uint8_t*>(p.value_cache);
  // One pass per distinct request among the block's tokens: a single pass unless the block straddles requests. Warps
  // whose token belongs to another request take part in the warpgroup MMAs with P = 0.
  for (int pass = 0; pass < kTokens; ++pass) {
    const TokenRange lead = token_ranges[pass];
    if (!lead.active) continue;
    const int b = lead.range.batch_index;
    bool first = true;
    int lo = lead.range.lo;
    int hi = lead.range.hi;
    for (int i = 0; i < kTokens; ++i) {
      if (token_ranges[i].active && token_ranges[i].range.batch_index == b) {
        first = first && i >= pass;
        lo = min(lo, token_ranges[i].range.lo);
        hi = max(hi, token_ranges[i].range.hi);
      }
    }
    if (!first) continue;
    const bool mine = self.active && me.batch_index == b;
    const int* table = p.block_table + static_cast<int64_t>(b) * p.max_blocks_per_seq;
    const int tile0 = lo / kKeys;
    const int tile_count = (hi + kKeys - 1) / kKeys - tile0;
    const int per = tile_count / p.num_splits;
    const int rem = tile_count % p.num_splits;
    const int begin = tile0 + split * per + min(split, rem);
    const int end = begin + per + (split < rem ? 1 : 0);

    // The next tile's cache chunks stay in flight while the current tile is computed: thread tid loads dims
    // [16 (tid % 8), +16) of keys tid / 8 + 16 i.
    uint4 k_raw[kChunks];
    uint4 v_raw[kChunks];
    const auto load_tile = [&](int tile) {
      if (tile >= end) return false;
      const int key0 = tile * kKeys;
      const int page = key0 / p.block_size;
      const int blk = page < p.max_blocks_per_seq ? __ldg(table + page) : -1;
      if (blk < 0 || blk >= p.num_blocks) return false;
      const int64_t slot = static_cast<int64_t>(blk) * p.block_size + (key0 - page * p.block_size);
      const int64_t base = (slot * p.kv_heads + hk) * kHead;
#pragma unroll
      for (int i = 0; i < kChunks; ++i) {
        const int64_t offset = base + ((tid >> 3) + 16 * i) * head_stride + (tid & 7) * 16;
        k_raw[i] = LoadCacheChunk(key_cache + offset);
        v_raw[i] = LoadCacheChunk(value_cache + offset);
      }
      return true;
    };

    bool next_ok = load_tile(begin);
    for (int tile = begin; tile < end; ++tile) {
      const bool ok = next_ok;  // false: the page is not mapped, so its keys are invisible
      if (ok) {
#pragma unroll
        for (int i = 0; i < kChunks; ++i) {
          StoreConverted<true>(k_tile, k_raw[i], (tid >> 3) + 16 * i, tid & 7);
          StoreConverted<false>(v_tile, v_raw[i], (tid >> 3) + 16 * i, tid & 7);
        }
        // Before the next loads are issued: the fence waits for the thread's outstanding global loads.
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      __syncthreads();
      next_ok = load_tile(tile + 1);
      if (ok) {
        float s[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) s[i] = 0.0f;
        WgmmaFence();
        // k-step i covers columns [16 (i % 4), +16) of panel i / 4.
#pragma unroll
        for (int i = 0; i < kHead / 16; ++i) {
          WgmmaQK(s, q_desc + (i >> 2) * (kQueryRows * 128 / 16) + (i & 3) * 2,
                  k_desc + (i >> 2) * (kKeys * 128 / 16) + (i & 3) * 2);
        }
        WgmmaCommitAndWait();

        // Scaled before the masking: the scale may be negative, which would turn a masked -inf into +inf.
#pragma unroll
        for (int i = 0; i < 64; ++i) s[i] *= score_scale.sum;
        const int key0 = tile * kKeys;
        const bool all_visible = mine && key0 >= me.lo && key0 + kKeys <= me.step_begin;
        if (!all_visible) {
#pragma unroll
          for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int pos = key0 + 8 * j + 2 * t + c;
              const int rel = pos - me.step_begin;  // < 32 for every visible key of the step
              const bool visible =
                  mine && pos >= me.lo && pos < me.hi && (rel < 0 || ((me.step_mask >> rel) & 1u) != 0);
              if (!visible) s[4 * j + c] = s[4 * j + 2 + c] = -INFINITY;
            }
          }
        }

        // Online softmax over the tile's keys for rows g (h = 0) and g + 8 (h = 1).
        float ref[2];
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float tile_max = -INFINITY;
#pragma unroll
          for (int j = 0; j < kKeys / 8; ++j) tile_max = fmaxf(tile_max, fmaxf(s[4 * j + 2 * h], s[4 * j + 2 * h + 1]));
          tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
          tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2));
          const float new_max = fmaxf(m[h], tile_max);
          ref[h] = new_max == -INFINITY ? 0.0f : new_max;
          alpha[h] = m[h] == -INFINITY ? 0.0f : Exp2(m[h] - ref[h]);
          m[h] = new_max;
        }
        float sum[2] = {0.0f, 0.0f};
        uint32_t pf[kKeys / 16][4];
#pragma unroll
        for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float p0 = Exp2(s[4 * j + 2 * h] - ref[h]);
            const float p1 = Exp2(s[4 * j + 2 * h + 1] - ref[h]);
            sum[h] += p0 + p1;
            pf[j >> 1][(j & 1) * 2 + h] = FloatsToHalf2(p0, p1);
          }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 1);
          sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 2);
          l[h] = l[h] * alpha[h] + sum[h];
        }
        // The running maxima settle after a few tiles.
        if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
          for (int j = 0; j < kHead / 8; ++j) {
            o[4 * j] *= alpha[0];
            o[4 * j + 1] *= alpha[0];
            o[4 * j + 2] *= alpha[1];
            o[4 * j + 3] *= alpha[1];
          }
        }
        WgmmaFence();
#pragma unroll
        for (int i = 0; i < kKeys / 16; ++i) WgmmaPV(o, pf[i], v_desc + i * (2048 / 16));
        WgmmaCommitAndWait();
      }
      __syncthreads();
    }
  }
  onnxruntime::cuda::PdlLaunchDependents();

  if (!self.active) return;
  const int64_t part = ((static_cast<int64_t>(q) * p.kv_heads + hk) * p.num_splits + split) * kRows + g;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float* dst = p.partial_o + (part + 8 * h) * kHead + 2 * t;
#pragma unroll
    for (int j = 0; j < kHead / 8; ++j) {
      *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(o[4 * j + 2 * h], o[4 * j + 2 * h + 1]);
    }
    if (t == 0) *reinterpret_cast<float2*>(p.partial_ml + (part + 8 * h) * 2) = make_float2(m[h], l[h]);
  }
}

}  // namespace

Status LaunchPagedGqaVerifySm90(const PagedGqaDecodeParams& params, cudaStream_t stream) {
  static onnxruntime::cuda::CudaPerDeviceFlag image_flag;
  const dim3 grid(params.num_splits, params.kv_heads, (params.tokens + kTokens - 1) / kTokens);
  CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(PagedGqaVerifySm90Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(sizeof(BlockTiles))));
  return CUDA_CALL(onnxruntime::cuda::LaunchKernelPdl(image_flag, PagedGqaVerifySm90Kernel, grid, dim3(128),
                                                      sizeof(BlockTiles), stream, params));
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
