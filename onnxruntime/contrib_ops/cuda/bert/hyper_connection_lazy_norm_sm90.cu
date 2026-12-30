// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Lazy pre-norm HyperConnectionLowRankMix for prefill on SM 9.0 (WGMMA; compiled for sm_90a only).
//
// RMSNorm multiplies every row of a branch by one number, so it commutes with the matrix product:
//   (stream * inv_rms * norm_scale) @ down = inv_rms * (stream @ (norm_scale * down)).
// The down kernel therefore multiplies the streams as they are, adds up their squares while the tensor cores run, and
// scales each branch's product once at the end. The column-wise norm_scale is folded into the weights: rounded to BF16
// for the hc8 down weights, and as two BF16 numbers that hold all bits of the product for the inject weights. The raw
// products must stay in the FP32 range, which the operator checks on its constant weights
// (HyperConnectionLazyNormWeightsInRange), except those of a row whose squares overflow: it is normalized to zeros. The
// up kernel recomputes the normalized streams it needs for the pre-mix from the streams and the stored inv_rms.
// Compared with the cuBLAS path this removes two intermediates of [rows, 4 * 2048] (134 MB each for 8192 rows).
//
//   HcLazyImagesKernel   hc8 weights -> WGMMA operands
//   HcLazyDownKernel     post-mix, streams_out, squares, down and inject products of one branch
//   HcLazyCombineKernel  sum of the branches, ScaledSiLU, post_gate
//   HcLazyUpKernel       up product, sigmoid, pre-mix
//
// All sums run in FP32 in a fixed order, so the results are deterministic. Fewer intermediates are rounded to BF16 than
// on the cuBLAS path, so the results differ from it by rounding.

#include "contrib_ops/cuda/bert/hyper_connection_lazy_norm_sm90.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

#include "contrib_ops/cuda/bert/xqa/gmma.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::contrib::cuda {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kBranches = 4;
constexpr int kHidden = 2048;
constexpr int kFeatures = kBranches * kHidden;
constexpr int kRank = 256;
constexpr int kTileRows = 64;                   // rows of one warpgroup's WGMMA
constexpr int kChunk = 64;                      // features of a weight chunk of the down kernel
constexpr int kDownImageBytes = 4 * 8192;       // a chunk of the down weights: [4 column atoms][64 k][128 B]
constexpr int kInjectImageBytes = 1024;         // a chunk of the inject weights: [64 k][8 columns]
constexpr int kUpFeatures = 64;                 // features of an up tile; with four branches N = 256
constexpr int kUpImageBytes = 4 * 32768;        // the weights of an up tile: [4 branches][256 k][128 B]
constexpr int kDownTileBytes = 4 * 8192;        // 64 rows of the activated down output: [4 k atoms][64 rows][128 B]
constexpr int kPartialVectors = kRank / 8 + 1;  // vectors of 8 columns of a branch product; the last one is the inject
constexpr int kWarpgroups = 2;
constexpr int kImageBlocks = 2048;

struct ScratchLayout {
  size_t down_image, inject_image, up_image, partial, down, inv_rms, bytes;

  explicit ScratchLayout(int64_t rows) {
    const size_t tiles = static_cast<size_t>((rows + kTileRows - 1) / kTileRows);
    size_t end = 0;
    auto take = [&end](size_t size) {
      const size_t begin = end;
      end += (size + 255) & ~size_t{255};
      return begin;
    };
    down_image = take(size_t{kFeatures / kChunk} * kDownImageBytes);
    inject_image = take(size_t{kFeatures / kChunk} * kInjectImageBytes);
    up_image = take(size_t{kHidden / kUpFeatures} * kUpImageBytes);
    partial = take(tiles * kBranches * kPartialVectors * kTileRows * 8 * sizeof(float));
    down = take(tiles * kDownTileBytes);
    inv_rms = take(tiles * kTileRows * kBranches * sizeof(float));
    bytes = end;
  }
};

// The branch products: [row tiles][4 branches][kPartialVectors][64 rows][8 columns]. Eight rows of a vector are
// contiguous, which is what a warp holds after a WGMMA.
__device__ __forceinline__ float* PartialAt(float* partial, int64_t row, int branch, int vec) {
  return partial + ((((row >> 6) * kBranches + branch) * kPartialVectors + vec) * kTileRows + (row & 63)) * 8;
}

// Byte offset of byte `byte` of 128-byte row `row` in the 128-byte swizzle of WGMMA operands.
__device__ __forceinline__ int Swizzle(int row, int byte) { return row * 128 + (byte ^ ((row & 7) << 4)); }

__device__ __forceinline__ uint32_t SmemAddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// The fence makes the initialized barrier visible to the bulk copies (async proxy) that complete on it; the callers'
// __syncthreads() alone does not (CUTLASS's fence_barrier_init).
__device__ __forceinline__ void MbarInit(uint64_t* bar, uint32_t count) {
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], %1;\n\t"
      "fence.mbarrier_init.release.cluster;" ::"r"(SmemAddr(bar)),
      "r"(count) : "memory");
}

__device__ __forceinline__ void MbarArrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(SmemAddr(bar)) : "memory");
}

__device__ __forceinline__ void MbarArriveExpectTx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(SmemAddr(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void MbarWait(uint64_t* bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t"
        "}" : "=r"(done) : "r"(SmemAddr(bar)), "r"(parity) : "memory");
  } while (done == 0);
}

// Large contiguous copies only: each one occupies the copy engine for about 25 cycles, however small it is.
__device__ __forceinline__ void BulkCopy(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(SmemAddr(smem)),
      "l"(gmem), "r"(bytes), "r"(SmemAddr(bar)) : "memory");
}

// Makes this thread's shared-memory stores visible to WGMMA.
__device__ __forceinline__ void FenceProxyAsync() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

__device__ __forceinline__ void WarpgroupSync(int warpgroup) {
  if (warpgroup == 0) {
    asm volatile("bar.sync 1, 128;" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 128;" ::: "memory");
  }
}

__device__ __forceinline__ gmma::MatDesc::Raw DescAt(gmma::MatDesc::Raw base, const void* p) {
  return static_cast<gmma::MatDesc::Raw>(static_cast<uint64_t>(base) + gmma::MatDesc::encode(SmemAddr(p)));
}

// 1 / (1 + 2^(-log2(e) v)). The relative error is below 4e-6 (H200), so that a nearly closed gate keeps its precision;
// (1 + tanh.approx(v / 2)) / 2 is cheaper, but its relative error is 1% below v = -8 and 100% below v = -16. Results
// below 2^-126 are zero.
__device__ __forceinline__ float SigmoidApprox(float v) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(-1.44269504f * v));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(1.0f + y));
  return y;
}

__device__ __forceinline__ uint32_t Pack2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float Lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float Hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float RoundBf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float Sigmoid(float v) {
  const float e = expf(-fabsf(v));
  return (v >= 0.0f ? 1.0f : e) / (1.0f + e);
}

// Columns 2 * j and 2 * j + 1 of eight hc8 weights with their FP16 scales, rounded to BF16 as on the cuBLAS path.
__device__ __forceinline__ float2 Hc8Pair(const uint2& q, const uint4& scale, int j) {
  const float2 s = __half22float2(reinterpret_cast<const half2*>(&scale)[j]);
  const uint32_t w = (j < 2 ? q.x : q.y) >> (16 * (j & 1));
  return make_float2(RoundBf16(static_cast<float>(static_cast<int8_t>(w)) * s.x),
                     RoundBf16(static_cast<float>(static_cast<int8_t>(w >> 8)) * s.y));
}

// Expands the hc8 weights into WGMMA operands in their shared-memory layout, so that one bulk copy loads each.
// Blocks 0 ... 1023 expand eight rows of the down and inject weights, multiplied by norm_scale; the others expand 32
// rows by 64 columns of the up weights.
__global__ void __launch_bounds__(256)
    HcLazyImagesKernel(const int8_t* __restrict__ down_q8, const half* __restrict__ down_scale,
                       const int8_t* __restrict__ up_q8, const half* __restrict__ up_scale,
                       const bf16* __restrict__ norm_scale, const bf16* __restrict__ inject,
                       uint8_t* __restrict__ down_image, uint8_t* __restrict__ inject_image,
                       uint8_t* __restrict__ up_image) {
  const int t = threadIdx.x;
  uint32_t out[4];
  if (blockIdx.x < kImageBlocks / 2) {
    const int k = blockIdx.x * 8 + (t >> 5);
    const int col = (t & 31) * 8;
    const float w = __bfloat162float(norm_scale[k]);
    const uint2 q = *reinterpret_cast<const uint2*>(down_q8 + k * kRank + col);
    const uint4 s = *reinterpret_cast<const uint4*>(down_scale + (k >> 5) * kRank + col);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = Hc8Pair(q, s, j);
      out[j] = Pack2(v.x * w, v.y * w);
    }
    uint8_t* chunk = down_image + static_cast<int64_t>(k / kChunk) * kDownImageBytes;
    *reinterpret_cast<uint4*>(chunk + (col >> 6) * 8192 + Swizzle(k % kChunk, (col & 63) * 2)) =
        make_uint4(out[0], out[1], out[2], out[3]);
    if (col == 0) {
      // The product of two BF16 numbers has 16 significant bits: columns 4 ... 7 hold what rounding columns 0 ... 3 to
      // BF16 drops, and the combine kernel adds the two halves.
      const uint2 u = *reinterpret_cast<const uint2*>(inject + k * kBranches);
      const float p[4] = {Lo(u.x) * w, Hi(u.x) * w, Lo(u.y) * w, Hi(u.y) * w};
      float hi[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        hi[j] = RoundBf16(p[j]);
      }
      reinterpret_cast<uint4*>(inject_image)[k] =
          make_uint4(Pack2(hi[0], hi[1]), Pack2(hi[2], hi[3]), Pack2(p[0] - hi[0], p[1] - hi[1]),
                     Pack2(p[2] - hi[2], p[3] - hi[3]));
    }
  } else {
    const int unit = blockIdx.x - kImageBlocks / 2;
    const int atom = unit >> 3;  // [32 up tiles][4 branches]
    const int k = (unit & 7) * 32 + (t >> 3);
    const int f = (t & 7) * 8;
    const int col = (atom & 3) * kHidden + (atom >> 2) * kUpFeatures + f;
    const uint2 q = *reinterpret_cast<const uint2*>(up_q8 + k * kFeatures + col);
    const uint4 s = *reinterpret_cast<const uint4*>(up_scale + (k >> 5) * kFeatures + col);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v = Hc8Pair(q, s, j);
      out[j] = Pack2(v.x, v.y);
    }
    *reinterpret_cast<uint4*>(up_image + atom * (kUpImageBytes / 4) + Swizzle(k, f * 2)) =
        make_uint4(out[0], out[1], out[2], out[3]);
  }
}

constexpr int kStepChunks = 2;  // weight chunks per WGMMA step of the down kernel
constexpr int kStagesA = 2;
constexpr int kStagesB = 4;

// The shared memory is dynamic because CUDA 12 limits static shared memory to 48 KB.
struct DownShared {
  uint8_t inject[kStagesB][kInjectImageBytes];
  uint8_t a[kWarpgroups][kStagesA][kStepChunks * 8192];
  uint8_t b[kStagesB][kDownImageBytes];
  uint64_t full[kStagesB];
  uint64_t empty[kStagesB];
  float row_scale[kWarpgroups][kTileRows];
};

struct UpShared {
  uint8_t b[kUpImageBytes];
  uint8_t a[kWarpgroups][kDownTileBytes];
  uint8_t staging[kWarpgroups][kTileRows * 256];
  float weight[kBranches][kUpFeatures];
  uint64_t b_full;
  uint64_t a_full[kWarpgroups];
};

// CTA x = one branch (x & 3) of 128 rows, 64 per warpgroup. While a warpgroup's WGMMA of step n - 1 runs, its threads
// post-mix step n (128 of the 2048 features), store it as streams_out and as the WGMMA's A operand, and add up its
// squares. The products, scaled by inv_rms, go to `partial`. Using one CTA per branch rather than a cluster of four
// keeps all SMs busy: with one CTA of this size per SM, clusters of four leave 12 of 132 SMs idle.
template <bool kPostMix>
__global__ void __launch_bounds__(kWarpgroups * 128, 1)
    HcLazyDownKernel(const bf16* __restrict__ streams, const bf16* __restrict__ prev_out,
                     const bf16* __restrict__ prev_gate, const uint8_t* __restrict__ down_image,
                     const uint8_t* __restrict__ inject_image, bf16* __restrict__ streams_out,
                     float* __restrict__ partial, float* __restrict__ inv_rms, int64_t rows, float epsilon) {
  constexpr int kChunks = kHidden / kChunk;
  constexpr int kSteps = kChunks / kStepChunks;
  constexpr int kVectors = 4 * kStepChunks;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  DownShared& ops = *reinterpret_cast<DownShared*>(smem_raw);
  auto& full = ops.full;
  auto& empty = ops.empty;
  auto& row_scale = ops.row_scale;

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int t = tid & 127;
  const int branch = blockIdx.x & 3;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x >> 2) * (kWarpgroups * kTileRows) + wg * kTileRows;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStagesB; ++s) {
      MbarInit(&full[s], 1);
      MbarInit(&empty[s], kWarpgroups);
    }
  }
  __syncthreads();

  auto load_weights = [&](int c) {
    if (tid != 0 || c >= kChunks) {
      return;
    }
    const int s = c % kStagesB;
    if (c >= kStagesB) {
      MbarWait(&empty[s], (c / kStagesB - 1) & 1);
    }
    MbarArriveExpectTx(&full[s], kDownImageBytes + kInjectImageBytes);
    const int64_t image = branch * kChunks + c;
    BulkCopy(ops.b[s], down_image + image * kDownImageBytes, kDownImageBytes, &full[s]);
    BulkCopy(ops.inject[s], inject_image + image * kInjectImageBytes, kInjectImageBytes, &full[s]);
  };
  for (int c = 0; c < kStagesB; ++c) {
    load_weights(c);
  }

  // A thread owns 16-byte vector `vec` of each 128-byte row segment of rows row_base + 16 * i.
  const int vec = t & 7;
  const int row_base = t >> 3;
  float squares[4];
  float gate[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int64_t r = row0 + row_base + 16 * i;
    squares[i] = 0.0f;
    gate[i] = kPostMix && r < rows ? __bfloat162float(prev_gate[r * kBranches + branch]) : 0.0f;
  }
  auto load_streams = [&](int n, uint4(&x)[kVectors], uint4(&p)[kVectors]) {
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      const int64_t r = min(row0 + row_base + 16 * (i & 3), rows - 1);
      const int f = (n * kStepChunks + (i >> 2)) * kChunk + vec * 8;
      x[i] = *reinterpret_cast<const uint4*>(streams + (r * kBranches + branch) * kHidden + f);
      if constexpr (kPostMix) {
        p[i] = *reinterpret_cast<const uint4*>(prev_out + r * kHidden + f);
      }
    }
  };

  // Accumulating into zeros from the start avoids a run-time branch around the first WGMMA, for which the compiler
  // would serialize all of them.
  float acc[kRank / 8][2][2] = {};
  float acc_inject[1][2][2] = {};
  const auto desc_a = gmma::makeMatDesc(nullptr, 0, 1024, gmma::SwizzleMode::k128).raw();
  const auto desc_b = gmma::makeMatDesc(nullptr, 8192, 1024, gmma::SwizzleMode::k128).raw();
  const auto desc_inject = gmma::makeMatDesc(nullptr, 128, 128, gmma::SwizzleMode::kNONE).raw();
  uint4 x[kVectors];
  uint4 p[kVectors];
  load_streams(0, x, p);
  for (int n = 0; n < kSteps; ++n) {
    const int c0 = n * kStepChunks;
    uint8_t* a = ops.a[wg][n % kStagesA];
    if (n >= kStagesA) {
      gmma::wait_group<1>();  // step n - 2 is done, so its operands can be replaced
#pragma unroll
      for (int h = 0; h < kStepChunks; ++h) {
        const int c = c0 - kStagesA * kStepChunks + h;
        if (t == 0) {
          MbarArrive(&empty[c % kStagesB]);
        }
        load_weights(c + kStagesB);
      }
    }
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      const int row = row_base + 16 * (i & 3);
      uint32_t* xu = reinterpret_cast<uint32_t*>(&x[i]);
      const uint32_t* pu = reinterpret_cast<const uint32_t*>(&p[i]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if constexpr (kPostMix) {
          xu[j] = Pack2(fmaf(gate[i & 3], Lo(pu[j]), Lo(xu[j])), fmaf(gate[i & 3], Hi(pu[j]), Hi(xu[j])));
        }
        const float v0 = Lo(xu[j]);
        const float v1 = Hi(xu[j]);
        squares[i & 3] = fmaf(v0, v0, squares[i & 3]);
        squares[i & 3] = fmaf(v1, v1, squares[i & 3]);
      }
      *reinterpret_cast<uint4*>(a + (i >> 2) * 8192 + Swizzle(row, vec * 16)) = x[i];
      if (kPostMix && row0 + row < rows) {
        *reinterpret_cast<uint4*>(streams_out + ((row0 + row) * kBranches + branch) * kHidden +
                                  (c0 + (i >> 2)) * kChunk + vec * 8) = x[i];
      }
    }
    if (n + 1 < kSteps) {
      load_streams(n + 1, x, p);  // in flight during the barriers and the WGMMA
    }
    FenceProxyAsync();
    WarpgroupSync(wg);
#pragma unroll
    for (int h = 0; h < kStepChunks; ++h) {
      const int s = (c0 + h) % kStagesB;
      MbarWait(&full[s], ((c0 + h) / kStagesB) & 1);
      if (h == 0) {
        gmma::fence();
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const auto a_k = DescAt(desc_a, a + h * 8192 + k * 32);
        gmma::mma_async_shmA<bf16, kRank, false, true>(acc, a_k, DescAt(desc_b, ops.b[s] + k * 2048), true);
        gmma::mma_async_shmA<bf16, 8, false, true>(acc_inject, a_k, DescAt(desc_inject, ops.inject[s] + k * 256),
                                                   true);
      }
    }
    gmma::commit_group();
  }
  gmma::wait_group<0>();

  const bf16* mixed = kPostMix ? streams_out : streams;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      squares[i] += __shfl_xor_sync(0xffffffffu, squares[i], off);
    }
    const int row = row_base + 16 * i;
    const int64_t r = row0 + row;
    float scale = rsqrtf(squares[i] * (1.0f / kHidden) + epsilon);
    if (vec == 0 && r < rows) {
      inv_rms[r * kBranches + branch] = scale;
    }
    if (scale == 0.0f && r < rows) {
      // The squares overflowed, and so may the raw products have, even if the row is finite. Normalized first, the row
      // consists of zeros, and of NaN where it is infinite, which makes every product 0 or NaN. The sum of the
      // normalized row is the same 0 or NaN and replaces the scale.
      float sum = 0.0f;
      for (int f = vec * 8; f < kHidden; f += kChunk) {
        const uint4 v = *reinterpret_cast<const uint4*>(mixed + (r * kBranches + branch) * kHidden + f);
        sum += Lo(v.x) * scale + Hi(v.x) * scale + Lo(v.y) * scale + Hi(v.y) * scale;
        sum += Lo(v.z) * scale + Hi(v.z) * scale + Lo(v.w) * scale + Hi(v.w) * scale;
      }
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffu << (t & 24), sum, off);
      }
      scale = sum;
    }
    if (vec == 0) {
      row_scale[wg][row] = scale;
    }
  }
  WarpgroupSync(wg);
  const int row_acc = (t >> 5) * 16 + ((t & 31) >> 2);
  const int col = (t & 3) * 2;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int row = row_acc + 8 * h;
    if (row0 + row >= rows) {
      continue;
    }
    const float scale = row_scale[wg][row];  // zero: the products are zero, whatever acc holds
    auto normalized = [scale](const float (&product)[2]) {
      return scale == 0.0f ? make_float2(0.0f, 0.0f) : make_float2(product[0] * scale, product[1] * scale);
    };
#pragma unroll
    for (int i = 0; i < kRank / 8; ++i) {
      *reinterpret_cast<float2*>(PartialAt(partial, row0 + row, branch, i) + col) = normalized(acc[i][h]);
    }
    *reinterpret_cast<float2*>(PartialAt(partial, row0 + row, branch, kRank / 8) + col) = normalized(acc_inject[0][h]);
  }
}

// Block x = a vector of eight columns, y = 256 rows. Adds the branches, then applies ScaledSiLU (the A operand of the
// up kernel) or, for the last vector, the inject gate to the sum of its two halves, with the rounding of the cuBLAS
// path.
__global__ void __launch_bounds__(256)
    HcLazyCombineKernel(float* __restrict__ partial, uint8_t* __restrict__ down, bf16* __restrict__ post_gate,
                        int64_t rows, float silu_alpha, float gate_div, float gate_mul) {
  const int vec = blockIdx.x;
  const int64_t r = static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x;
  if (r >= rows) {
    return;
  }
  float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int b = 0; b < kBranches; ++b) {
    const float4* src = reinterpret_cast<const float4*>(PartialAt(partial, r, b, vec));
    const float4 lo = src[0];
    const float4 hi = src[1];
    x[0] += lo.x, x[1] += lo.y, x[2] += lo.z, x[3] += lo.w;
    x[4] += hi.x, x[5] += hi.y, x[6] += hi.z, x[7] += hi.w;
  }
  if (vec == kPartialVectors - 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[j] = RoundBf16(Sigmoid(RoundBf16(RoundBf16(x[j] + x[j + 4]) / gate_div))) * gate_mul;
    }
    *reinterpret_cast<uint2*>(post_gate + r * kBranches) = make_uint2(Pack2(x[0], x[1]), Pack2(x[2], x[3]));
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float z = RoundBf16(RoundBf16(x[j]) * silu_alpha);
    x[j] = z * RoundBf16(Sigmoid(z));
  }
  const int row = static_cast<int>(r & 63);
  *reinterpret_cast<uint4*>(down + (r >> 6) * kDownTileBytes + (vec >> 3) * 8192 + Swizzle(row, (vec & 7) * 16)) =
      make_uint4(Pack2(x[0], x[1]), Pack2(x[2], x[3]), Pack2(x[4], x[5]), Pack2(x[6], x[7]));
}

// CTA (x, y) = features [64 x, 64 x + 64) of all branches for a range of row tiles; the warpgroups take the tiles in
// turn. The up weights stay in shared memory. The WGMMA's epilogue is
//   pre_output = reduction_scale * sum over the branches of (stream * inv_rms * norm_scale) * sigmoid(up),
// evaluated from the inside out as on the cuBLAS path, so that the factors cannot overflow where the result does not,
// and that a large branch behind a closed gate does not round the other branches away.
__global__ void __launch_bounds__(kWarpgroups * 128, 1)
    HcLazyUpKernel(const uint8_t* __restrict__ down, const uint8_t* __restrict__ up_image,
                   const bf16* __restrict__ streams, const float* __restrict__ inv_rms,
                   const bf16* __restrict__ norm_scale, bf16* __restrict__ pre_output, int64_t rows,
                   int tiles_per_range, float reduction_scale) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  UpShared& shared = *reinterpret_cast<UpShared*>(smem_raw);
  auto& b = shared.b;
  auto& a = shared.a;
  auto& staging = shared.staging;
  auto& weight = shared.weight;
  auto& b_full = shared.b_full;
  auto& a_full = shared.a_full;

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int t = tid & 127;
  const int h0 = blockIdx.x * kUpFeatures;
  const int tile_begin = blockIdx.y * tiles_per_range;
  const int tile_end = min(tile_begin + tiles_per_range, static_cast<int>((rows + kTileRows - 1) / kTileRows));
  if (tid == 0) {
    MbarInit(&b_full, 1);
#pragma unroll
    for (int i = 0; i < kWarpgroups; ++i) {
      MbarInit(&a_full[i], 1);
    }
  }
  static_assert(kBranches * kUpFeatures == kWarpgroups * 128);
  weight[tid / kUpFeatures][tid % kUpFeatures] =
      __bfloat162float(norm_scale[(tid / kUpFeatures) * kHidden + h0 + tid % kUpFeatures]);
  __syncthreads();
  if (tid == 0) {
    MbarArriveExpectTx(&b_full, kUpImageBytes);
    const uint8_t* image = up_image + static_cast<int64_t>(blockIdx.x) * kUpImageBytes;
#pragma unroll
    for (int i = 0; i < kBranches; ++i) {
      BulkCopy(b + i * 32768, image + i * 32768, 32768, &b_full);
    }
  }
  auto load_down = [&](int tile) {
    if (t == 0 && tile < tile_end) {
      MbarArriveExpectTx(&a_full[wg], kDownTileBytes);
      BulkCopy(a[wg], down + static_cast<int64_t>(tile) * kDownTileBytes, kDownTileBytes, &a_full[wg]);
    }
  };
  // Swizzled like the operands: a warp reads equal columns of eight rows at once, which would otherwise all fall on the
  // same shared-memory banks.
  auto staged = [&](int row, int byte) { return staging[wg] + Swizzle(row, byte); };

  load_down(tile_begin + wg);
  MbarWait(&b_full, 0);
  const auto desc_a = gmma::makeMatDesc(nullptr, 0, 1024, gmma::SwizzleMode::k128).raw();
  const auto desc_b = gmma::makeMatDesc(nullptr, 32768, 1024, gmma::SwizzleMode::k128).raw();
  const int row_acc = (t >> 5) * 16 + ((t & 31) >> 2);
  const int col = (t & 3) * 2;
  uint32_t phase = 0;
  for (int tile = tile_begin + wg; tile < tile_end; tile += kWarpgroups) {
    const int64_t row0 = static_cast<int64_t>(tile) * kTileRows;
    // The tile's streams as [2 passes][64 rows][2 branches][8 vectors]; they arrive during the WGMMA.
    uint4 x[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int unit = t + 128 * (i & 7);
      const int branch = (i >> 3) * 2 + ((unit >> 3) & 1);
      const int64_t r = min(row0 + (unit >> 4), rows - 1);
      x[i] = *reinterpret_cast<const uint4*>(streams + (r * kBranches + branch) * kHidden + h0 + (unit & 7) * 8);
    }
    float scale[2][kBranches];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int64_t r = min(row0 + row_acc + 8 * h, rows - 1);
      const float4 s = *reinterpret_cast<const float4*>(inv_rms + r * kBranches);
      scale[h][0] = s.x, scale[h][1] = s.y, scale[h][2] = s.z, scale[h][3] = s.w;
    }

    float acc[kBranches * kUpFeatures / 8][2][2];
    MbarWait(&a_full[wg], phase);
    gmma::fence();
#pragma unroll
    for (int k = 0; k < kRank / 16; ++k) {
      gmma::mma_async_shmA<bf16, kBranches * kUpFeatures, false, true>(
          acc, DescAt(desc_a, a[wg] + (k >> 2) * 8192 + (k & 3) * 32), DescAt(desc_b, b + k * 2048), k != 0);
    }
    gmma::commit_group();
    gmma::wait_group<0>();
    load_down(tile + kWarpgroups);

    float sum[kUpFeatures / 8][2][2] = {};
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int unit = t + 128 * i;
        *reinterpret_cast<uint4*>(staged((unit >> 4) + ((unit >> 3) & 1) * kTileRows, (unit & 7) * 16)) =
            x[pass * 8 + i];
      }
      WarpgroupSync(wg);
      // The rows are the outermost loop because the kernel is 8% slower with them innermost (H200, 4096 rows).
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int i = 0; i < kUpFeatures / 8; ++i) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int branch = pass * 2 + j;
            const float2 w = *reinterpret_cast<const float2*>(&weight[branch][i * 8 + col]);
            const uint32_t v =
                *reinterpret_cast<const uint32_t*>(staged(row_acc + 8 * h + j * kTileRows, (i * 8 + col) * 2));
            const float (&up)[2] = acc[branch * (kUpFeatures / 8) + i][h];
            sum[i][h][0] = fmaf(Lo(v) * scale[h][branch] * w.x, SigmoidApprox(up[0]), sum[i][h][0]);
            sum[i][h][1] = fmaf(Hi(v) * scale[h][branch] * w.y, SigmoidApprox(up[1]), sum[i][h][1]);
          }
        }
      }
      WarpgroupSync(wg);
    }

#pragma unroll
    for (int i = 0; i < kUpFeatures / 8; ++i) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        *reinterpret_cast<uint32_t*>(staged(row_acc + 8 * h, (i * 8 + col) * 2)) =
            Pack2(sum[i][h][0] * reduction_scale, sum[i][h][1] * reduction_scale);
      }
    }
    WarpgroupSync(wg);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int unit = t + 128 * i;
      const int row = unit >> 3;
      if (row0 + row < rows) {
        *reinterpret_cast<uint4*>(pre_output + (row0 + row) * kHidden + h0 + (unit & 7) * 8) =
            *reinterpret_cast<const uint4*>(staged(row, (unit & 7) * 16));
      }
    }
    WarpgroupSync(wg);  // the next tile overwrites the staging buffer
    phase ^= 1;
  }
}

template <typename Kernel>
bool AllowDynamicSharedMemory(Kernel kernel, size_t bytes) {
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) ==
         cudaSuccess;
}

// Whether the current device loaded the SM 9.0 code of all kernels and grants them their shared memory. The limits stay
// set, so the launches need no setup that could fail.
bool PrepareKernels() {
  static onnxruntime::cuda::CudaPerDeviceFlag ready;
  return ready.Get([](int /*device*/) {
    const bool ok = onnxruntime::cuda::KernelImagesAtLeast(90, HcLazyImagesKernel, HcLazyDownKernel<true>,
                                                           HcLazyDownKernel<false>, HcLazyCombineKernel,
                                                           HcLazyUpKernel) &&
                    AllowDynamicSharedMemory(HcLazyDownKernel<true>, sizeof(DownShared)) &&
                    AllowDynamicSharedMemory(HcLazyDownKernel<false>, sizeof(DownShared)) &&
                    AllowDynamicSharedMemory(HcLazyUpKernel, sizeof(UpShared));
    if (!ok) {
      static_cast<void>(cudaGetLastError());
    }
    return ok;
  });
}

}  // namespace

bool CanUseHyperConnectionLazyNorm(const cudaDeviceProp& device_prop, const HyperConnectionLowRankMixConfig& config) {
  // Without an epsilon, squares that underflow to zero would make inv_rms infinite, which does not commute with a sum.
  return device_prop.major == 9 && device_prop.minor == 0 && config.branches == kBranches &&
         config.hidden == kHidden && config.rank == kRank && config.rows >= kHyperConnectionLazyNormMinRows &&
         config.epsilon > 0.0f &&
         (config.rows + 255) / 256 <= device_prop.maxGridSize[1] &&
         std::max(sizeof(DownShared), sizeof(UpShared)) <= device_prop.sharedMemPerBlockOptin && PrepareKernels();
}

size_t HyperConnectionLazyNormScratchBytes(const HyperConnectionLowRankMixConfig& config) {
  return ScratchLayout(config.rows).bytes;
}

cudaError_t LaunchHyperConnectionLazyNorm(const cudaDeviceProp& device_prop, cudaStream_t stream,
                                          const HyperConnectionLowRankMixConfig& config,
                                          const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors,
                                          uint8_t* scratch) {
  const int64_t rows = config.rows;
  const ScratchLayout layout(rows);
  uint8_t* down_image = scratch + layout.down_image;
  uint8_t* inject_image = scratch + layout.inject_image;
  uint8_t* up_image = scratch + layout.up_image;
  float* partial = reinterpret_cast<float*>(scratch + layout.partial);
  uint8_t* down = scratch + layout.down;
  float* inv_rms = reinterpret_cast<float*>(scratch + layout.inv_rms);

  const bool post_mix = tensors.prev_block_output != nullptr;
  HcLazyImagesKernel<<<kImageBlocks, 256, 0, stream>>>(
      tensors.down_q8, static_cast<const half*>(tensors.down_scale_f16), tensors.up_q8,
      static_cast<const half*>(tensors.up_scale_f16), tensors.norm_scale, tensors.inject_weight, down_image,
      inject_image, up_image);

  constexpr int kBlockRows = kWarpgroups * kTileRows;
  const int down_blocks = static_cast<int>((rows + kBlockRows - 1) / kBlockRows) * kBranches;
  if (post_mix) {
    HcLazyDownKernel<true><<<down_blocks, kWarpgroups * 128, sizeof(DownShared), stream>>>(
        tensors.streams, tensors.prev_block_output, tensors.prev_post_gate, down_image, inject_image,
        tensors.streams_out, partial, inv_rms, rows, config.epsilon);
  } else {
    HcLazyDownKernel<false><<<down_blocks, kWarpgroups * 128, sizeof(DownShared), stream>>>(
        tensors.streams, nullptr, nullptr, down_image, inject_image, nullptr, partial, inv_rms, rows, config.epsilon);
  }

  HcLazyCombineKernel<<<dim3(kPartialVectors, static_cast<unsigned>((rows + 255) / 256)), 256, 0, stream>>>(
      partial, down, tensors.post_gate, rows, config.silu_alpha, config.gate_div, config.gate_mul);

  // As many row ranges as one wave of CTAs holds.
  const int tiles = static_cast<int>((rows + kTileRows - 1) / kTileRows);
  const int feature_tiles = kHidden / kUpFeatures;
  const int ranges = std::max(1, std::min(device_prop.multiProcessorCount / feature_tiles, tiles / kWarpgroups));
  const int tiles_per_range = (tiles + ranges - 1) / ranges;
  const dim3 up_grid(feature_tiles, (tiles + tiles_per_range - 1) / tiles_per_range);
  HcLazyUpKernel<<<up_grid, kWarpgroups * 128, sizeof(UpShared), stream>>>(
      down, up_image, post_mix ? tensors.streams_out : tensors.streams, inv_rms, tensors.norm_scale,
      tensors.pre_output, rows, tiles_per_range, config.reduction_scale);
  return cudaGetLastError();
}

}  // namespace onnxruntime::contrib::cuda
