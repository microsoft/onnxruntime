// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// NVFP4 weights times NVFP4 activations on the FP4 tensor cores of SM 12.x, for prompts.
//
// A block computes 256 rows x 128 columns and fills an SM. The weights stream in their stored layout through TMA copies; the
// activations are quantized once, into the order in which the lanes of an MMA read them. With two terms, the second 4-bit
// value of an activation is multiplied in the same pass over the weights, and both products add up in FP32. SwiGLU is applied
// to the sums of a tile before anything is written.

#include "contrib_ops/cuda/math/matmul_block_scaled_fp4.h"
#include "contrib_ops/cuda/math/nvfp4_terms.h"

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>

#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::contrib::cuda {
namespace {

constexpr int kTileRows = 256;     // activation rows of a block
constexpr int kTileColumns = 128;  // output columns of a block
constexpr int kStepValues = 64;    // K values of an MMA
constexpr int kStageSteps = 2;     // K steps of a pipeline stage
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kWarpRows = 64;
constexpr int kWarpColumns = 64;
constexpr int kRowStepBytes = 36;  // 64 codes and 4 block scales
constexpr int kActCodeBytes = kStageSteps * kTileRows * 32;
constexpr int kActStageBytes = kStageSteps * kTileRows * kRowStepBytes;  // of one term
constexpr int kWeightCodeBytes = kStageSteps * kTileColumns * 32;
constexpr int kWeightScaleBytes = kStageSteps * kTileColumns * 4;
constexpr int kWeightStageBytes = kWeightCodeBytes + kWeightScaleBytes;

// Copies the weight scales to where the products read them: [column tile][K step][512 bytes], the four scales that row r has
// for a step at (r % 32) * 16 + r / 32 * 4. A block takes eight steps of a tile, whose scales share the lines it reads.
__global__ void __launch_bounds__(kThreads) RepackWeightScalesKernel(const uint32_t* __restrict__ scales,
                                                                     uint4* __restrict__ target, int n, int steps) {
  const int tile = blockIdx.y;
  const int step = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int row = tile * kTileColumns + (threadIdx.x & 31);
  if (step >= steps) return;
  const auto at = [&](int r) { return r < n ? scales[static_cast<int64_t>(r) * steps + step] : 0u; };
  target[(static_cast<int64_t>(tile) * steps + step) * 32 + (threadIdx.x & 31)] =
      make_uint4(at(row), at(row + 32), at(row + 64), at(row + 96));
}

struct KernelArgs {
  const uint8_t* rows;           // quantized activations, see QuantizeRowsKernel
  const uint8_t* weight_scales;  // [column tile][K step][512 bytes]: scales of row r at (r % 32) * 16 + r / 32 * 4
  const float* weight_scale;     // of the tensor
  const float* input_scale;
  void* out;
  int m, n, k;
};

__device__ __forceinline__ uint32_t Shared(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// accumulators += (16 x 64 E2M1 weights) * (64 x 8 E2M1 rows) with one E4M3 scale per 16 values on both sides. Lane (g, t) has
// the codes 8 t .. 8 t + 7 and 32 + 8 t .. 39 + 8 t of weight rows g and g + 8 and of activation row g, the scales of weight
// row 8 (t % 2) + g and of activation row g, and the sums of weight rows g and g + 8 with activation rows 2 t and 2 t + 1.
__device__ __forceinline__ void Mma(float (&d)[4], const uint32_t (&w)[4], uint2 x, uint32_t weight_scales, uint32_t row_scales) {
  const uint16_t zero = 0;
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%12, %12}, {%11}, {%12, %12};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(x.x), "r"(x.y), "r"(weight_scales), "r"(row_scales), "h"(zero));
}

// The MMA reads the block scales as UE4M3, but the default layout of the weights allows negative E4M3 scales: the sign of such
// a scale moves to the FP4 codes of its block. The fragments are those of Mma: w[0] and w[2] of weight row g, w[1] and w[3] of
// row g + 8, w[0] and w[1] in block t / 2 of the step, w[2] and w[3] in block 2 + t / 2; `scales` of row g + 8 (t % 2).
__device__ __forceinline__ void FoldScaleSigns(uint32_t (&w)[4], uint32_t& scales) {
  if (!__any_sync(0xFFFFFFFFu, scales & 0x80808080u)) return;
  const int lane = threadIdx.x & 31, t = lane & 3;
  const uint32_t low = __shfl_sync(0xFFFFFFFFu, scales, lane & ~1), high = __shfl_sync(0xFFFFFFFFu, scales, lane | 1);
  const int first = 8 * (t >> 1) + 7, second = first + 16;
  w[0] ^= ((low >> first) & 1u) * 0x88888888u;
  w[1] ^= ((high >> first) & 1u) * 0x88888888u;
  w[2] ^= ((low >> second) & 1u) * 0x88888888u;
  w[3] ^= ((high >> second) & 1u) * 0x88888888u;
  scales &= 0x7F7F7F7Fu;
}

// The unit of the block scales of the activations: `input_scale` where it is a positive normal number, else 1.
__device__ __forceinline__ float ActivationUnit(const float* input_scale) {
  const float s = *input_scale;
  return s >= FLT_MIN && s <= FLT_MAX ? s : 1.0f;
}
__device__ __forceinline__ void BarrierInit(uint32_t a, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory"); }
__device__ __forceinline__ void BarrierExpect(uint32_t a, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory"); }
__device__ __forceinline__ void BarrierArrive(uint32_t a) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(a) : "memory"); }
__device__ __forceinline__ void BarrierWait(uint32_t a, int parity) {
  uint32_t done;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(a), "r"(parity) : "memory");
  } while (done == 0);
}
__device__ __forceinline__ void BulkCopy(uint32_t target, const void* source, uint32_t bytes, uint32_t barrier) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(target), "l"(source), "r"(bytes), "r"(barrier) : "memory");
}
__device__ __forceinline__ void TmaCopy(uint32_t target, const CUtensorMap* map, int x, int y, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(target), "l"(map), "r"(x), "r"(y), "r"(barrier) : "memory");
}
template <typename H>
__device__ __forceinline__ void UnpackHalves(uint4 v, float (&out)[8]) {
  const float2 p[4] = {H::Unpack(v.x), H::Unpack(v.y), H::Unpack(v.z), H::Unpack(v.w)};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i] = p[i].x;
    out[2 * i + 1] = p[i].y;
  }
}
template <typename T>
struct Half;
template <>
struct Half<__nv_bfloat16> {
  static __device__ __forceinline__ float2 Unpack(uint32_t v) { return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u)); }
  static __device__ __forceinline__ void Unpack(uint4 v, float (&out)[8]) { UnpackHalves<Half>(v, out); }
  static __device__ __forceinline__ uint16_t Bits(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
  static __device__ __forceinline__ float Round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
};
template <>
struct Half<__half> {
  static __device__ __forceinline__ float2 Unpack(uint32_t v) { return __half22float2(*reinterpret_cast<const __half2*>(&v)); }
  static __device__ __forceinline__ void Unpack(uint4 v, float (&out)[8]) { UnpackHalves<Half>(v, out); }
  static __device__ __forceinline__ uint16_t Bits(float v) { return __half_as_ushort(__float2half_rn(v)); }
  static __device__ __forceinline__ float Round(float v) { return __half2float(__float2half_rn(v)); }
};

// One block per row, eight values per thread. A row tile is [stage][term]{codes [step][row][32 bytes], scales [step][row][4]}:
// what a stage of the product needs is one contiguous copy. The word with values 8 i .. 8 i + 7 of a step is stored at
// 2 (i % 4) + i / 4, so that the fragments of a lane are one 8-byte load.
template <typename T, int Terms>
__global__ void __launch_bounds__(kThreads) QuantizeRowsKernel(const T* __restrict__ input, const float* __restrict__ input_scale, uint8_t* __restrict__ rows, int m, int k) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int row = blockIdx.x, tile = row / kTileRows, local = row % kTileRows;
  const uint4* source = reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * k);
  const int64_t stage_bytes = static_cast<int64_t>(kActStageBytes) * Terms;
  uint8_t* target = rows + static_cast<size_t>(tile) * (k / (kStepValues * kStageSteps)) * stage_bytes;
  const float unit = ActivationUnit(input_scale), inverse_unit = 1.0f / unit;
  for (int group = threadIdx.x; group < k / 8; group += kThreads) {
    const uint4 packed = source[group];
    const float2 p[4] = {Half<T>::Unpack(packed.x), Half<T>::Unpack(packed.y), Half<T>::Unpack(packed.z), Half<T>::Unpack(packed.w)};
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[2 * i] = p[i].x;
      v[2 * i + 1] = p[i].y;
    }
    const int step = group >> 3, stage = step / kStageSteps, s = step % kStageSteps, word = group & 7;
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
      float block_max = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) block_max = fmaxf(block_max, fabsf(v[i]));
      block_max = fmaxf(block_max, __shfl_xor_sync(0xFFFFFFFFu, block_max, 1));
      const uint8_t code = static_cast<uint8_t>(__nv_cvt_float_to_fp8(block_max * inverse_unit * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3));
      const float scale = __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3))) * unit;
      const float multiplier = scale > 0.0f ? 1.0f / scale : 0.0f;
      float q[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) q[i] = v[i] * multiplier;
      const uint32_t codes = nvfp4_terms::ToE2M1(q);
      uint8_t* t = target + stage * stage_bytes + term * kActStageBytes;
      *reinterpret_cast<uint32_t*>(t + (s * kTileRows + local) * 32 + ((word & 3) * 2 + (word >> 2)) * 4) = codes;
      if ((group & 1) == 0) t[kActCodeBytes + (s * kTileRows + local) * 4 + (word >> 1)] = code;
      if constexpr (Terms > 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t c = (codes >> (4 * i)) & 15u, mag = c & 7u;
          const float value = mag < 4 ? 0.5f * mag : (mag == 4 ? 2.0f : mag == 5 ? 3.0f
                                                                    : mag == 6   ? 4.0f
                                                                                 : 6.0f);
          v[i] -= (c & 8u ? -value : value) * scale;
        }
      }
    }
  }
}

constexpr int MultiplyStages(int terms) { return terms == 1 ? 3 : 2; }
constexpr int MultiplyStageBytes(int terms) { return kWeightStageBytes + terms * kActStageBytes; }

template <typename T, int Terms, bool SwiGlu>
__global__ void __launch_bounds__(kThreads, 1) MultiplyKernel(const __grid_constant__ CUtensorMap weight_map, const KernelArgs p) {
  constexpr int kStages = MultiplyStages(Terms);
  constexpr int kStageBytes = MultiplyStageBytes(Terms);
  extern __shared__ __align__(128) uint8_t staging[];
  auto* const ring = reinterpret_cast<uint8_t (*)[kStageBytes]>(staging);
  __shared__ uint64_t full[kStages], empty[kStages];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  // The blocks of consecutive row tiles read the same weights at the same time.
  const int row_tiles = (p.m + kTileRows - 1) / kTileRows, row_tile = blockIdx.x % row_tiles, column_tile = blockIdx.x / row_tiles;
  const int stages = p.k / (kStepValues * kStageSteps);
  const uint8_t* rows = p.rows + static_cast<size_t>(row_tile) * stages * (Terms * kActStageBytes);
  const uint8_t* scales = p.weight_scales + static_cast<size_t>(column_tile) * stages * kWeightScaleBytes;
  const auto request = [&](int q) {
    const uint32_t target = Shared(ring[q % kStages]), barrier = Shared(&full[q % kStages]);
    BarrierExpect(barrier, kStageBytes);
    TmaCopy(target, &weight_map, q * (kStageSteps * kStepValues / 2), column_tile * kTileColumns, barrier);
    BulkCopy(target + kWeightCodeBytes, scales + static_cast<size_t>(q) * kWeightScaleBytes, kWeightScaleBytes, barrier);
    BulkCopy(target + kWeightStageBytes, rows + static_cast<size_t>(q) * (Terms * kActStageBytes), Terms * kActStageBytes, barrier);
  };
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      BarrierInit(Shared(&full[s]), 1);
      BarrierInit(Shared(&empty[s]), kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < kStages && s < stages; ++s) request(s);
  }
  __syncthreads();
  const int first_row = (warp & 3) * kWarpRows, first_column = (warp >> 2) * kWarpColumns;
  float acc[4][8][4] = {};
  for (int q = 0; q < stages; ++q) {
    const int s = q % kStages, parity = (q / kStages) & 1;
    BarrierWait(Shared(&full[s]), parity);
    const uint8_t* stage = ring[s];
#pragma unroll
    for (int step = 0; step < kStageSteps; ++step) {
      uint32_t w[4][4], ws[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = first_column + 16 * i + g;
        const uint8_t* a = stage + r * (32 * kStageSteps) + step * 32 + 4 * t;
        w[i][0] = *reinterpret_cast<const uint32_t*>(a);
        w[i][1] = *reinterpret_cast<const uint32_t*>(a + 8 * 32 * kStageSteps);
        w[i][2] = *reinterpret_cast<const uint32_t*>(a + 16);
        w[i][3] = *reinterpret_cast<const uint32_t*>(a + 16 + 8 * 32 * kStageSteps);
        const int sr = r + 8 * (t & 1);
        ws[i] = *reinterpret_cast<const uint32_t*>(stage + kWeightCodeBytes + step * 512 + (sr & 31) * 16 + (sr >> 5) * 4);
        FoldScaleSigns(w[i], ws[i]);
      }
#pragma unroll
      for (int term = 0; term < Terms; ++term) {
        const uint8_t* x = stage + kWeightStageBytes + term * kActStageBytes;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int r = step * kTileRows + first_row + 8 * j + g;
          const uint2 codes = *reinterpret_cast<const uint2*>(x + r * 32 + 8 * t);
          const uint32_t xs = *reinterpret_cast<const uint32_t*>(x + kActCodeBytes + r * 4);
#pragma unroll
          for (int i = 0; i < 4; ++i) Mma(acc[i][j], w[i], codes, ws[i], xs);
        }
      }
    }
    if (lane == 0) BarrierArrive(Shared(&empty[s]));
    if (tid == 0 && q + kStages < stages) {
      BarrierWait(Shared(&empty[s]), parity);
      request(q + kStages);
    }
  }
  __syncthreads();
  // The output tile goes through the ring, which nothing reads any more, so that rows are stored 16 bytes at a time.
  constexpr int kOutColumns = SwiGlu ? kTileColumns / 2 : kTileColumns;
  uint16_t* tile = reinterpret_cast<uint16_t*>(ring);
  const float scale = *p.weight_scale * ActivationUnit(p.input_scale);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = first_column + 16 * i + g;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint16_t* o = tile + (first_row + 8 * j + 2 * t) * kOutColumns;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) v[e] = acc[i][j][e] * scale;
      if constexpr (SwiGlu) {
        // Blocks of 4 gate and 4 up columns: lane g < 4 has the gate values of the up values in lane g + 4.
        const int oc = (c - g) / 2 + (g & 3);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = Half<T>::Round(v[e]);
          const float up = __shfl_xor_sync(0xFFFFFFFFu, v[e], 16);
          if (g < 4) o[(e & 1) * kOutColumns + oc + 4 * (e >> 1)] = Half<T>::Bits(v[e] / (1.0f + expf(-v[e])) * up);
        }
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[(e & 1) * kOutColumns + c + 8 * (e >> 1)] = Half<T>::Bits(v[e]);
      }
    }
  }
  __syncthreads();
  const int width = SwiGlu ? p.n / 2 : p.n, first = column_tile * kOutColumns, columns = min(kOutColumns, width - first);
#pragma unroll
  for (int i = tid; i < kTileRows * kOutColumns / 8; i += kThreads) {
    const int r = i / (kOutColumns / 8), c = i % (kOutColumns / 8) * 8, row = row_tile * kTileRows + r;
    if (row < p.m && c < columns) *reinterpret_cast<uint4*>(static_cast<uint16_t*>(p.out) + static_cast<size_t>(row) * width + first + c) = *reinterpret_cast<const uint4*>(tile + r * kOutColumns + c);
  }
}

// ---- 2 to 64 rows, the verification of draft trees ----
//
// The tensor cores multiply BF16 at an eighth of the rate of FP4, so from about 24 rows on they, not the memory, would limit a
// product in BF16. Two or three FP4 terms hold an activation (nvfp4_terms.h). A block streams the weights of its 128 columns
// as tma_gemv does, and the activations with one bulk copy per 256 K values.
//
// The two projections of a gated MLP run as one pipeline. A block of the gate and up projection writes the activated product
// of its tile in the encoding of the down projection and then sets the tile's word in `ready`. The blocks of the down
// projection take the SMs as the first of these blocks leave them, with their weights on the way, and start on the K chunks
// that are there. They launch as programmatic dependents, so only once every block they may wait for runs and has cleared its
// words: those wait for nothing.

using nvfp4_terms::kChunkValues;
constexpr int kTermCodeBytes = kTileColumns * kChunkValues / 2;
constexpr int kTermScaleBytes = kTileColumns * kChunkValues / 16;
constexpr int kTermWeightBytes = kTermCodeBytes + kTermScaleBytes;
constexpr int kSwizzleSpan = 1024;
static_assert(kTermWeightBytes % kSwizzleSpan == 0, "Every stage of the weight ring starts a swizzle span.");

enum class TermsMode { kPlain,
                       kGateUp,
                       kDown };

// Blocks that encode a row, one cluster: together they find the largest magnitude of the row.
constexpr int kEncodeParts = 8;

struct TermsArgs {
  const uint8_t* rows;  // encoded activations
  const float* weight_scale;
  // The unit of the block scales of activation row r is units[r * unit_stride]: the encoder of a product finds one per row,
  // activations that come encoded and the product of a pipeline have their input_scale (stride 0).
  const float* units;
  int unit_stride;
  void* out;  // not used by the gate and up projection of a pipeline, which writes product_rows
  uint8_t* product_rows;
  const float* product_scale;
  uint32_t* ready;  // a word per 64 values of the product
  int m;
  int n;
  int k;
  bool swiglu;
};

__device__ __forceinline__ void TmaCopyCluster(uint32_t target, const CUtensorMap* map, int x, int y, uint32_t barrier) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(target), "l"(map), "r"(x), "r"(y), "r"(barrier) : "memory");
}
// A word that another SM writes; past this SM's L1, which may still hold it from an earlier kernel.
__device__ __forceinline__ uint32_t Acquire(const uint32_t* word) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(word) : "memory");
  return v;
}

// The unit of the block scales of a row is its largest magnitude over 2688 (448 x 6): the first term reaches every value, and
// the E4M3 scales of the others keep the range of the row. The cluster of a row finds that magnitude; a thread encodes eight
// values at a time.
template <typename T, int Terms>
__global__ void __launch_bounds__(256) __cluster_dims__(kEncodeParts)
    EncodeTermsKernel(const T* __restrict__ input, uint8_t* __restrict__ rows, float* __restrict__ units, int k, int tile_rows) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ float warp_max[8];
  __shared__ float block_max;
  const int row = blockIdx.x / kEncodeParts, part = blockIdx.x % kEncodeParts;
  // k / 8 is a multiple of 32, and so is every bound of a part: whole warps.
  const int groups = k / 8, per = (groups / 32 + kEncodeParts - 1) / kEncodeParts * 32;
  const int begin = min(groups, part * per), end = min(groups, begin + per);
  const uint4* source = reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * k);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float largest = 0.0f;
  for (int group = begin + threadIdx.x; group < end; group += 256) {
    float v[8];
    Half<T>::Unpack(source[group], v);
#pragma unroll
    for (int i = 0; i < 8; ++i) largest = fmaxf(largest, fabsf(v[i]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, offset));
  if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = largest;
  __syncthreads();
  if (threadIdx.x == 0) {
    float b = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) b = fmaxf(b, warp_max[w]);
    block_max = b;
  }
  namespace cg = cooperative_groups;
  const cg::cluster_group cluster = cg::this_cluster();
  cluster.sync();
  float row_max = 0.0f;
#pragma unroll
  for (int r = 0; r < kEncodeParts; ++r) row_max = fmaxf(row_max, *cluster.map_shared_rank(&block_max, r));
  cluster.sync();  // the other blocks have read `block_max`
  const float unit = nvfp4_terms::Unit(row_max * (1.0f / 2688.0f));
  if (part == 0 && threadIdx.x == 0) units[row] = unit;
  for (int group = begin + threadIdx.x; group < end; group += 256) {
    float v[8];
    Half<T>::Unpack(source[group], v);
    nvfp4_terms::Encode<Terms>(v, unit, rows, row, group, tile_rows);
  }
}

// Stages of the weight ring. No warp waits for the arithmetic of another one: a stage is loaded again when every warp has left
// it, so they may be two chunks apart. More than half of the shared memory also keeps a second block off the SM: one that
// shares it is slow to its end and the whole launch waits for it.
constexpr int TermStages(int row_tiles) { return row_tiles <= 4 ? 3 : 2; }
constexpr int kTermActStages = 2;

template <typename T, TermsMode Mode, int Terms, int RowTiles, int Splits>
__global__ void __launch_bounds__(kThreads, 1) __cluster_dims__(Splits)
    TermsKernel(const __grid_constant__ CUtensorMap weight_map, const __grid_constant__ CUtensorMap scale_map, const TermsArgs p) {
  constexpr bool kGateUp = Mode == TermsMode::kGateUp, kDown = Mode == TermsMode::kDown;
  if constexpr (!kGateUp) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int kStages = TermStages(RowTiles), kActStages = kTermActStages, kRows = 8 * RowTiles;
  constexpr int kActs = nvfp4_terms::ChunkBytes(kRows, Terms), kTermBytes = kActs / Terms, kSteps = nvfp4_terms::kSteps;
  extern __shared__ __align__(128) uint8_t shared_bytes[];
  // The 128-byte swizzle of the weight copies repeats every 1024 bytes of the shared address, and the reads below assume it
  // starts at each stage. Static shared memory comes first, so the dynamic part is only 128-byte aligned: round it up.
  uint8_t* const staging = shared_bytes + ((kSwizzleSpan - (Shared(shared_bytes) & (kSwizzleSpan - 1))) & (kSwizzleSpan - 1));
  auto* const ring = reinterpret_cast<uint8_t (*)[kTermWeightBytes]>(staging);
  auto* const acts = reinterpret_cast<uint8_t (*)[kActs]>(staging + kStages * kTermWeightBytes);
  __shared__ __align__(16) float4 partial[Splits > 1 ? RowTiles : 1][kWarps][32];
  __shared__ __align__(16) uint16_t product[kGateUp ? kRows : 1][kTileColumns / 2];
  __shared__ uint64_t barrier[kStages], act_barrier[kActStages], empty[kStages];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int split = Splits > 1 ? static_cast<int>(blockIdx.x) % Splits : 0, cluster = blockIdx.x / Splits, clusters = gridDim.x / Splits;
  const int all_chunks = p.k / kChunkValues, tiles = (p.n + kTileColumns - 1) / kTileColumns;
  const int first_chunk = split * all_chunks / Splits, chunks = (split + 1) * all_chunks / Splits - first_chunk;
  const int items = (tiles - cluster + clusters - 1) / clusters, total = items * chunks;
  // A chunk of the down projection takes the product of four tiles. Both K halves of its clusters get chunks from the first
  // tiles on.
  const auto tile_of = [&](int item) {
    const int slot = cluster + item * clusters;
    if constexpr (!kGateUp) return slot;
    const int chunk = slot / 4;
    return ((chunk & 1) ? (tiles / 4 + 1) / 2 + chunk / 2 : chunk / 2) * 4 + slot % 4;
  };
  const auto expect = [&](uint64_t* b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;" ::"r"(Shared(b)), "r"(bytes) : "memory"); };
  const auto request = [&](int q) {
    const int tile = tile_of(q / chunks), chunk = first_chunk + q % chunks, s = q % kStages;
    expect(&barrier[s], kTermWeightBytes);
    TmaCopyCluster(Shared(ring[s]), &weight_map, chunk * (kChunkValues / 2), tile * kTileColumns, Shared(&barrier[s]));
    TmaCopyCluster(Shared(ring[s] + kTermCodeBytes), &scale_map, chunk * (kChunkValues / 16), tile * kTileColumns, Shared(&barrier[s]));
  };
  // The first warp of the down projection: until the product has the chunk of step q. One round trip looks at 8 chunks.
  int known = kDown ? 0 : total;
  const auto await_product = [&](int q) {
    if (q < known) return;
    do {
      const int look = known * 4 + lane;
      const uint32_t there = __ballot_sync(0xffffffffu, look >= chunks * 4 || Acquire(p.ready + first_chunk * 4 + look) != 0);
      known += there == 0xffffffffu ? 8 : (__ffs(static_cast<int>(~there)) - 1) / 4;
    } while (q >= known);
    if (known >= chunks) known = total;
    // The blocks that said so wrote the chunks through the generic proxy.
    if (lane == 0) asm volatile("fence.proxy.async;" ::: "memory");
    __syncwarp();
  };
  const auto request_acts = [&](int q) {
    if (warp != 0) return;
    if constexpr (kDown) await_product(q);
    if (lane != 0) return;
    const int chunk = first_chunk + q % chunks, s = q % kActStages;
    expect(&act_barrier[s], kActs);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(Shared(acts[s])), "l"(p.rows + static_cast<size_t>(chunk) * kActs), "r"(kActs), "r"(Shared(&act_barrier[s])) : "memory");
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) BarrierInit(Shared(&barrier[s]), 1);
#pragma unroll
    for (int s = 0; s < kActStages; ++s) BarrierInit(Shared(&act_barrier[s]), 1);
#pragma unroll
    for (int s = 0; s < kStages; ++s) BarrierInit(Shared(&empty[s]), kWarps);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < kStages && s < total; ++s) request(s);
  }
  __syncthreads();
  if constexpr (!kDown) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (kGateUp) {
    // Only behind the wait: the kernels in front have ended, and with them the down projection of an earlier run, which reads
    // the same words.
    for (int i = tid; i < items; i += kThreads) *const_cast<volatile uint32_t*>(p.ready + tile_of(i)) = 0;
    __threadfence();
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  for (int s = 0; s < kActStages && s < total; ++s) request_acts(s);
  float acc[RowTiles][4] = {};
  const int r0 = warp * 16 + g;
  for (int q = 0; q < total; ++q) {
    const int s = q % kStages, x_stage = q % kActStages;
    if (warp == 0 && q > 0) {
      const int left = q - 1;
      if (lane == 0) BarrierWait(Shared(&empty[left % kStages]), (left / kStages) & 1);
      if (lane == 0 && left + kStages < total) request(left + kStages);
      if (left + kActStages < total) request_acts(left + kActStages);
    }
    BarrierWait(Shared(&act_barrier[x_stage]), (q / kActStages) & 1);
    BarrierWait(Shared(&barrier[s]), (q / kStages) & 1);
    const uint8_t *w = ring[s], *sc = ring[s] + kTermCodeBytes;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      uint32_t c[4];
      // The 128-byte swizzle of the copy: piece j of a row is stored at j ^ (row % 8).
      const uint8_t* a = w + r0 * 128 + 16 * ((2 * step) ^ g) + 4 * t;
      const uint8_t* b = w + r0 * 128 + 16 * ((2 * step + 1) ^ g) + 4 * t;
      c[0] = *reinterpret_cast<const uint32_t*>(a);
      c[1] = *reinterpret_cast<const uint32_t*>(a + 8 * 128);
      c[2] = *reinterpret_cast<const uint32_t*>(b);
      c[3] = *reinterpret_cast<const uint32_t*>(b + 8 * 128);
      uint32_t ws = *reinterpret_cast<const uint32_t*>(sc + (r0 + 8 * (t & 1)) * 16 + 4 * step);
      FoldScaleSigns(c, ws);
#pragma unroll
      for (int term = 0; term < Terms; ++term) {
        const uint8_t* x = acts[x_stage] + term * kTermBytes;
#pragma unroll
        for (int r = 0; r < RowTiles; ++r) {
          const int row = step * kRows + 8 * r + g;
          Mma(acc[r], c, *reinterpret_cast<const uint2*>(x + row * 32 + 8 * t), ws, *reinterpret_cast<const uint32_t*>(x + kSteps * kRows * 32 + row * 4));
        }
      }
    }
    __syncwarp();
    if (lane == 0) BarrierArrive(Shared(&empty[s]));
    if (q % chunks != chunks - 1) continue;
    const int tile = tile_of(q / chunks), column = tile * kTileColumns + r0;
    if constexpr (Splits > 1) {
#pragma unroll
      for (int r = 0; r < RowTiles; ++r) partial[r][warp][lane] = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (split == 0) {
#pragma unroll
        for (int b = 1; b < Splits; ++b) {
#pragma unroll
          for (int r = 0; r < RowTiles; ++r) {
            uint32_t address;
            float4 v;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(address) : "r"(Shared(&partial[r][warp][lane])), "r"(b));
            asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(address));
            acc[r][0] += v.x;
            acc[r][1] += v.y;
            acc[r][2] += v.z;
            acc[r][3] += v.w;
          }
        }
      }
    }
    // Behind the last chunk of the product, so this waits for little. The output may take the memory of what the gate and up
    // projection reads, and what follows this kernel may rely on the end of both.
    if constexpr (kDown) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (split == 0) {
      const float weight_scale = *p.weight_scale;
      uint16_t* out = static_cast<uint16_t*>(p.out);
#pragma unroll
      for (int r = 0; r < RowTiles; ++r) {
        const int row = 8 * r + 2 * t;
        // Rows behind the last one are never stored, and a pipeline's product has zeros there.
        const float first = row < p.m ? weight_scale * nvfp4_terms::Unit(p.units[row * p.unit_stride]) : 0.0f;
        const float second = row + 1 < p.m ? weight_scale * nvfp4_terms::Unit(p.units[(row + 1) * p.unit_stride]) : 0.0f;
        const float v[4] = {acc[r][0] * first, acc[r][1] * second, acc[r][2] * first, acc[r][3] * second};
        if (kGateUp || p.swiglu) {
          float up[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) up[i] = Half<T>::Round(__shfl_xor_sync(0xffffffffu, v[i], 16));
          if (g < 4) {
            const int col = (column - g) / 2 + g;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float gate = Half<T>::Round(v[i]);
              const uint16_t bits = Half<T>::Bits(gate / (1.f + expf(-gate)) * up[i]);
              if constexpr (kGateUp) {
                product[row + (i & 1)][col + 4 * (i >> 1) - tile * (kTileColumns / 2)] = bits;
              } else if (row + (i & 1) < p.m && column + 8 * (i >> 1) < p.n) {
                out[static_cast<int64_t>(row + (i & 1)) * (p.n / 2) + col + 4 * (i >> 1)] = bits;
              }
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            if (row + (i & 1) < p.m && column + 8 * (i >> 1) < p.n)
              out[static_cast<int64_t>(row + (i & 1)) * p.n + column + 8 * (i >> 1)] = Half<T>::Bits(v[i]);
        }
      }
    }
    if constexpr (kGateUp) {
      __syncthreads();
      // Rows of 64 values, one step of a chunk of the down projection. Rows behind the last one are encoded too: whole warps.
      for (int i = tid; i < kRows * 8; i += kThreads) {
        float v[8];
        Half<T>::Unpack(*reinterpret_cast<const uint4*>(&product[i >> 3][(i & 7) * 8]), v);
        nvfp4_terms::Encode<Terms>(v, *p.product_scale, p.product_rows, i >> 3, tile * 8 + (i & 7), kRows);
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) *const_cast<volatile uint32_t*>(p.ready + tile) = 1;
    }
    if constexpr (Splits > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int r = 0; r < RowTiles; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
  }
}

int StageCount(int k) { return k / (kStepValues * kStageSteps); }

template <typename... KernelArgsT, typename... Args>
Status LaunchBlocks(void (*kernel)(KernelArgsT...), int blocks, int shared_bytes, cudaStream_t stream, const Args&... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = shared_bytes;
  config.stream = stream;
  return CUDA_CALL(cudaLaunchKernelEx(&config, kernel, static_cast<KernelArgsT>(args)...));
}

template <typename T, int Terms>
Status LaunchTyped(const NvFp4PromptParams& p, const CUtensorMap& weight_map, const KernelArgs& args,
                   cudaStream_t stream) {
  ORT_RETURN_IF_ERROR(LaunchBlocks(QuantizeRowsKernel<T, Terms>, p.m, 0, stream, static_cast<const T*>(p.a), p.input_scale,
                                   static_cast<uint8_t*>(p.rows), p.m, p.k));
  const int blocks = ((p.m + kTileRows - 1) / kTileRows) * ((p.n + kTileColumns - 1) / kTileColumns);
  constexpr int kSharedBytes = MultiplyStages(Terms) * MultiplyStageBytes(Terms);
  const auto kernel = p.swiglu ? MultiplyKernel<T, Terms, true> : MultiplyKernel<T, Terms, false>;
  CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
  return LaunchBlocks(kernel, blocks, kSharedBytes, stream, weight_map, args);
}

bool EncodeWeightMap(CUtensorMap& map, const void* base, uint64_t width, int rows, uint32_t box_width, bool swizzle) {
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(width), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(width)};
  const cuuint32_t box[2] = {box_width, kTileColumns};
  const cuuint32_t element_strides[2] = {1, 1};
  return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides, box,
                                element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

struct TermsMaps {
  CUtensorMap weights;
  CUtensorMap scales;
};

template <typename T, TermsMode Mode, int Terms, int RowTiles, int Splits>
Status LaunchTermsKernel(const TermsMaps& maps, const TermsArgs& args, int num_sms, cudaStream_t stream) {
  constexpr auto kKernel = &TermsKernel<T, Mode, Terms, RowTiles, Splits>;
  constexpr int kSharedBytes = kSwizzleSpan + TermStages(RowTiles) * kTermWeightBytes +
                               kTermActStages * nvfp4_terms::ChunkBytes(8 * RowTiles, Terms);
  CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(kKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
  onnxruntime::cuda::PreferSharedMemory<kKernel>();
  const int tiles = (args.n + kTileColumns - 1) / kTileColumns;
  const int max_clusters = num_sms / Splits;
  const int items = (tiles + max_clusters - 1) / max_clusters;
  const int clusters = (tiles + items - 1) / items;
  static onnxruntime::cuda::CudaPerDeviceFlag image;
  return CUDA_CALL(onnxruntime::cuda::LaunchKernelPdl(image, kKernel, dim3(clusters * Splits), dim3(kThreads), kSharedBytes,
                                                      stream, maps.weights, maps.scales, args));
}

// Splits K where the column tiles alone would leave SMs without work.
template <typename T, TermsMode Mode, int Terms>
Status LaunchTermsRows(const TermsMaps& maps, const TermsArgs& args, int num_sms, cudaStream_t stream) {
  // The gate and up projection is never split: its blocks write what they compute.
  constexpr int kSplits = Mode == TermsMode::kGateUp ? 1 : 2;
  const bool split = kSplits > 1 && args.k >= kSplits * kChunkValues &&
                     (args.n + kTileColumns - 1) / kTileColumns * kSplits <= num_sms;
  if (args.m <= 16) {
    return split ? LaunchTermsKernel<T, Mode, Terms, 2, kSplits>(maps, args, num_sms, stream)
                 : LaunchTermsKernel<T, Mode, Terms, 2, 1>(maps, args, num_sms, stream);
  }
  if (args.m <= 32) {
    return split ? LaunchTermsKernel<T, Mode, Terms, 4, kSplits>(maps, args, num_sms, stream)
                 : LaunchTermsKernel<T, Mode, Terms, 4, 1>(maps, args, num_sms, stream);
  }
  if constexpr (Mode != TermsMode::kPlain) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "The MLP pipeline takes up to 32 rows.");
  } else {
    return args.m <= 48 ? LaunchTermsKernel<T, Mode, Terms, 6, 1>(maps, args, num_sms, stream)
                        : LaunchTermsKernel<T, Mode, Terms, 8, 1>(maps, args, num_sms, stream);
  }
}

template <typename T, int Terms>
Status LaunchEncodeTerms(const NvFp4TermsParams& p, float* units, cudaStream_t stream) {
  return CUDA_CALL(onnxruntime::cuda::LaunchKernel(
      &EncodeTermsKernel<T, Terms>, dim3(p.m * kEncodeParts), dim3(256), stream, onnxruntime::cuda::DensePdlEnabled(),
      static_cast<const T*>(p.a), static_cast<uint8_t*>(p.rows), units, p.k, nvfp4_terms::TileRows(p.m)));
}

template <typename T, int Terms>
Status LaunchTermsProduct(const NvFp4TermsParams& p, const TermsMaps& maps, const NvFp4TermsParams* down,
                          const TermsMaps& down_maps, uint32_t* ready, int num_sms, cudaStream_t stream) {
  const float* units = p.input_scale;
  int unit_stride = 0;
  if (!p.encoded) {
    float* row_units = reinterpret_cast<float*>(static_cast<uint8_t*>(p.rows) + nvfp4_terms::Bytes(p.m, p.k, Terms));
    ORT_RETURN_IF_ERROR((LaunchEncodeTerms<T, Terms>(p, row_units, stream)));
    units = row_units;
    unit_stride = 1;
  }
  TermsArgs args{static_cast<const uint8_t*>(p.rows), p.weight_scale_2, units, unit_stride, p.y, nullptr, nullptr, nullptr,
                 p.m, p.n, p.k, p.swiglu};
  if (down == nullptr) return LaunchTermsRows<T, TermsMode::kPlain, Terms>(maps, args, num_sms, stream);
  args.product_rows = static_cast<uint8_t*>(down->rows);
  args.product_scale = down->input_scale;
  args.ready = ready;
  ORT_RETURN_IF_ERROR((LaunchTermsRows<T, TermsMode::kGateUp, Terms>(maps, args, num_sms, stream)));
  const TermsArgs down_args{static_cast<const uint8_t*>(down->rows), down->weight_scale_2, down->input_scale, 0, down->y,
                            nullptr, nullptr, ready, down->m, down->n, down->k, false};
  return LaunchTermsRows<T, TermsMode::kDown, Terms>(down_maps, down_args, num_sms, stream);
}

Status EncodeTermsMaps(const NvFp4TermsParams& p, TermsMaps& maps) {
  ORT_RETURN_IF_NOT(EncodeWeightMap(maps.weights, p.b, p.k / 2, p.n, kChunkValues / 2, true) &&
                        EncodeWeightMap(maps.scales, p.weight_scale, p.k / 16, p.n, kChunkValues / 16, false),
                    "cuTensorMapEncodeTiled rejected the NVFP4 weights");
  return Status::OK();
}

Status LaunchTerms(const NvFp4TermsParams& p, const NvFp4TermsParams* down, uint32_t* ready, cudaStream_t stream) {
  int device = 0;
  int num_sms = 0;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&device));
  CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device));
  TermsMaps maps{}, down_maps{};
  ORT_RETURN_IF_ERROR(EncodeTermsMaps(p, maps));
  if (down != nullptr) ORT_RETURN_IF_ERROR(EncodeTermsMaps(*down, down_maps));
  const auto typed = [&](auto type) {
    using T = decltype(type);
    return p.terms == 2 ? LaunchTermsProduct<T, 2>(p, maps, down, down_maps, ready, num_sms, stream)
                        : LaunchTermsProduct<T, 3>(p, maps, down, down_maps, ready, num_sms, stream);
  };
  return p.is_bf16 ? typed(nv_bfloat16{}) : typed(half{});
}

}  // namespace

bool IsNvFp4TermsProductSupported(int m, int n, int k, int terms, const void* a, const void* b, const void* weight_scale) {
  const auto aligned = [](const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % 16 == 0; };
  return nvfp4_terms::Bytes(m, k, terms) != 0 && aligned(b) && aligned(weight_scale) &&
         IsNvFp4PromptProductSupported(n, k, a, a);
}

// The encoded rows, then the units of their block scales.
size_t GetNvFp4TermsRowBytes(int m, int k, int terms) { return nvfp4_terms::Bytes(m, k, terms) + sizeof(float) * m; }

Status LaunchNvFp4TermsProduct(const NvFp4TermsParams& p, cudaStream_t stream) {
  return LaunchTerms(p, nullptr, nullptr, stream);
}

bool IsNvFp4GatedMlpSupported(int m, int n, int down_k, int num_sms) {
  // Every block of the gate and up projection must be able to run at once, one on an SM, and a chunk of the down projection
  // must be four whole tiles of the product.
  return m <= 32 && n == 2 * down_k && down_k % kChunkValues == 0 && num_sms >= 2;
}

Status LaunchNvFp4GatedMlp(const NvFp4TermsParams& gate_up, const NvFp4TermsParams& down, uint32_t* ready,
                           cudaStream_t stream) {
  return LaunchTerms(gate_up, &down, ready, stream);
}

bool IsNvFp4PromptProductSupported(int n, int k, const void* a, const void* y) {
  static onnxruntime::cuda::CudaPerDeviceFlag available;
  return k % (kStepValues * kStageSteps) == 0 && n % 64 == 0 && reinterpret_cast<uintptr_t>(a) % 16 == 0 &&
         reinterpret_cast<uintptr_t>(y) % 16 == 0 && available.Get([](int /*device*/) {
           return onnxruntime::cuda::KernelImagesAtLeast(120, MultiplyKernel<nv_bfloat16, 1, false>);
         });
}

size_t GetNvFp4PromptRowBytes(int m, int k, int terms) {
  const size_t tiles = (static_cast<size_t>(m) + kTileRows - 1) / kTileRows;
  return tiles * StageCount(k) * kActStageBytes * terms;
}

size_t GetNvFp4PromptScaleBytes(int n, int k) {
  const size_t tiles = (static_cast<size_t>(n) + kTileColumns - 1) / kTileColumns;
  return tiles * StageCount(k) * kWeightScaleBytes;
}

Status LaunchNvFp4PromptProduct(const NvFp4PromptParams& p, cudaStream_t stream) {
  const int steps = p.k / kStepValues;
  RepackWeightScalesKernel<<<dim3((steps + kWarps - 1) / kWarps, (p.n + kTileColumns - 1) / kTileColumns), kThreads, 0, stream>>>(
      static_cast<const uint32_t*>(p.weight_scale), static_cast<uint4*>(p.scales), p.n, steps);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  CUtensorMap weight_map;
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(p.k / 2), static_cast<cuuint64_t>(p.n)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(p.k / 2)};
  const cuuint32_t box[2] = {kStageSteps * kStepValues / 2, kTileColumns};
  const cuuint32_t element_strides[2] = {1, 1};
  ORT_RETURN_IF_NOT(cuTensorMapEncodeTiled(&weight_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p.b), dims,
                                           strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                           CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
                    "cuTensorMapEncodeTiled rejected the NVFP4 weights");
  const KernelArgs args{static_cast<const uint8_t*>(p.rows), static_cast<const uint8_t*>(p.scales), p.weight_scale_2,
                        p.input_scale, p.y, p.m, p.n, p.k};
  if (p.is_bf16) {
    return p.terms == 2 ? LaunchTyped<nv_bfloat16, 2>(p, weight_map, args, stream)
                        : LaunchTyped<nv_bfloat16, 1>(p, weight_map, args, stream);
  }
  return p.terms == 2 ? LaunchTyped<half, 2>(p, weight_map, args, stream)
                      : LaunchTyped<half, 1>(p, weight_map, args, stream);
}

}  // namespace onnxruntime::contrib::cuda
