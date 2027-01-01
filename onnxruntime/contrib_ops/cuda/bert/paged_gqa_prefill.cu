// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Causal prompt attention over an INT8 cache for a group of 16 query heads per KV head, on the integer tensor cores, which
// multiply twice as fast as in FP16 / BF16.
//
// A block serves four consecutive tokens and one KV head: a warp has the 16 heads of a token, which are the rows of its
// MMAs, and all warps read the same keys and values, which arrive in shared memory while the unit of 128 keys before them is
// computed. They are the codes of the cache. A query row is rounded to INT8 with a scale of its own. The probabilities of a
// unit are rounded to 8 bits, relative to the largest of them, and the row is normalized by the sum of the rounded ones.
// Everything between two units is in FP32.

#include "contrib_ops/cuda/bert/paged_gqa_decode.h"
#include "contrib_ops/cuda/bert/paged_gqa_decode.cuh"

#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

using namespace paged_gqa;

constexpr int kBlockTokens = 4;  // one warp each
constexpr int kThreads = kBlockTokens * 32;
constexpr int kUnitKeys = 128;
constexpr int kUnitBytes = kUnitKeys * kHead;
constexpr int kSharedBytes = 4 * kUnitBytes;

// Conversions between integers and floats run at an eighth of the rate of an addition. The bits of 1.5 * 2^23 + i are those of
// 1.5 * 2^23 plus i for |i| < 2^22. An integer product that starts from them is a float when it ends, and adding the
// constant to a float rounds it into the low bits.
constexpr int kIntegerBase = 0x4b400000;
constexpr float kFloatBase = 12582912.0f;

template <bool kUnsignedA>
__device__ __forceinline__ void MmaInt8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (kUnsignedA) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
#endif
}

__device__ __forceinline__ float RowMax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

// The low bytes of four floats rounded by adding kFloatBase.
__device__ __forceinline__ uint32_t PackLowBytes(float a, float b, float c, float d) {
  const uint32_t ab = __byte_perm(__float_as_uint(a), __float_as_uint(b), 0x0040);
  const uint32_t cd = __byte_perm(__float_as_uint(c), __float_as_uint(d), 0x0040);
  return __byte_perm(ab, cd, 0x5410);
}

__device__ __forceinline__ uint32_t SharedAddress(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// The 16-byte piece `piece` of a key's row is stored at piece ^ (key % 8), so that eight rows are read from different banks.
__device__ __forceinline__ int PieceOffset(int key, int piece) { return key * kHead + 16 * (piece ^ (key & 7)); }

__global__ void __launch_bounds__(kThreads, 2) PagedGqaPrefillKernel(const PagedGqaDecodeParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;  // rows g and g + 8 of the products, columns 2 t and 2 t + 1 of every eight
  const int first = static_cast<int>(blockIdx.x) * kBlockTokens, q = first + warp, hk = static_cast<int>(blockIdx.y);
  const bool active = q < p.tokens;
  // Two units: one is computed, the next one arrives.
  extern __shared__ __align__(16) uint8_t cache[];
  auto* keys = reinterpret_cast<uint8_t (*)[kUnitBytes]>(cache);
  auto* values = keys + 2;

  onnxruntime::cuda::PdlWait();
  const RequestRange range = GetRange(p, active ? q : p.tokens - 1);
  const int past = range.step_begin;
  const int block_lo = p.local_window > 0 ? max(0, past + first + 1 - p.local_window) : 0;
  const int block_hi = past + min(first + kBlockTokens, p.tokens);
  const int lo = range.lo, hi = active ? range.hi : 0;
  const int first_unit = block_lo / kUnitKeys, end_unit = (block_hi + kUnitKeys - 1) / kUnitKeys;

  const int* table = p.block_table + static_cast<int64_t>(range.batch_index) * p.max_blocks_per_seq;
  const int64_t head_stride = static_cast<int64_t>(p.kv_heads) * kHead;  // bytes between consecutive slots
  const uint8_t* const key_cache = static_cast<const uint8_t*>(p.key_cache);
  const uint8_t* const value_cache = static_cast<const uint8_t*>(p.value_cache);
  const auto mapped_block = [&](int unit) {
    const int page = unit * kUnitKeys / p.block_size;
    const int blk = page < p.max_blocks_per_seq ? table[page] : -1;
    return blk >= 0 && blk < p.num_blocks ? blk : -1;
  };
  const auto request = [&](int unit, int blk) {
    if (blk >= 0) {
      const int64_t slot = static_cast<int64_t>(blk) * p.block_size + unit * kUnitKeys % p.block_size;
      const int64_t base = (slot * p.kv_heads + hk) * kHead;
#pragma unroll
      for (int i = tid; i < kUnitBytes / 16; i += kThreads) {
        const int key = i >> 3, piece = i & 7, offset = PieceOffset(key, piece);
        const int64_t source = base + key * head_stride + 16 * piece;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(SharedAddress(keys[unit & 1] + offset)), "l"(key_cache + source) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(SharedAddress(values[unit & 1] + offset)), "l"(value_cache + source) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  int blk = mapped_block(first_unit);
  request(first_unit, blk);

  // Q in the permuted channel order of the decode kernel: lane (g, t) has the channels [32 t, 32 t + 32) of rows g and
  // g + 8, and K step kt of a product takes 32 t + 8 kt + {0 .. 7} from each lane.
  uint32_t qc[4][4];
  float q_scale[2];
  int scale_exp = 0, mult_exp = 0;
  const float scale_mantissa = frexpf(p.scale, &scale_exp);
  const float mult_mantissa = frexpf(p.qk_scale_mult != nullptr ? *p.qk_scale_mult : 1.0f, &mult_exp);
  const float log2_scale_mantissa = scale_mantissa * mult_mantissa * (kLog2E / 127.0f);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int64_t row = static_cast<int64_t>(range.token) * p.num_heads + hk * kRows + g + 8 * r;
    const uint4* src = reinterpret_cast<const uint4*>(p.query + row * kHead + 32 * t);
    float qf[32];
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 v = src[c];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        qf[8 * c + 2 * w] = __uint_as_float(Word(v, w) << 16);
        qf[8 * c + 2 * w + 1] = __uint_as_float(Word(v, w) & 0xffff0000u);
      }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(qf[i]));
    amax = RowMax(amax);
    // Keep the reciprocal bounded even when the K-scale fold leaves Q near the BF16 underflow limit.
    const int query_exp = amax > 0.0f && isfinite(amax) ? max(-126, min(126, ilogbf(amax) + 1)) : 0;
    const float normalize = ldexpf(1.0f, -query_exp);
    const float query_mantissa = amax * normalize;
    const float to_code = query_mantissa > 0.0f ? 127.0f / query_mantissa : 0.0f;
    q_scale[r] = ldexpf(query_mantissa * log2_scale_mantissa, query_exp + scale_exp + mult_exp);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float* x = qf + 4 * i;
      qc[i >> 1][2 * (i & 1) + r] = PackLowBytes(
          (x[0] * normalize) * to_code + kFloatBase, (x[1] * normalize) * to_code + kFloatBase,
          (x[2] * normalize) * to_code + kFloatBase, (x[3] * normalize) * to_code + kFloatBase);
    }
  }

  float m[2] = {-INFINITY, -INFINITY};  // the maximum that l and o are relative to, in the log2 domain
  float l[2] = {0.0f, 0.0f};
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;

  for (int unit = first_unit; unit < end_unit; ++unit) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();  // the unit is there, and nobody reads the one before it any more
    const bool mapped = blk >= 0;
    if (unit + 1 < end_unit) {
      blk = mapped_block(unit + 1);
      request(unit + 1, blk);
    }
    const uint8_t* k = keys[unit & 1];
    const uint8_t* v = values[unit & 1];
    const int key0 = unit * kUnitKeys;

    // Remove the accumulator bias before scaling so the bias cannot overflow for large K scales.
    float s[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int key = 8 * nt + g;
      const uint4 k0 = *reinterpret_cast<const uint4*>(k + PieceOffset(key, 2 * t));
      const uint4 k1 = *reinterpret_cast<const uint4*>(k + PieceOffset(key, 2 * t + 1));
      int d[4] = {kIntegerBase, kIntegerBase, kIntegerBase, kIntegerBase};
      MmaInt8<false>(d, qc[0][0], qc[0][1], qc[0][2], qc[0][3], k0.x, k0.y);
      MmaInt8<false>(d, qc[1][0], qc[1][1], qc[1][2], qc[1][3], k0.z, k0.w);
      MmaInt8<false>(d, qc[2][0], qc[2][1], qc[2][2], qc[2][3], k1.x, k1.y);
      MmaInt8<false>(d, qc[3][0], qc[3][1], qc[3][2], qc[3][3], k1.z, k1.w);
#pragma unroll
      for (int i = 0; i < 4; ++i) s[nt][i] = (__int_as_float(d[i]) - kFloatBase) * q_scale[i >> 1];
    }
    if (!mapped || key0 < lo || key0 + kUnitKeys > hi) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int position = key0 + 8 * nt + 2 * t + (i & 1);
          if (!mapped || position < lo || position >= hi) s[nt][i] = -INFINITY;
        }
      }
    }
    float shift[2], weight[2], alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float x = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) x = fmaxf(x, fmaxf(s[nt][2 * r], s[nt][2 * r + 1]));
      x = RowMax(x);
      const float top = fmaxf(m[r], x);
      alpha[r] = m[r] == -INFINITY ? 0.0f : Exp2(m[r] - top);
      weight[r] = x == -INFINITY ? 0.0f : Exp2(x - top);
      shift[r] = x == -INFINITY ? 0.0f : -x;
      m[r] = top;
    }
    // Many units with individually tiny weights can still have significant combined mass.
    if (!__any_sync(0xffffffffu, weight[0] > 0.0f || weight[1] > 0.0f)) continue;

    // The first fragments of the second product: K step ks takes the keys 32 ks + 8 i + 2 t + {0, 1} of a lane, i = 0 .. 3.
    uint32_t pc[4][4];
    int sums[4] = {kIntegerBase, kIntegerBase, kIntegerBase, kIntegerBase};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int word = 0; word < 2; ++word) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float* a = s[4 * ks + 2 * word] + 2 * r;
          const float* b = s[4 * ks + 2 * word + 1] + 2 * r;
          pc[ks][2 * word + r] = PackLowBytes(
              Exp2(a[0] + shift[r]) * 255.0f + kFloatBase, Exp2(a[1] + shift[r]) * 255.0f + kFloatBase,
              Exp2(b[0] + shift[r]) * 255.0f + kFloatBase, Exp2(b[1] + shift[r]) * 255.0f + kFloatBase);
        }
      }
      // The probabilities times ones: every lane gets the sums of its rows.
      MmaInt8<true>(sums, pc[ks][0], pc[ks][1], pc[ks][2], pc[ks][3], 0x01010101u, 0x01010101u);
    }
    float o_offset[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      l[r] = l[r] * alpha[r] + weight[r] * (__int_as_float(sums[2 * r]) - kFloatBase);
      o_offset[r] = -kFloatBase * weight[r];
    }
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      // Channels 16 pair + 2 j and + 2 j + 1 are column j of two products: a transposed matrix of 16-bit elements has both.
      int d[2][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) d[0][i] = d[1][i] = kIntegerBase;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        // Lanes 8 i .. 8 i + 7 give the addresses of the rows of matrix i, the keys 32 ks + 8 i + {0 .. 7}.
        uint32_t x0, x1, x2, x3;
        const uint32_t address = SharedAddress(v + PieceOffset(32 * ks + lane, pair));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(address));
        MmaInt8<true>(d[0], pc[ks][0], pc[ks][1], pc[ks][2], pc[ks][3], __byte_perm(x0, x1, 0x6420), __byte_perm(x2, x3, 0x6420));
        MmaInt8<true>(d[1], pc[ks][0], pc[ks][1], pc[ks][2], pc[ks][3], __byte_perm(x0, x1, 0x7531), __byte_perm(x2, x3, 0x7531));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = i >> 1;
        o[2 * pair][i] = o[2 * pair][i] * alpha[r] + (__int_as_float(d[0][i]) * weight[r] + o_offset[r]);
        o[2 * pair + 1][i] = o[2 * pair + 1][i] * alpha[r] + (__int_as_float(d[1][i]) * weight[r] + o_offset[r]);
      }
    }
  }

  if (!active) return;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float inv = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
    const int head = hk * kRows + g + 8 * r;
    const int64_t out_row = (static_cast<int64_t>(q) * p.num_heads + head) * kHead;
    const __nv_bfloat16* gate = p.gate != nullptr ? p.gate + static_cast<int64_t>(q) * p.gate_stride + head * kHead : nullptr;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int channel = 16 * (i >> 1) + 2 * (2 * t + c) + (i & 1);
        const float vs = p.v_scale != nullptr ? p.v_scale[hk * kHead + channel] : 1.0f;
        p.output[out_row + channel] = Epilogue(o[i][2 * r + c] * inv, vs, p.v_scale != nullptr,
                                               gate != nullptr ? gate + channel : nullptr);
      }
    }
  }
#endif
}

}  // namespace

bool PagedGqaPrefillSupported(int batch, int tokens, int num_heads, int kv_heads, int head_size, int block_size,
                              int device_sm) {
  // One sequence: the tokens of a block share their keys. SM 9.x has faster ways to run a prompt.
  constexpr int kMinTokens = 65;
  if ((device_sm != 120 && device_sm != 121) || batch != 1 || tokens < kMinTokens ||
      kv_heads <= 0 || num_heads != kRows * kv_heads || head_size != kHead || block_size % kUnitKeys != 0) {
    return false;
  }
  static onnxruntime::cuda::CudaPerDeviceFlag image;
  return image.Get([](int) { return onnxruntime::cuda::KernelImagesAtLeast(80, PagedGqaPrefillKernel); });
}

Status LaunchPagedGqaPrefill(const PagedGqaDecodeParams& params, cudaStream_t stream) {
  CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(PagedGqaPrefillKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kSharedBytes));
  static onnxruntime::cuda::CudaPerDeviceFlag image;
  return CUDA_CALL(onnxruntime::cuda::LaunchKernelPdl(
      image, PagedGqaPrefillKernel, dim3((params.tokens + kBlockTokens - 1) / kBlockTokens, params.kv_heads),
      dim3(kThreads), kSharedBytes, stream, params));
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
