// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Native Blackwell SM120a kernels for MoEPacked NVFP4 weights (kGgmlTypeNVFP4 = 40):
//   1. Prefill: mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 W4A4 Tensor Core FC1 & FC2
//      with four-over-six activation quantization, 2x A-tile warp reuse (128 FC1 / 256 FC2 ch/CTA),
//      warp-shuffle weight-load halving, and specialized full-tile inner loops.
//   2. Decode: Persistent TMA-pipelined (cp.async.bulk + L2::evict_first + PDL) FC1 & FC2
//      using SM120a hardware cvt.rn.bf16x2.e2m1x2 / cvt.rn.bf16x2.e4m3x2 / mul.rn.bf16x2.
//
// Compiled exclusively into the sm_120 TMA object library when ORT_ENABLE_BLOCKQUANT_SM120 is defined
// and guarded at runtime on compute capability 12.0 / 12.1 with a loaded SM12x kernel image.

#include "contrib_ops/cuda/moe/moe_packed.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

#include "core/common/parse_string.h"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cuda_per_device_flag.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"
#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)

__device__ __forceinline__ float WarpReduceMax(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float DecodeUe4m3Dev(uint8_t s) {
  if (s >= 127u) return 0.0f;
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s), __NV_E4M3)));
}

__device__ __forceinline__ uint8_t EncodeUe4m3Dev(float x) {
  if (!(x > 0.0f)) return 0u;
  const float clamped = fminf(x, 448.0f);
  const uint8_t raw = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
  return (raw >= 127u) ? 126u : raw;
}

// Branchless SWAR sanitize of 4 packed E4M3FN scale bytes: maps 0x7F / 0xFF (NaN/zero-pad) to 0x00.
__device__ __forceinline__ uint32_t SanitizeUe4m3x4(uint32_t sc4) {
  const uint32_t m = ((sc4 & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
  const uint32_t clear_mask = (m >> 7) * 0xFFu;
  return sc4 & ~clear_mask;
}

// Repack 8 GGML split-nibble FP4 codes from two uint32_t words (4 bytes each, nibble at bit `shift` = 0 or 4)
// into one uint32_t holding 8 contiguous E2M1 nibbles (e0 in bits 3:0, ..., e7 in bits 31:28).
__device__ __forceinline__ uint32_t RepackGgmlNvfp4x8(uint32_t q0, uint32_t q1, int shift) {
  const uint32_t u0 = (q0 >> shift) & 0x0F0F0F0Fu;
  const uint32_t u1 = (q1 >> shift) & 0x0F0F0F0Fu;
  const uint32_t p0 = (u0 | (u0 >> 4)) & 0x00FF00FFu;
  const uint32_t p1 = (u1 | (u1 >> 4)) & 0x00FF00FFu;
  return __byte_perm(p0, p1, 0x6420u);
}

// PTX ISA 9.2 (CUDA 13.2+) adds direct cvt.rn.bf16x2.{e4m3x2,e2m1x2}; CUDA 12.8-13.1 (PTX 8.7-9.1)
// support cvt.rn.f16x2.{e4m3x2,e2m1x2}, which is bit-exact because E4M3FN and E2M1 fit exactly in FP16 and FP32.
__device__ __forceinline__ uint32_t CvtE4m3x2ToBf16x2Sm120(uint16_t pair_bits) {
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
  uint32_t bf2_bits;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2_bits) : "h"(pair_bits));
  return bf2_bits;
#else
  uint32_t f16_bits;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16_bits) : "h"(pair_bits));
  const __half2 h2 = *reinterpret_cast<const __half2*>(&f16_bits);
  const __nv_bfloat162 bf2 = __float22bfloat162_rn(__half22float2(h2));
  return *reinterpret_cast<const uint32_t*>(&bf2);
#endif
}

__device__ __forceinline__ uint32_t CvtE2m1x2ToBf16x2Sm120(uint32_t byte_val) {
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
  uint32_t bf2_bits;
  asm("{\n"
      ".reg .b8 p;\n"
      "mov.b32 {p, _, _, _}, %1;\n"
      "cvt.rn.bf16x2.e2m1x2 %0, p;\n"
      "}\n"
      : "=r"(bf2_bits)
      : "r"(byte_val));
  return bf2_bits;
#else
  uint32_t f16_bits;
  asm("{\n"
      ".reg .b8 p;\n"
      "mov.b32 {p, _, _, _}, %1;\n"
      "cvt.rn.f16x2.e2m1x2 %0, p;\n"
      "}\n"
      : "=r"(f16_bits)
      : "r"(byte_val));
  const __half2 h2 = *reinterpret_cast<const __half2*>(&f16_bits);
  const __nv_bfloat162 bf2 = __float22bfloat162_rn(__half22float2(h2));
  return *reinterpret_cast<const uint32_t*>(&bf2);
#endif
}

// Hardware SM120a decode of 8 contiguous E2M1 nibbles (packed in `packed8`) scaled by one E4M3FN byte `scale_u8`
// into 4 x bf16x2 (`uint4`). E2M1 x E4M3 fits exactly in BF16 (at most 6 significand bits).
__device__ __forceinline__ uint4 DecodePackedE2m1x8ToBf16x2Sm120(uint32_t packed8, uint8_t scale_u8) {
  const uint8_t clean_sc = (scale_u8 >= 127u) ? 0u : scale_u8;
  const uint16_t sc_pair = static_cast<uint16_t>(clean_sc | (static_cast<uint32_t>(clean_sc) << 8));
  const uint32_t sc_bf2 = CvtE4m3x2ToBf16x2Sm120(sc_pair);

  uint4 out;
  auto dec_byte = [&](uint32_t b_val) -> uint32_t {
    const uint32_t vals = CvtE2m1x2ToBf16x2Sm120(b_val);
    uint32_t res;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(res) : "r"(vals), "r"(sc_bf2));
    return res;
  };
  out.x = dec_byte(packed8 & 0xFFu);
  out.y = dec_byte((packed8 >> 8) & 0xFFu);
  out.z = dec_byte((packed8 >> 16) & 0xFFu);
  out.w = dec_byte(packed8 >> 24);
  return out;
}

__device__ __forceinline__ void DecodeNvfp4Pair64SmemSm120(
    const uint8_t* blk, int t, uint4& out0, uint4& out1) {
  const auto* p32 = reinterpret_cast<const uint32_t*>(blk);
  const uint32_t sc4 = p32[0];
  const int g0 = t >> 1;
  const int g1 = 2 + g0;
  const int shift = (t & 1) * 4;
  const uint32_t packed0 = RepackGgmlNvfp4x8(p32[1 + 2 * g0], p32[2 + 2 * g0], shift);
  const uint32_t packed1 = RepackGgmlNvfp4x8(p32[1 + 2 * g1], p32[2 + 2 * g1], shift);
  out0 = DecodePackedE2m1x8ToBf16x2Sm120(packed0, static_cast<uint8_t>((sc4 >> (8 * g0)) & 0xFFu));
  out1 = DecodePackedE2m1x8ToBf16x2Sm120(packed1, static_cast<uint8_t>((sc4 >> (8 * g1)) & 0xFFu));
}

__device__ __forceinline__ uint4 DecodeNvfp4Sub32SmemSm120(const uint8_t* blk, int sub32, int t) {
  const auto* p32 = reinterpret_cast<const uint32_t*>(blk);
  const uint32_t sc4 = p32[0];
  const int grp = (sub32 << 1) + (t >> 1);
  const int shift = (t & 1) * 4;
  const uint32_t packed = RepackGgmlNvfp4x8(p32[1 + 2 * grp], p32[2 + 2 * grp], shift);
  return DecodePackedE2m1x8ToBf16x2Sm120(packed, static_cast<uint8_t>((sc4 >> (8 * grp)) & 0xFFu));
}

__device__ __forceinline__ void PackE2m1x16FromFloats(
    const float (&v)[16], float inv_scale, uint32_t& codes_lo, uint32_t& codes_hi) {
  float s[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    s[i] = v[i] * inv_scale;
  }
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "mov.b32 %1, {b4, b5, b6, b7};\n"
      "}\n"
      : "=r"(codes_lo), "=r"(codes_hi)
      : "f"(s[0]), "f"(s[1]), "f"(s[2]), "f"(s[3]),
        "f"(s[4]), "f"(s[5]), "f"(s[6]), "f"(s[7]),
        "f"(s[8]), "f"(s[9]), "f"(s[10]), "f"(s[11]),
        "f"(s[12]), "f"(s[13]), "f"(s[14]), "f"(s[15]));
}

__device__ __forceinline__ float EvalE2m1x8L1Error(uint32_t codes, const float* orig, float scale) {
  float err = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t byte_val = (codes >> (8 * i)) & 0xFFu;
    const uint32_t bf2_bits = CvtE2m1x2ToBf16x2Sm120(byte_val);
    const __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(&bf2_bits);
    const float2 f2 = __bfloat1622float2(pair);
    err += fabsf(f2.x * scale - orig[2 * i]) + fabsf(f2.y * scale - orig[2 * i + 1]);
  }
  return err;
}

__device__ __forceinline__ void MmaMxf4Nvf4(
    float (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
  constexpr unsigned short kScaleBlockId = 0;
  constexpr unsigned short kScaleThreadId = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
      "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(kScaleBlockId), "h"(kScaleThreadId),
        "r"(sfb), "h"(kScaleBlockId), "h"(kScaleThreadId));
}

__device__ __forceinline__ void PrefetchNvfp4Row64(
    const uint32_t* p32, int t, uint32_t& my_q0, uint32_t& my_q1) {
  const int my_grp = ((t & 1) << 1) + (t >> 1);
  my_q0 = __ldg(p32 + 1 + 2 * my_grp);
  my_q1 = __ldg(p32 + 2 + 2 * my_grp);
}

__device__ __forceinline__ void RepackPrefetchedNvfp4Row64(
    int t, uint32_t my_q0, uint32_t my_q1, uint32_t& a_lo, uint32_t& a_hi) {
  const int odd = t & 1;
  const uint32_t peer_q0 = __shfl_xor_sync(0xFFFFFFFFu, my_q0, 1);
  const uint32_t peer_q1 = __shfl_xor_sync(0xFFFFFFFFu, my_q1, 1);
  const uint32_t lo_q0 = odd ? peer_q0 : my_q0;
  const uint32_t lo_q1 = odd ? peer_q1 : my_q1;
  const uint32_t hi_q0 = odd ? my_q0 : peer_q0;
  const uint32_t hi_q1 = odd ? my_q1 : peer_q1;
  const int shift = odd * 4;
  a_lo = RepackGgmlNvfp4x8(lo_q0, lo_q1, shift);
  a_hi = RepackGgmlNvfp4x8(hi_q0, hi_q1, shift);
}

// Loads one 36-byte GGML NVFP4 block (64 weights) for a row using warp-shuffle sharing across
// even/odd `t` pairs (t=0,1 share g0=0 & g1=2; t=2,3 share g0=1 & g1=3), halving global __ldg count.
__device__ __forceinline__ void LoadAndRepackNvfp4Row64Shared(
    const uint32_t* p32, int t, uint32_t& a_lo, uint32_t& a_hi) {
  uint32_t my_q0, my_q1;
  PrefetchNvfp4Row64(p32, t, my_q0, my_q1);
  RepackPrefetchedNvfp4Row64(t, my_q0, my_q1, a_lo, a_hi);
}

__device__ __forceinline__ __nv_bfloat16 EvalFc1ActSm120(
    float g_raw, float u_raw, int expert, const MoEPackedParams& p) {
  if (p.gate_up_scales != nullptr) {
    const float sc = __ldg(p.gate_up_scales + expert);
    g_raw *= sc;
    u_raw *= sc;
  }
  const float g_val = __bfloat162float(__float2bfloat16_rn(g_raw));
  const float u_val = __bfloat162float(__float2bfloat16_rn(u_raw));
  if (p.relu_squared) {
    const float clamped = p.relu2_softcap > 0.0f ? p.relu2_softcap * tanhf(g_val / p.relu2_softcap) : g_val;
    const float pos = clamped < 0.0f ? 0.0f : clamped;
    return __float2bfloat16_rn(pos * pos);
  }
  if (p.situ_activation) {
    const float sig = 1.0f / (1.0f + expf(-g_val));
    const float g_act = (p.situ_beta * tanhf(g_val / p.situ_beta)) * sig;
    const float u_act = (p.situ_linear_beta > 0.0f)
                            ? (p.situ_linear_beta * tanhf(u_val / p.situ_linear_beta))
                            : u_val;
    return __float2bfloat16_rn(g_act * u_act);
  }
  return __float2bfloat16_rn(u_val * (g_val / (1.0f + expf(-g_val))));
}

template <const uint8_t* MoEPackedSlotWeights::* Field>
__device__ __forceinline__ const uint8_t* ResidentWeightSm120(
    const MoEPackedParams& p, const uint8_t* bank, int slot, int64_t expert_bytes) {
  if (p.borrowed_weights != nullptr && slot >= p.native_slots) {
    return p.borrowed_weights[slot - p.native_slots].*Field;
  }
  return bank + static_cast<int64_t>(slot) * expert_bytes;
}

__device__ __forceinline__ uint32_t PipeSm120SmemAddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void PipeSm120MbarInit(uint64_t* bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(PipeSm120SmemAddr(bar)) : "memory");
}

__device__ __forceinline__ void PipeSm120MbarArrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(PipeSm120SmemAddr(bar)) : "memory");
}

__device__ __forceinline__ void PipeSm120MbarWait(uint64_t* bar, uint32_t parity) {
  uint32_t done = 0;
  do {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(done)
        : "r"(PipeSm120SmemAddr(bar)), "r"(parity)
        : "memory");
  } while (done == 0);
}

__device__ __forceinline__ uint64_t PipeSm120L2EvictFirstPolicy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void PipeSm120BulkCopy(
    uint8_t* dst, const uint8_t* src, uint32_t bytes, uint64_t* bar, uint64_t l2_policy) {
  if (l2_policy != 0) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(PipeSm120SmemAddr(dst)), "l"(src), "r"(bytes), "r"(PipeSm120SmemAddr(bar)), "l"(l2_policy)
        : "memory");
    return;
  }
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(PipeSm120SmemAddr(dst)), "l"(src), "r"(bytes), "r"(PipeSm120SmemAddr(bar))
               : "memory");
}

__device__ __forceinline__ void PipeSm120ArmAndCopy(
    uint64_t* bar, uint8_t* dst0, const uint8_t* src0, uint8_t* dst1, const uint8_t* src1,
    uint32_t bytes, uint64_t l2_policy) {
  const uint32_t total = src1 != nullptr ? 2 * bytes : bytes;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(PipeSm120SmemAddr(bar)), "r"(total)
               : "memory");
  PipeSm120BulkCopy(dst0, src0, bytes, bar, l2_policy);
  if (src1 != nullptr) PipeSm120BulkCopy(dst1, src1, bytes, bar, l2_policy);
}

__device__ __forceinline__ void PipeSm120GroupBarrier(int id) {
  asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory");
}

#endif  // __CUDA_ARCH__ >= 1200

// ============================================================================
// 1. Prefill: Four-over-six activation quantizer + SM120a mxf4nvf4 FC1 & FC2
// ============================================================================

// Warp-per-row (8 rows per 256-thread CTA, zero SMEM / zero __syncthreads()) four-over-six activation quantizer.
__global__ __launch_bounds__(256) void MoEPackedQuantizeBf16ToNvfp4Sm120Kernel(
    const __nv_bfloat16* __restrict__ x,
    int num_rows,
    int K,
    uint32_t* __restrict__ q_codes,
    uint32_t* __restrict__ q_scales,
    float* __restrict__ row_outer) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= num_rows) return;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * K;
  const bool aligned = (reinterpret_cast<uintptr_t>(x_row) & 15u) == 0;
  const int num_u4 = K >> 3;

  float local_max = 0.0f;
  for (int i = lane; i < num_u4; i += 32) {
    const uint4 u = aligned ? __ldg(reinterpret_cast<const uint4*>(x_row + (i << 3)))
                            : gguf_cuda::LoadU4Dev(x_row + (i << 3));
    const uint32_t words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[w]));
      local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
  }

  const float amax = WarpReduceMax(local_max);
  const float outer = amax * (1.0f / 1536.0f);
  const float enc = (amax > 0.0f) ? fminf(1536.0f / amax, 3.402823466e38f) : 0.0f;
  if (lane == 0) {
    row_outer[row] = outer;
  }

  const int num_grp16 = K >> 4;
  uint32_t* dst_codes = q_codes + static_cast<int64_t>(row) * (K >> 3);
  uint32_t* dst_scales = q_scales + static_cast<int64_t>(row) * (K >> 6);

  const int num_iters = (num_grp16 + 31) >> 5;
  for (int it = 0; it < num_iters; ++it) {
    const int grp = it * 32 + lane;
    uint32_t sc_byte = 0u;
    if (grp < num_grp16) {
      const __nv_bfloat16* p = x_row + (grp << 4);
      const uint4 u0 = aligned ? __ldg(reinterpret_cast<const uint4*>(p)) : gguf_cuda::LoadU4Dev(p);
      const uint4 u1 = aligned ? __ldg(reinterpret_cast<const uint4*>(p + 8)) : gguf_cuda::LoadU4Dev(p + 8);
      const uint32_t w8[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      float v[16];
      float blk_max = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w8[i]));
        v[2 * i] = f2.x;
        v[2 * i + 1] = f2.y;
        blk_max = fmaxf(blk_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
      }

      uint32_t c_lo = 0u, c_hi = 0u;
      if (blk_max > 0.0f && outer > 0.0f) {
        const uint8_t s6 = EncodeUe4m3Dev(blk_max * enc * (1.0f / 6.0f));
        const uint8_t s4 = EncodeUe4m3Dev(blk_max * enc * (1.0f / 4.0f));
        const float sc6 = DecodeUe4m3Dev(s6) * outer;
        const float inv6 = (sc6 > 0.0f) ? (1.0f / sc6) : 0.0f;
        PackE2m1x16FromFloats(v, inv6, c_lo, c_hi);
        sc_byte = static_cast<uint32_t>(s6);

        if (s4 != s6 && s4 > 0u) {
          const float sc4 = DecodeUe4m3Dev(s4) * outer;
          const float inv4 = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;
          uint32_t c4_lo = 0u, c4_hi = 0u;
          PackE2m1x16FromFloats(v, inv4, c4_lo, c4_hi);
          const float err6 = EvalE2m1x8L1Error(c_lo, v, sc6) + EvalE2m1x8L1Error(c_hi, v + 8, sc6);
          const float err4 = EvalE2m1x8L1Error(c4_lo, v, sc4) + EvalE2m1x8L1Error(c4_hi, v + 8, sc4);
          if (err4 < err6) {
            c_lo = c4_lo;
            c_hi = c4_hi;
            sc_byte = static_cast<uint32_t>(s4);
          }
        }
      }
      dst_codes[grp * 2 + 0] = c_lo;
      dst_codes[grp * 2 + 1] = c_hi;
    }

    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, sc_byte, (lane & ~3) + 0);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, sc_byte, (lane & ~3) + 1);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, sc_byte, (lane & ~3) + 2);
    const uint32_t b3 = __shfl_sync(0xFFFFFFFFu, sc_byte, (lane & ~3) + 3);
    if ((lane & 3) == 0 && grp < num_grp16) {
      dst_scales[grp >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
  }
#else
  (void)x;
  (void)num_rows;
  (void)K;
  (void)q_codes;
  (void)q_scales;
  (void)row_outer;
#endif
}

// Native SM120a mxf4nvf4 m16n8k64 FC1 + Activation (zero-spill 1x A-tile/warp = 64 inter ch/CTA,
// kChunkK=512 (256 for 128-route tiles), shuffle weight-load halving, specialized full-tile inner loop).
template <int kMaxSubTiles>
__global__ __launch_bounds__(256, (kMaxSubTiles > 8) ? 2 : 3) void MoEPackedFc1SwiGLUMxf4Sm120Kernel(
    const uint32_t* __restrict__ q_codes,
    const uint32_t* __restrict__ q_scales,
    const float* __restrict__ row_outer,
    const uint8_t* __restrict__ gate_weights,
    const uint8_t* __restrict__ up_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc1_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  // Group 4 consecutive expert tiles per channel-block so multi-tile experts share weight strips in L2 across SMs.
  int ch_blk = static_cast<int>(blockIdx.x);
  int tile_idx = static_cast<int>(blockIdx.y);
  if ((gridDim.y & 3u) == 0u && gridDim.y >= 16u) {
    const uint32_t cta_lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t span = gridDim.x * 4u;
    const uint32_t tgrp = cta_lin / span;
    const uint32_t rem = cta_lin - tgrp * span;
    ch_blk = static_cast<int>(rem >> 2);
    tile_idx = static_cast<int>((tgrp << 2) + (rem & 3u));
  }
  if (tile_idx >= __ldg(d_num_tiles)) return;

  constexpr int kWarps = 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kMaxRoutes = kMaxSubTiles * 8;
  constexpr int kChunkK = (kMaxSubTiles > 8) ? 256 : 512;
  constexpr int kChunkCodeWords = kChunkK / 8;          // 32 or 64 uint32_t per route
  constexpr int kRowStrideWords = kChunkCodeWords + 4;  // 36 or 68 uint32_t (bank-conflict-free)
  constexpr int kChunkScaleWords = kChunkK / 64;        // 4 or 8 uint32_t per route

  union SharedBuf {
    struct {
      uint32_t codes[kMaxRoutes * kRowStrideWords];
      uint32_t scales[kMaxRoutes * kChunkScaleWords];
    } stage;
    __nv_bfloat16 ep_out[kMaxRoutes * 64];
  };
  __shared__ SharedBuf smem;
  __shared__ int s_routes[kMaxRoutes];
  __shared__ int s_token_rows[kMaxRoutes];
  __shared__ float s_outer[kMaxRoutes];

  const MoEPackedTile tile = tiles[tile_idx];
  const int count = tile.count;
  const int expert = tile.expert;
  const int num_subtiles = (count + 7) >> 3;
  const int padded_routes = num_subtiles * 8;
  const bool full_tile = (num_subtiles == kMaxSubTiles);

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kMaxRoutes) {
    if (tid < count) {
      const int r = __ldg(&sorted_routes[tile.start_route + tid]);
      const int tok = r / p.k;
      s_routes[tid] = r;
      s_token_rows[tid] = tok;
      s_outer[tid] = __ldg(&row_outer[tok]);
    } else {
      s_routes[tid] = 0;
      s_token_rows[tid] = 0;
      s_outer[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int ch_base = ch_blk * 64;
  const int j_out = ch_base + warp * 8 + g;
  const bool valid_row = (j_out < p.inter_size);

  const int64_t gate_stride = p.gate_exp_stride_bytes > 0
                                  ? p.gate_exp_stride_bytes
                                  : static_cast<int64_t>(p.inter_size) * p.gate_row_bytes;
  const int64_t up_stride = p.up_exp_stride_bytes > 0
                                ? p.up_exp_stride_bytes
                                : static_cast<int64_t>(p.inter_size) * p.up_row_bytes;
  const uint8_t* exp_gate_base = ResidentWeightSm120<&MoEPackedSlotWeights::gate>(p, gate_weights, expert, gate_stride);
  const uint8_t* exp_up_base = ResidentWeightSm120<&MoEPackedSlotWeights::up>(p, up_weights, expert, up_stride);
  const int64_t row_off = static_cast<int64_t>(valid_row ? j_out : 0);
  const uint8_t* gate_row_ptr = exp_gate_base + row_off * p.gate_row_bytes;
  const uint8_t* up_row_ptr = exp_up_base + row_off * p.up_row_bytes;

  float acc[kMaxSubTiles][4];
#pragma unroll
  for (int st = 0; st < kMaxSubTiles; ++st) {
    acc[st][0] = 0.0f;
    acc[st][1] = 0.0f;
    acc[st][2] = 0.0f;
    acc[st][3] = 0.0f;
  }

  const int k_words_per_row = p.hidden_size >> 3;
  const int k_scales_per_row = p.hidden_size >> 6;

  for (int k_base = 0; k_base < p.hidden_size; k_base += kChunkK) {
    const int rem_k = p.hidden_size - k_base;
    const int actual_chunk_k = rem_k < kChunkK ? rem_k : kChunkK;
    const int actual_k64 = actual_chunk_k >> 6;
    const int actual_u4 = actual_chunk_k >> 5;
    const int total_u4 = padded_routes * actual_u4;
    const int base_word = k_base >> 3;
    const int base_sc = k_base >> 6;

    for (int idx = tid; idx < total_u4; idx += kThreads) {
      const int m = (actual_u4 == 16) ? (idx >> 4) : ((actual_u4 == 8) ? (idx >> 3) : (idx / actual_u4));
      const int u4_col = (actual_u4 == 16) ? (idx & 15) : ((actual_u4 == 8) ? (idx & 7) : (idx - m * actual_u4));
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (m < count) {
        const int tok = s_token_rows[m];
        val = __ldg(reinterpret_cast<const uint4*>(
            q_codes + static_cast<int64_t>(tok) * k_words_per_row + base_word + (u4_col << 2)));
      }
      *reinterpret_cast<uint4*>(smem.stage.codes + m * kRowStrideWords + (u4_col << 2)) = val;
    }

    const int total_sc = padded_routes * actual_k64;
    for (int idx = tid; idx < total_sc; idx += kThreads) {
      const int m = (actual_k64 == 8) ? (idx >> 3) : ((actual_k64 == 4) ? (idx >> 2) : (idx / actual_k64));
      const int s_col = (actual_k64 == 8) ? (idx & 7) : ((actual_k64 == 4) ? (idx & 3) : (idx - m * actual_k64));
      uint32_t sval = 0u;
      if (m < count) {
        const int tok = s_token_rows[m];
        sval = __ldg(q_scales + static_cast<int64_t>(tok) * k_scales_per_row + base_sc + s_col);
      }
      smem.stage.scales[m * kChunkScaleWords + s_col] = sval;
    }
    __syncthreads();

    if (valid_row && actual_k64 > 0) {
      uint32_t cur_gq0, cur_gq1, cur_uq0, cur_uq1, cur_sfa_raw;
      {
        const int64_t blk_off0 = static_cast<int64_t>(base_sc) * 36;
        const auto* gp0 = reinterpret_cast<const uint32_t*>(gate_row_ptr + blk_off0);
        const auto* up0 = reinterpret_cast<const uint32_t*>(up_row_ptr + blk_off0);
        cur_sfa_raw = (t < 2) ? ((t == 0) ? __ldg(gp0) : __ldg(up0)) : 0u;
        PrefetchNvfp4Row64(gp0, t, cur_gq0, cur_gq1);
        PrefetchNvfp4Row64(up0, t, cur_uq0, cur_uq1);
      }
      for (int k64 = 0; k64 < actual_k64; ++k64) {
        uint32_t nxt_gq0 = 0u, nxt_gq1 = 0u, nxt_uq0 = 0u, nxt_uq1 = 0u, nxt_sfa_raw = 0u;
        if (k64 + 1 < actual_k64) {
          const int64_t blk_off_n = static_cast<int64_t>(base_sc + k64 + 1) * 36;
          const auto* gpn = reinterpret_cast<const uint32_t*>(gate_row_ptr + blk_off_n);
          const auto* upn = reinterpret_cast<const uint32_t*>(up_row_ptr + blk_off_n);
          nxt_sfa_raw = (t < 2) ? ((t == 0) ? __ldg(gpn) : __ldg(upn)) : 0u;
          PrefetchNvfp4Row64(gpn, t, nxt_gq0, nxt_gq1);
          PrefetchNvfp4Row64(upn, t, nxt_uq0, nxt_uq1);
        }
        const uint32_t sfa = (t < 2) ? SanitizeUe4m3x4(cur_sfa_raw) : 0u;
        uint32_t a0, a2, a1, a3;
        RepackPrefetchedNvfp4Row64(t, cur_gq0, cur_gq1, a0, a2);
        RepackPrefetchedNvfp4Row64(t, cur_uq0, cur_uq1, a1, a3);

        const int code_col0 = k64 * 8 + t;
        const int code_col1 = k64 * 8 + 4 + t;
        if (full_tile) {
#pragma unroll
          for (int st = 0; st < kMaxSubTiles; ++st) {
            const int route_row = st * 8 + g;
            const uint32_t b0 = smem.stage.codes[route_row * kRowStrideWords + code_col0];
            const uint32_t b1 = smem.stage.codes[route_row * kRowStrideWords + code_col1];
            const uint32_t sfb = (t == 0) ? smem.stage.scales[route_row * kChunkScaleWords + k64] : 0u;
            MmaMxf4Nvf4(acc[st], a0, a1, a2, a3, b0, b1, sfa, sfb);
          }
        } else {
#pragma unroll
          for (int st = 0; st < kMaxSubTiles; ++st) {
            if (st < num_subtiles) {
              const int route_row = st * 8 + g;
              const uint32_t b0 = smem.stage.codes[route_row * kRowStrideWords + code_col0];
              const uint32_t b1 = smem.stage.codes[route_row * kRowStrideWords + code_col1];
              const uint32_t sfb = (t == 0) ? smem.stage.scales[route_row * kChunkScaleWords + k64] : 0u;
              MmaMxf4Nvf4(acc[st], a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
          }
        }
        cur_gq0 = nxt_gq0;
        cur_gq1 = nxt_gq1;
        cur_uq0 = nxt_uq0;
        cur_uq1 = nxt_uq1;
        cur_sfa_raw = nxt_sfa_raw;
      }
    }
    __syncthreads();
  }

  if (ch_base + 64 <= p.inter_size && ((reinterpret_cast<uintptr_t>(fc1_out) & 15u) == 0) &&
      ((p.inter_size & 7) == 0)) {
#pragma unroll
    for (int st = 0; st < kMaxSubTiles; ++st) {
      if (st < num_subtiles) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = st * 8 + 2 * t + h;
          if (m < count) {
            const float outer = s_outer[m];
            smem.ep_out[m * 64 + warp * 8 + g] =
                EvalFc1ActSm120(acc[st][h] * outer, acc[st][2 + h] * outer, expert, p);
          }
        }
      }
    }
    __syncthreads();
    const uint4* s_out_u4 = reinterpret_cast<const uint4*>(smem.ep_out);
    const int total_out_u4 = count * 8;
    for (int idx = tid; idx < total_out_u4; idx += kThreads) {
      const int m = idx >> 3;
      const int c_u4 = idx & 7;
      const int route = s_routes[m];
      reinterpret_cast<uint4*>(fc1_out + static_cast<int64_t>(route) * p.inter_size + ch_base)[c_u4] = s_out_u4[idx];
    }
    return;
  }

  if (valid_row) {
#pragma unroll
    for (int st = 0; st < kMaxSubTiles; ++st) {
      if (st < num_subtiles) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = st * 8 + 2 * t + h;
          if (m < count) {
            const float outer = s_outer[m];
            const int route = s_routes[m];
            fc1_out[static_cast<int64_t>(route) * p.inter_size + j_out] =
                EvalFc1ActSm120(acc[st][h] * outer, acc[st][2 + h] * outer, expert, p);
          }
        }
      }
    }
  }
#else
  (void)q_codes;
  (void)q_scales;
  (void)row_outer;
  (void)gate_weights;
  (void)up_weights;
  (void)sorted_routes;
  (void)tiles;
  (void)d_num_tiles;
  (void)p;
  (void)fc1_out;
#endif
}

template <int kMaxSubTiles>
__global__ __launch_bounds__(256, (kMaxSubTiles > 8) ? 2 : 3) void MoEPackedFc2Mxf4Sm120Kernel(
    const uint32_t* __restrict__ q_codes,
    const uint32_t* __restrict__ q_scales,
    const float* __restrict__ row_outer,
    const uint8_t* __restrict__ down_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc2_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  int ch_blk = static_cast<int>(blockIdx.x);
  int tile_idx = static_cast<int>(blockIdx.y);
  if ((gridDim.y & 3u) == 0u && gridDim.y >= 16u) {
    const uint32_t cta_lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t span = gridDim.x * 4u;
    const uint32_t tgrp = cta_lin / span;
    const uint32_t rem = cta_lin - tgrp * span;
    ch_blk = static_cast<int>(rem >> 2);
    tile_idx = static_cast<int>((tgrp << 2) + (rem & 3u));
  }
  if (tile_idx >= __ldg(d_num_tiles)) return;

  constexpr int kWarps = 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kMaxRoutes = kMaxSubTiles * 8;
  constexpr int kChunkK = (kMaxSubTiles > 8) ? 256 : 512;
  constexpr int kChunkCodeWords = kChunkK / 8;
  constexpr int kRowStrideWords = kChunkCodeWords + 4;
  constexpr int kChunkScaleWords = kChunkK / 64;

  union SharedBuf {
    struct {
      uint32_t codes[kMaxRoutes * kRowStrideWords];
      uint32_t scales[kMaxRoutes * kChunkScaleWords];
    } stage;
    __nv_bfloat16 ep_out[kMaxRoutes * 128];
  };
  __shared__ SharedBuf smem;
  __shared__ int s_routes[kMaxRoutes];
  __shared__ float s_outer[kMaxRoutes];

  const MoEPackedTile tile = tiles[tile_idx];
  const int count = tile.count;
  const int expert = tile.expert;
  const int num_subtiles = (count + 7) >> 3;
  const int padded_routes = num_subtiles * 8;
  const bool full_tile = (num_subtiles == kMaxSubTiles);

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kMaxRoutes) {
    if (tid < count) {
      const int r = __ldg(&sorted_routes[tile.start_route + tid]);
      s_routes[tid] = r;
      s_outer[tid] = __ldg(&row_outer[r]);
    } else {
      s_routes[tid] = 0;
      s_outer[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int ch_base = ch_blk * 128;
  const int out_lo = ch_base + warp * 16 + g;
  const int out_hi = out_lo + 8;
  const bool valid_lo = (out_lo < p.hidden_size);
  const bool valid_hi = (out_hi < p.hidden_size);

  const uint8_t* exp_down_base = ResidentWeightSm120<&MoEPackedSlotWeights::down>(
      p, down_weights, expert, static_cast<int64_t>(p.hidden_size) * p.down_row_bytes);
  const uint8_t* lo_row_ptr = exp_down_base + static_cast<int64_t>(valid_lo ? out_lo : 0) * p.down_row_bytes;
  const uint8_t* hi_row_ptr = exp_down_base + static_cast<int64_t>(valid_hi ? out_hi : 0) * p.down_row_bytes;

  float acc[kMaxSubTiles][4];
#pragma unroll
  for (int st = 0; st < kMaxSubTiles; ++st) {
    acc[st][0] = 0.0f;
    acc[st][1] = 0.0f;
    acc[st][2] = 0.0f;
    acc[st][3] = 0.0f;
  }

  const int k_words_per_row = p.inter_size >> 3;
  const int k_scales_per_row = p.inter_size >> 6;

  for (int k_base = 0; k_base < p.inter_size; k_base += kChunkK) {
    const int rem_k = p.inter_size - k_base;
    const int actual_chunk_k = rem_k < kChunkK ? rem_k : kChunkK;
    const int actual_k64 = actual_chunk_k >> 6;
    const int actual_u4 = actual_chunk_k >> 5;
    const int total_u4 = padded_routes * actual_u4;
    const int base_word = k_base >> 3;
    const int base_sc = k_base >> 6;

    for (int idx = tid; idx < total_u4; idx += kThreads) {
      const int m = (actual_u4 == 16) ? (idx >> 4) : ((actual_u4 == 8) ? (idx >> 3) : ((actual_u4 == 4) ? (idx >> 2) : (idx / actual_u4)));
      const int u4_col = (actual_u4 == 16) ? (idx & 15) : ((actual_u4 == 8) ? (idx & 7) : ((actual_u4 == 4) ? (idx & 3) : (idx - m * actual_u4)));
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (m < count) {
        const int r = s_routes[m];
        val = __ldg(reinterpret_cast<const uint4*>(
            q_codes + static_cast<int64_t>(r) * k_words_per_row + base_word + (u4_col << 2)));
      }
      *reinterpret_cast<uint4*>(smem.stage.codes + m * kRowStrideWords + (u4_col << 2)) = val;
    }

    const int total_sc = padded_routes * actual_k64;
    for (int idx = tid; idx < total_sc; idx += kThreads) {
      const int m = (actual_k64 == 8) ? (idx >> 3) : ((actual_k64 == 4) ? (idx >> 2) : ((actual_k64 == 2) ? (idx >> 1) : (idx / actual_k64)));
      const int s_col = (actual_k64 == 8) ? (idx & 7) : ((actual_k64 == 4) ? (idx & 3) : ((actual_k64 == 2) ? (idx & 1) : (idx - m * actual_k64)));
      uint32_t sval = 0u;
      if (m < count) {
        const int r = s_routes[m];
        sval = __ldg(q_scales + static_cast<int64_t>(r) * k_scales_per_row + base_sc + s_col);
      }
      smem.stage.scales[m * kChunkScaleWords + s_col] = sval;
    }
    __syncthreads();

    if (valid_lo && actual_k64 > 0) {
      uint32_t cur_lq0, cur_lq1, cur_hq0 = 0u, cur_hq1 = 0u, cur_sfa_raw;
      {
        const int64_t blk_off0 = static_cast<int64_t>(base_sc) * 36;
        const auto* d0 = reinterpret_cast<const uint32_t*>(lo_row_ptr + blk_off0);
        const auto* d1 = reinterpret_cast<const uint32_t*>(hi_row_ptr + blk_off0);
        cur_sfa_raw = (t < 2) ? ((t == 0) ? __ldg(d0) : (valid_hi ? __ldg(d1) : 0u)) : 0u;
        PrefetchNvfp4Row64(d0, t, cur_lq0, cur_lq1);
        if (valid_hi) PrefetchNvfp4Row64(d1, t, cur_hq0, cur_hq1);
      }
      for (int k64 = 0; k64 < actual_k64; ++k64) {
        uint32_t nxt_lq0 = 0u, nxt_lq1 = 0u, nxt_hq0 = 0u, nxt_hq1 = 0u, nxt_sfa_raw = 0u;
        if (k64 + 1 < actual_k64) {
          const int64_t blk_off_n = static_cast<int64_t>(base_sc + k64 + 1) * 36;
          const auto* d0n = reinterpret_cast<const uint32_t*>(lo_row_ptr + blk_off_n);
          const auto* d1n = reinterpret_cast<const uint32_t*>(hi_row_ptr + blk_off_n);
          nxt_sfa_raw = (t < 2) ? ((t == 0) ? __ldg(d0n) : (valid_hi ? __ldg(d1n) : 0u)) : 0u;
          PrefetchNvfp4Row64(d0n, t, nxt_lq0, nxt_lq1);
          if (valid_hi) PrefetchNvfp4Row64(d1n, t, nxt_hq0, nxt_hq1);
        }
        const uint32_t sfa = (t < 2) ? SanitizeUe4m3x4(cur_sfa_raw) : 0u;
        uint32_t a0, a2, a1 = 0u, a3 = 0u;
        RepackPrefetchedNvfp4Row64(t, cur_lq0, cur_lq1, a0, a2);
        if (valid_hi) RepackPrefetchedNvfp4Row64(t, cur_hq0, cur_hq1, a1, a3);

        const int code_col0 = k64 * 8 + t;
        const int code_col1 = k64 * 8 + 4 + t;
        if (full_tile) {
#pragma unroll
          for (int st = 0; st < kMaxSubTiles; ++st) {
            const int route_row = st * 8 + g;
            const uint32_t b0 = smem.stage.codes[route_row * kRowStrideWords + code_col0];
            const uint32_t b1 = smem.stage.codes[route_row * kRowStrideWords + code_col1];
            const uint32_t sfb = (t == 0) ? smem.stage.scales[route_row * kChunkScaleWords + k64] : 0u;
            MmaMxf4Nvf4(acc[st], a0, a1, a2, a3, b0, b1, sfa, sfb);
          }
        } else {
#pragma unroll
          for (int st = 0; st < kMaxSubTiles; ++st) {
            if (st < num_subtiles) {
              const int route_row = st * 8 + g;
              const uint32_t b0 = smem.stage.codes[route_row * kRowStrideWords + code_col0];
              const uint32_t b1 = smem.stage.codes[route_row * kRowStrideWords + code_col1];
              const uint32_t sfb = (t == 0) ? smem.stage.scales[route_row * kChunkScaleWords + k64] : 0u;
              MmaMxf4Nvf4(acc[st], a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
          }
        }
        cur_lq0 = nxt_lq0;
        cur_lq1 = nxt_lq1;
        cur_hq0 = nxt_hq0;
        cur_hq1 = nxt_hq1;
        cur_sfa_raw = nxt_sfa_raw;
      }
    }
    __syncthreads();
  }

  const float down_sc = (p.down_scales != nullptr) ? __ldg(p.down_scales + expert) : 1.0f;

  if (ch_base + 128 <= p.hidden_size && ((reinterpret_cast<uintptr_t>(fc2_out) & 15u) == 0) &&
      ((p.hidden_size & 7) == 0)) {
#pragma unroll
    for (int st = 0; st < kMaxSubTiles; ++st) {
      if (st < num_subtiles) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = st * 8 + 2 * t + h;
          if (m < count) {
            const float sc = s_outer[m] * down_sc;
            smem.ep_out[m * 128 + warp * 16 + g] = __float2bfloat16_rn(acc[st][h] * sc);
            smem.ep_out[m * 128 + warp * 16 + g + 8] = __float2bfloat16_rn(acc[st][2 + h] * sc);
          }
        }
      }
    }
    __syncthreads();
    const uint4* s_out_u4 = reinterpret_cast<const uint4*>(smem.ep_out);
    const int total_out_u4 = count * 16;
    for (int idx = tid; idx < total_out_u4; idx += kThreads) {
      const int m = idx >> 4;
      const int c_u4 = idx & 15;
      const int route = s_routes[m];
      reinterpret_cast<uint4*>(fc2_out + static_cast<int64_t>(route) * p.hidden_size + ch_base)[c_u4] = s_out_u4[idx];
    }
    return;
  }

  if (valid_lo) {
#pragma unroll
    for (int st = 0; st < kMaxSubTiles; ++st) {
      if (st < num_subtiles) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int m = st * 8 + 2 * t + h;
          if (m < count) {
            const float sc = s_outer[m] * down_sc;
            const int route = s_routes[m];
            fc2_out[static_cast<int64_t>(route) * p.hidden_size + out_lo] = __float2bfloat16_rn(acc[st][h] * sc);
            if (valid_hi) {
              fc2_out[static_cast<int64_t>(route) * p.hidden_size + out_hi] =
                  __float2bfloat16_rn(acc[st][2 + h] * sc);
            }
          }
        }
      }
    }
  }
#else
  (void)q_codes;
  (void)q_scales;
  (void)row_outer;
  (void)down_weights;
  (void)sorted_routes;
  (void)tiles;
  (void)d_num_tiles;
  (void)p;
  (void)fc2_out;
#endif
}

// ============================================================================
// 2. Decode: Persistent TMA-Pipelined NVFP4 FC1 & FC2 (SM120a + PDL + evict_first)
// ============================================================================

constexpr int kPipeSm120Groups = 4;
constexpr int kPipeSm120Threads = 128 * kPipeSm120Groups + 32;  // 544
constexpr int kPipeSm120Depth = 2;
constexpr int kPipeSm120RedBytes = 4 * 16 * 8 * static_cast<int>(sizeof(float));
constexpr int kPipeSm120Fc1Bufs = 4;
constexpr int kPipeSm120Fc2Bufs = 8;

struct PipeSm120Layout {
  int stage_stride;
  int red_offset;
  int bar_offset;
  int issued_offset;
  int total;
};

__host__ __device__ inline PipeSm120Layout ComputePipeSm120Layout(int stage_bytes, int bufs) {
  PipeSm120Layout l{};
  l.stage_stride = (stage_bytes + 127) & ~127;
  l.red_offset = bufs * l.stage_stride;
  l.bar_offset = l.red_offset + kPipeSm120Groups * kPipeSm120RedBytes;
  l.issued_offset = l.bar_offset + 2 * bufs * static_cast<int>(sizeof(uint64_t));
  l.total = l.issued_offset + bufs * static_cast<int>(sizeof(int));
  return l;
}

template <int kBufs = kPipeSm120Fc1Bufs>
__global__ __launch_bounds__(kPipeSm120Threads, 1) void MoEPackedFc1PipeNvfp4Sm120Kernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ gate_weights,
    const uint8_t* __restrict__ up_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc1_out,
    bool evict_first) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr int kDepth = (kBufs >= 4) ? kPipeSm120Depth : 1;
  constexpr int KW = 4;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int row_bytes = static_cast<int>(p.gate_row_bytes);
  const int half_bytes = 8 * row_bytes;
  const PipeSm120Layout layout = ComputePipeSm120Layout(2 * half_bytes, kBufs);
  extern __shared__ __align__(128) uint8_t pipe_smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(pipe_smem + layout.bar_offset);
  uint64_t* empty = full + kBufs;
  volatile int* s_issued = reinterpret_cast<volatile int*>(pipe_smem + layout.issued_offset);

  const int tid = static_cast<int>(threadIdx.x);
  const int cpt = p.inter_size >> 3;
  const int items = __ldg(d_num_tiles) * cpt;
  const int first = static_cast<int>(blockIdx.x);
  const int stride = static_cast<int>(gridDim.x);
  const int local_items = items > first ? (items - 1 - first) / stride + 1 : 0;
  if (local_items == 0) return;

  const int64_t gate_stride = p.gate_exp_stride_bytes > 0
                                  ? p.gate_exp_stride_bytes
                                  : static_cast<int64_t>(p.inter_size) * row_bytes;
  const int64_t up_stride = p.up_exp_stride_bytes > 0
                                ? p.up_exp_stride_bytes
                                : static_cast<int64_t>(p.inter_size) * row_bytes;
  constexpr int kProducer = 128 * kPipeSm120Groups;
  const uint64_t l2_policy = evict_first ? PipeSm120L2EvictFirstPolicy() : 0;

  if (tid == kProducer) {
#pragma unroll
    for (int b = 0; b < kBufs; ++b) {
      PipeSm120MbarInit(&full[b]);
      PipeSm120MbarInit(&empty[b]);
      s_issued[b] = 0;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (tid >= kProducer) {
    if (tid == kProducer) {
      for (int j = 0; j < local_items; ++j) {
        const int buf = j % kBufs;
        const int fill = j / kBufs;
        if (fill > 0) PipeSm120MbarWait(&empty[buf], static_cast<uint32_t>(fill - 1) & 1u);
        if (j >= kDepth) {
          const int prev = j - kDepth;
          PipeSm120MbarWait(&full[prev % kBufs], static_cast<uint32_t>(prev / kBufs) & 1u);
        }
        const int item = first + j * stride;
        const int tile_idx = item / cpt;
        const int cb = item - tile_idx * cpt;
        const int expert = __ldg(&tiles[tile_idx].expert);
        const int64_t off = static_cast<int64_t>(cb) * half_bytes;
        uint8_t* dst = pipe_smem + buf * layout.stage_stride;
        PipeSm120ArmAndCopy(
            &full[buf], dst,
            ResidentWeightSm120<&MoEPackedSlotWeights::gate>(p, gate_weights, expert, gate_stride) + off,
            dst + half_bytes,
            ResidentWeightSm120<&MoEPackedSlotWeights::up>(p, up_weights, expert, up_stride) + off,
            static_cast<uint32_t>(half_bytes), l2_policy);
        s_issued[buf] = fill + 1;
      }
    }
    return;
  }

  const int group = tid >> 7;
  const int warp = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const bool leader = (tid & 127) == 0;
  const int num_pairs = p.hidden_size >> 6;
  float (*s_red)[16][8] =
      reinterpret_cast<float (*)[16][8]>(pipe_smem + layout.red_offset + group * kPipeSm120RedBytes);

  for (int j = group; j < local_items; j += kPipeSm120Groups) {
    const int item = first + j * stride;
    const int buf = j % kBufs;
    const int fill = j / kBufs;
    const int tile_idx = item / cpt;
    const int ch_base = (item - tile_idx * cpt) * 8;
    const MoEPackedTile tile = tiles[tile_idx];
    const bool x_valid = g < tile.count;
    const int x_route = x_valid ? __ldg(&sorted_routes[tile.start_route + g]) : 0;
    const __nv_bfloat16* x_row = input + static_cast<int64_t>(x_route / p.k) * p.hidden_size;
    const uint8_t* stage_gate = pipe_smem + buf * layout.stage_stride + g * row_bytes;
    const uint8_t* stage_up = stage_gate + half_bytes;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    while (s_issued[buf] <= fill) {
    }
    PipeSm120MbarWait(&full[buf], static_cast<uint32_t>(fill) & 1u);
    for (int pair_idx = warp; pair_idx < num_pairs; pair_idx += KW) {
      const uint4 b0 = x_valid ? __ldg(reinterpret_cast<const uint4*>(x_row + pair_idx * 64 + t * 8))
                               : make_uint4(0u, 0u, 0u, 0u);
      const uint4 b1 = x_valid ? __ldg(reinterpret_cast<const uint4*>(x_row + pair_idx * 64 + 32 + t * 8))
                               : make_uint4(0u, 0u, 0u, 0u);
      uint4 e0, e1, o0, o1;
      DecodeNvfp4Pair64SmemSm120(stage_gate + pair_idx * 36, t, e0, e1);
      DecodeNvfp4Pair64SmemSm120(stage_up + pair_idx * 36, t, o0, o1);
      gguf_cuda::MmaBf16(acc, e0.x, o0.x, e0.y, o0.y, b0.x, b0.y);
      gguf_cuda::MmaBf16(acc, e0.z, o0.z, e0.w, o0.w, b0.z, b0.w);
      gguf_cuda::MmaBf16(acc, e1.x, o1.x, e1.y, o1.y, b1.x, b1.y);
      gguf_cuda::MmaBf16(acc, e1.z, o1.z, e1.w, o1.w, b1.z, b1.w);
    }
    s_red[warp][g][2 * t + 0] = acc[0];
    s_red[warp][g][2 * t + 1] = acc[1];
    s_red[warp][g + 8][2 * t + 0] = acc[2];
    s_red[warp][g + 8][2 * t + 1] = acc[3];
    PipeSm120GroupBarrier(group + 1);
    if (leader) PipeSm120MbarArrive(&empty[buf]);
    const int gtid = tid & 127;
    const int col = gtid >> 3;
    const int ch = gtid & 7;
    if (gtid < 64 && col < tile.count && ch_base + ch < p.inter_size) {
      float g_raw = 0.0f;
      float u_raw = 0.0f;
#pragma unroll
      for (int w = 0; w < KW; ++w) {
        g_raw += s_red[w][ch][col];
        u_raw += s_red[w][ch + 8][col];
      }
      const int route = __ldg(&sorted_routes[tile.start_route + col]);
      fc1_out[static_cast<int64_t>(route) * p.inter_size + ch_base + ch] =
          EvalFc1ActSm120(g_raw, u_raw, tile.expert, p);
    }
    PipeSm120GroupBarrier(group + 1);
  }
#else
  (void)input;
  (void)gate_weights;
  (void)up_weights;
  (void)sorted_routes;
  (void)tiles;
  (void)d_num_tiles;
  (void)p;
  (void)fc1_out;
  (void)evict_first;
#endif
}

template <int kBufs = kPipeSm120Fc2Bufs>
__global__ __launch_bounds__(kPipeSm120Threads, 1) void MoEPackedFc2PipeNvfp4Sm120Kernel(
    const __nv_bfloat16* __restrict__ fc1_out,
    const uint8_t* __restrict__ down_weights,
    const int* __restrict__ sorted_routes,
    const MoEPackedTile* __restrict__ tiles,
    const int* __restrict__ d_num_tiles,
    MoEPackedParams p,
    __nv_bfloat16* __restrict__ fc2_out,
    bool evict_first) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr int kDepth = (kBufs >= 4) ? kPipeSm120Depth : 1;
  constexpr int KW = 4;
  const int row_bytes = static_cast<int>(p.down_row_bytes);
  const int stage_bytes = 16 * row_bytes;
  const PipeSm120Layout layout = ComputePipeSm120Layout(stage_bytes, kBufs);
  extern __shared__ __align__(128) uint8_t pipe_smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(pipe_smem + layout.bar_offset);
  uint64_t* empty = full + kBufs;
  volatile int* s_issued = reinterpret_cast<volatile int*>(pipe_smem + layout.issued_offset);

  const int tid = static_cast<int>(threadIdx.x);
  const int cpt = p.hidden_size >> 4;
  const int items = __ldg(d_num_tiles) * cpt;
  const int first = static_cast<int>(blockIdx.x);
  const int stride = static_cast<int>(gridDim.x);
  const int local_items = items > first ? (items - 1 - first) / stride + 1 : 0;
  if (local_items == 0) return;

  const int64_t expert_bytes = static_cast<int64_t>(p.hidden_size) * row_bytes;
  constexpr int kProducer = 128 * kPipeSm120Groups;

  if (tid == kProducer) {
#pragma unroll
    for (int b = 0; b < kBufs; ++b) {
      PipeSm120MbarInit(&full[b]);
      PipeSm120MbarInit(&empty[b]);
      s_issued[b] = 0;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (tid >= kProducer) {
    if (tid == kProducer) {
      const uint64_t l2_policy = evict_first ? PipeSm120L2EvictFirstPolicy() : 0;
      for (int j = 0; j < local_items; ++j) {
        const int buf = j % kBufs;
        const int fill = j / kBufs;
        if (fill > 0) PipeSm120MbarWait(&empty[buf], static_cast<uint32_t>(fill - 1) & 1u);
        if (j >= kDepth) {
          const int prev = j - kDepth;
          PipeSm120MbarWait(&full[prev % kBufs], static_cast<uint32_t>(prev / kBufs) & 1u);
        }
        const int item = first + j * stride;
        const int tile_idx = item / cpt;
        const int cb = item - tile_idx * cpt;
        const int expert = __ldg(&tiles[tile_idx].expert);
        PipeSm120ArmAndCopy(
            &full[buf], pipe_smem + buf * layout.stage_stride,
            ResidentWeightSm120<&MoEPackedSlotWeights::down>(p, down_weights, expert, expert_bytes) +
                static_cast<int64_t>(cb) * stage_bytes,
            nullptr, nullptr, static_cast<uint32_t>(stage_bytes), l2_policy);
        s_issued[buf] = fill + 1;
      }
    }
    return;
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int group = tid >> 7;
  const int warp = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const bool leader = (tid & 127) == 0;
  const int num_sb32 = p.inter_size >> 5;
  float (*s_red)[16][8] =
      reinterpret_cast<float (*)[16][8]>(pipe_smem + layout.red_offset + group * kPipeSm120RedBytes);

  for (int j = group; j < local_items; j += kPipeSm120Groups) {
    const int item = first + j * stride;
    const int buf = j % kBufs;
    const int fill = j / kBufs;
    const int tile_idx = item / cpt;
    const int ch_base = (item - tile_idx * cpt) * 16;
    const MoEPackedTile tile = tiles[tile_idx];
    const bool route_valid = g < tile.count;
    const int my_route = route_valid ? __ldg(&sorted_routes[tile.start_route + g]) : 0;
    const __nv_bfloat16* fc1_row = fc1_out + static_cast<int64_t>(my_route) * p.inter_size;
    const uint8_t* lo_row = pipe_smem + buf * layout.stage_stride + 2 * g * row_bytes;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    while (s_issued[buf] <= fill) {
    }
    PipeSm120MbarWait(&full[buf], static_cast<uint32_t>(fill) & 1u);
    for (int sb32 = warp; sb32 < num_sb32; sb32 += KW) {
      const int pair_idx = sb32 >> 1;
      const int sub32 = sb32 & 1;
      const uint4 b_vec = route_valid ? __ldg(reinterpret_cast<const uint4*>(fc1_row + sb32 * 32 + t * 8))
                                      : make_uint4(0u, 0u, 0u, 0u);
      const uint4 e_vec = DecodeNvfp4Sub32SmemSm120(lo_row + pair_idx * 36, sub32, t);
      const uint4 o_vec = DecodeNvfp4Sub32SmemSm120(lo_row + row_bytes + pair_idx * 36, sub32, t);
      gguf_cuda::MmaBf16(acc, e_vec.x, o_vec.x, e_vec.y, o_vec.y, b_vec.x, b_vec.y);
      gguf_cuda::MmaBf16(acc, e_vec.z, o_vec.z, e_vec.w, o_vec.w, b_vec.z, b_vec.w);
    }
    s_red[warp][2 * g + 0][2 * t + 0] = acc[0];
    s_red[warp][2 * g + 0][2 * t + 1] = acc[1];
    s_red[warp][2 * g + 1][2 * t + 0] = acc[2];
    s_red[warp][2 * g + 1][2 * t + 1] = acc[3];
    PipeSm120GroupBarrier(group + 1);
    if (leader) PipeSm120MbarArrive(&empty[buf]);
    const int gtid = tid & 127;
    const int pair_c = gtid >> 3;
    const int r_slot = gtid & 7;
    if (gtid < 64 && r_slot < tile.count) {
      float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
      for (int w = 0; w < KW; ++w) {
        v0 += s_red[w][2 * pair_c + 0][r_slot];
        v1 += s_red[w][2 * pair_c + 1][r_slot];
      }
      const float down_sc = (p.down_scales != nullptr) ? __ldg(p.down_scales + tile.expert) : 1.0f;
      const int route = __ldg(&sorted_routes[tile.start_route + r_slot]);
      *reinterpret_cast<__nv_bfloat162*>(fc2_out + static_cast<int64_t>(route) * p.hidden_size + ch_base +
                                         2 * pair_c) = __floats2bfloat162_rn(v0 * down_sc, v1 * down_sc);
    }
    PipeSm120GroupBarrier(group + 1);
  }
#else
  (void)fc1_out;
  (void)down_weights;
  (void)sorted_routes;
  (void)tiles;
  (void)d_num_tiles;
  (void)p;
  (void)fc2_out;
  (void)evict_first;
#endif
}

size_t Align256Sm120(size_t n) {
  return (n + 255u) & ~size_t{255u};
}

struct Sm120DeviceInfo {
  bool is_sm120{false};
  int sms{0};
  int max_smem{0};
};

Sm120DeviceInfo QuerySm120DeviceInfoUncached(int device) {
  Sm120DeviceInfo info{};
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
      major != 12 || (minor != 0 && minor != 1)) {
    static_cast<void>(cudaGetLastError());
    return info;
  }
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, MoEPackedQuantizeBf16ToNvfp4Sm120Kernel) != cudaSuccess ||
      attr.binaryVersion < 120) {
    static_cast<void>(cudaGetLastError());
    return info;
  }
  if (cudaDeviceGetAttribute(&info.sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&info.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return Sm120DeviceInfo{};
  }
  info.is_sm120 = info.sms > 0;
  return info;
}

Sm120DeviceInfo QuerySm120DeviceInfo() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) {
    static_cast<void>(cudaGetLastError());
    return Sm120DeviceInfo{};
  }
  constexpr int kMaxCachedDevices = 16;
  if (device >= kMaxCachedDevices) {
    return QuerySm120DeviceInfoUncached(device);
  }
  static Sm120DeviceInfo cached[kMaxCachedDevices]{};
  static std::atomic<uint8_t> state[kMaxCachedDevices]{};  // 0 = uninit, 1 = busy, 2 = ready
  if (state[device].load(std::memory_order_acquire) == 2u) {
    return cached[device];
  }
  const Sm120DeviceInfo probed = QuerySm120DeviceInfoUncached(device);
  uint8_t expected = 0u;
  if (state[device].compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
    cached[device] = probed;
    state[device].store(2u, std::memory_order_release);
    return probed;
  }
  while (state[device].load(std::memory_order_acquire) != 2u) {
  }
  return cached[device];
}

template <typename Kernel>
bool PreparePipeSm120Kernel(Kernel kernel, const Sm120DeviceInfo& dev, int smem) {
  if (smem > dev.max_smem) return false;
  // Set once per (device, kernel specialization) to the device's safe opt-in max so concurrent sessions with smaller
  // stages can never lower MaxDynamicSharedMemorySize underneath a larger launch.
  static onnxruntime::cuda::CudaPerDeviceFlag configured;
  return configured.Get([kernel, max_smem = dev.max_smem](int) {
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    return true;
  });
}

bool CheckFc1PipeNvfp4Sm120Geometry(
    const MoEPackedParams& params, const void* input, const uint8_t* gate_bank, const uint8_t* up_bank) {
  const int64_t expected_row_bytes = static_cast<int64_t>(params.hidden_size / 64) * 36;
  const int64_t gate_stride = params.gate_exp_stride_bytes > 0
                                  ? params.gate_exp_stride_bytes
                                  : static_cast<int64_t>(params.inter_size) * params.gate_row_bytes;
  const int64_t up_stride = params.up_exp_stride_bytes > 0
                                ? params.up_exp_stride_bytes
                                : static_cast<int64_t>(params.inter_size) * params.up_row_bytes;
  return params.gate_type == gguf_quant::kGgmlTypeNVFP4 && params.up_type == gguf_quant::kGgmlTypeNVFP4 &&
         (params.hidden_size & 63) == 0 && (params.inter_size & 7) == 0 &&
         params.gate_row_bytes == expected_row_bytes && params.up_row_bytes == expected_row_bytes &&
         (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(gate_bank) |
            reinterpret_cast<uintptr_t>(up_bank)) &
           15u) == 0) &&
         ((8 * params.gate_row_bytes) & 15) == 0 &&
         ((gate_stride | up_stride) & 15) == 0;
}

bool CheckFc2PipeNvfp4Sm120Geometry(const MoEPackedParams& params, const uint8_t* down_bank) {
  const int64_t expected_row_bytes = static_cast<int64_t>(params.inter_size / 64) * 36;
  return params.down_type == gguf_quant::kGgmlTypeNVFP4 &&
         (params.inter_size & 63) == 0 && (params.hidden_size & 15) == 0 &&
         params.down_row_bytes == expected_row_bytes &&
         ((reinterpret_cast<uintptr_t>(down_bank) & 15u) == 0) &&
         ((16 * params.down_row_bytes) & 15) == 0 &&
         ((static_cast<int64_t>(params.hidden_size) * params.down_row_bytes) & 15) == 0;
}

}  // namespace

bool IsMoEPackedMxf4Sm120Available() {
  static const bool env_enabled =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_SM120A_NVFP4", 1) != 0;
  if (!env_enabled) return false;
  return QuerySm120DeviceInfo().is_sm120;
}

bool LaunchMoEPackedFc1Mxf4Sm120(
    cudaStream_t stream,
    int max_subtiles,
    int launch_tiles,
    const void* input,
    const uint8_t* gate_weights,
    const uint8_t* up_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    void* quant_ws,
    void* fc1_out) {
  if (!IsMoEPackedMxf4Sm120Available()) return false;
  if ((params.hidden_size & 63) != 0 || (params.gate_row_bytes & 3) != 0 || (params.up_row_bytes & 3) != 0 ||
      ((reinterpret_cast<uintptr_t>(gate_weights) | reinterpret_cast<uintptr_t>(up_weights)) & 3u) != 0) {
    return false;
  }
  uint8_t* ws = static_cast<uint8_t*>(quant_ws);
  const size_t codes_bytes = Align256Sm120(static_cast<size_t>(params.num_rows) * (params.hidden_size >> 3) * sizeof(uint32_t));
  const size_t scales_bytes = Align256Sm120(static_cast<size_t>(params.num_rows) * (params.hidden_size >> 6) * sizeof(uint32_t));
  uint32_t* q_codes = reinterpret_cast<uint32_t*>(ws);
  uint32_t* q_scales = reinterpret_cast<uint32_t*>(ws + codes_bytes);
  float* row_outer = reinterpret_cast<float*>(ws + codes_bytes + scales_bytes);

  const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
  const dim3 grid(static_cast<unsigned int>((params.inter_size + 63) / 64),
                  static_cast<unsigned int>(launch_tiles_aligned));
  const unsigned int q_blocks = static_cast<unsigned int>((params.num_rows + 7) / 8);
  MoEPackedQuantizeBf16ToNvfp4Sm120Kernel<<<q_blocks, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input), params.num_rows, params.hidden_size, q_codes, q_scales, row_outer);
  if (max_subtiles == 16) {
    MoEPackedFc1SwiGLUMxf4Sm120Kernel<16><<<grid, 256, 0, stream>>>(
        q_codes, q_scales, row_outer, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params,
        static_cast<__nv_bfloat16*>(fc1_out));
  } else if (max_subtiles == 8) {
    MoEPackedFc1SwiGLUMxf4Sm120Kernel<8><<<grid, 256, 0, stream>>>(
        q_codes, q_scales, row_outer, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params,
        static_cast<__nv_bfloat16*>(fc1_out));
  } else if (max_subtiles == 4) {
    MoEPackedFc1SwiGLUMxf4Sm120Kernel<4><<<grid, 256, 0, stream>>>(
        q_codes, q_scales, row_outer, gate_weights, up_weights, sorted_routes, tiles, d_num_tiles, params,
        static_cast<__nv_bfloat16*>(fc1_out));
  } else {
    return false;
  }
  return true;
}

bool LaunchMoEPackedFc2Mxf4Sm120(
    cudaStream_t stream,
    int max_subtiles,
    int launch_tiles,
    const void* fc1_out,
    const uint8_t* down_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    void* quant_ws,
    void* fc2_out) {
  if (!IsMoEPackedMxf4Sm120Available()) return false;
  if ((params.inter_size & 63) != 0 || (params.down_row_bytes & 3) != 0 ||
      (reinterpret_cast<uintptr_t>(down_weights) & 3u) != 0) {
    return false;
  }
  const int total_routes = params.num_rows * params.k;
  uint8_t* ws = static_cast<uint8_t*>(quant_ws);
  const size_t codes_bytes = Align256Sm120(static_cast<size_t>(total_routes) * (params.inter_size >> 3) * sizeof(uint32_t));
  const size_t scales_bytes = Align256Sm120(static_cast<size_t>(total_routes) * (params.inter_size >> 6) * sizeof(uint32_t));
  uint32_t* q_codes = reinterpret_cast<uint32_t*>(ws);
  uint32_t* q_scales = reinterpret_cast<uint32_t*>(ws + codes_bytes);
  float* row_outer = reinterpret_cast<float*>(ws + codes_bytes + scales_bytes);

  const int launch_tiles_aligned = (launch_tiles >= 16) ? ((launch_tiles + 3) & ~3) : launch_tiles;
  const dim3 grid(static_cast<unsigned int>((params.hidden_size + 127) / 128),
                  static_cast<unsigned int>(launch_tiles_aligned));
  const unsigned int q_blocks = static_cast<unsigned int>((total_routes + 7) / 8);
  MoEPackedQuantizeBf16ToNvfp4Sm120Kernel<<<q_blocks, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(fc1_out), total_routes, params.inter_size, q_codes, q_scales, row_outer);
  if (max_subtiles == 16) {
    MoEPackedFc2Mxf4Sm120Kernel<16><<<grid, 256, 0, stream>>>(
        q_codes, q_scales, row_outer, down_weights, sorted_routes, tiles, d_num_tiles, params,
        static_cast<__nv_bfloat16*>(fc2_out));
  } else if (max_subtiles == 8) {
    MoEPackedFc2Mxf4Sm120Kernel<8><<<grid, 256, 0, stream>>>(
        q_codes, q_scales, row_outer, down_weights, sorted_routes, tiles, d_num_tiles, params,
        static_cast<__nv_bfloat16*>(fc2_out));
  } else if (max_subtiles == 4) {
    MoEPackedFc2Mxf4Sm120Kernel<4><<<grid, 256, 0, stream>>>(
        q_codes, q_scales, row_outer, down_weights, sorted_routes, tiles, d_num_tiles, params,
        static_cast<__nv_bfloat16*>(fc2_out));
  } else {
    return false;
  }
  return true;
}

bool CanLaunchMoEPackedFc1PipeNvfp4Sm120(
    const MoEPackedParams& params,
    const void* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank) {
  static const bool enabled =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_SM120A_DECODE_PIPE", 1) != 0;
  if (!enabled || !CheckFc1PipeNvfp4Sm120Geometry(params, input, gate_bank, up_bank)) return false;
  const Sm120DeviceInfo dev = QuerySm120DeviceInfo();
  if (!dev.is_sm120) return false;
  const int stage_bytes = static_cast<int>(16 * params.gate_row_bytes);
  return ComputePipeSm120Layout(stage_bytes, 2).total <= dev.max_smem;
}

bool CanLaunchMoEPackedFc2PipeNvfp4Sm120(
    const MoEPackedParams& params,
    const uint8_t* down_bank) {
  static const bool enabled =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_SM120A_DECODE_PIPE", 1) != 0;
  if (!enabled || !CheckFc2PipeNvfp4Sm120Geometry(params, down_bank)) return false;
  const Sm120DeviceInfo dev = QuerySm120DeviceInfo();
  if (!dev.is_sm120) return false;
  const int stage_bytes = static_cast<int>(16 * params.down_row_bytes);
  return ComputePipeSm120Layout(stage_bytes, 4).total <= dev.max_smem;
}

bool LaunchMoEPackedFc1PipeNvfp4Sm120(
    cudaStream_t stream,
    const void* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    void* fc1_out) {
  static const bool enabled =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_SM120A_DECODE_PIPE", 1) != 0;
  if (!enabled || !CheckFc1PipeNvfp4Sm120Geometry(params, input, gate_bank, up_bank)) return false;
  const Sm120DeviceInfo dev = QuerySm120DeviceInfo();
  if (!dev.is_sm120) return false;

  static const bool s_evict_first =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_PIPE_L2_EVICT_FIRST", 1) != 0;
  const bool evict_first = s_evict_first;
  const int stage_bytes = static_cast<int>(16 * params.gate_row_bytes);
  auto try_launch = [&, evict_first]<int kBufs>() -> bool {
    const int smem = ComputePipeSm120Layout(stage_bytes, kBufs).total;
    if (!PreparePipeSm120Kernel(MoEPackedFc1PipeNvfp4Sm120Kernel<kBufs>, dev, smem)) return false;
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(static_cast<unsigned int>(dev.sms));
    config.blockDim = dim3(kPipeSm120Threads);
    config.dynamicSmemBytes = static_cast<size_t>(smem);
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    if (cudaLaunchKernelEx(&config, MoEPackedFc1PipeNvfp4Sm120Kernel<kBufs>,
                           static_cast<const __nv_bfloat16*>(input), gate_bank, up_bank, sorted_routes, tiles,
                           d_num_tiles, params, static_cast<__nv_bfloat16*>(fc1_out), evict_first) == cudaSuccess) {
      return true;
    }
    static_cast<void>(cudaGetLastError());
    MoEPackedFc1PipeNvfp4Sm120Kernel<kBufs><<<dev.sms, kPipeSm120Threads, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(input), gate_bank, up_bank, sorted_routes, tiles, d_num_tiles, params,
        static_cast<__nv_bfloat16*>(fc1_out), evict_first);
    return true;
  };
  return try_launch.template operator()<kPipeSm120Fc1Bufs>() || try_launch.template operator()<2>();
}

bool LaunchMoEPackedFc2PipeNvfp4Sm120(
    cudaStream_t stream,
    const void* fc1_out,
    const uint8_t* down_bank,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    void* fc2_out) {
  static const bool enabled =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_SM120A_DECODE_PIPE", 1) != 0;
  if (!enabled || (reinterpret_cast<uintptr_t>(fc1_out) & 15u) != 0 ||
      !CheckFc2PipeNvfp4Sm120Geometry(params, down_bank)) {
    return false;
  }
  const Sm120DeviceInfo dev = QuerySm120DeviceInfo();
  if (!dev.is_sm120) return false;

  static const bool s_evict_first =
      ParseEnvironmentVariableWithDefault<int>("ORT_MOE_PACKED_PIPE_L2_EVICT_FIRST", 1) != 0;
  const bool evict_first = s_evict_first;
  const int stage_bytes = static_cast<int>(16 * params.down_row_bytes);
  auto try_launch = [&, evict_first]<int kBufs>() -> bool {
    const int smem = ComputePipeSm120Layout(stage_bytes, kBufs).total;
    if (!PreparePipeSm120Kernel(MoEPackedFc2PipeNvfp4Sm120Kernel<kBufs>, dev, smem)) return false;
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(static_cast<unsigned int>(dev.sms));
    config.blockDim = dim3(kPipeSm120Threads);
    config.dynamicSmemBytes = static_cast<size_t>(smem);
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    if (cudaLaunchKernelEx(&config, MoEPackedFc2PipeNvfp4Sm120Kernel<kBufs>,
                           static_cast<const __nv_bfloat16*>(fc1_out), down_bank, sorted_routes, tiles,
                           d_num_tiles, params, static_cast<__nv_bfloat16*>(fc2_out), evict_first) == cudaSuccess) {
      return true;
    }
    static_cast<void>(cudaGetLastError());
    MoEPackedFc2PipeNvfp4Sm120Kernel<kBufs><<<dev.sms, kPipeSm120Threads, smem, stream>>>(
        static_cast<const __nv_bfloat16*>(fc1_out), down_bank, sorted_routes, tiles, d_num_tiles, params,
        static_cast<__nv_bfloat16*>(fc2_out), evict_first);
    return true;
  };
  return try_launch.template operator()<kPipeSm120Fc2Bufs>() ||
         try_launch.template operator()<6>() ||
         try_launch.template operator()<4>();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
