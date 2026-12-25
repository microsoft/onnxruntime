// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// CPU GGUF cold-expert kernels shared by the MoEPacked CPU/GPU offload decode path.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib_ops/cpu/quantization/gguf_vec_dot_cpu.h"

#if (defined(_M_AMD64) && !defined(_M_ARM64EC)) || defined(__x86_64__)
#define ORT_MOE_PACKED_CPU_X86_64 1
#else
#define ORT_MOE_PACKED_CPU_X86_64 0
#endif

// Marks a kernel definition that MSVC /Qspectre must not fence. /Qspectre puts an LFENCE inside the per-block loops
// of these kernels (after the scale and index byte loads). An LFENCE waits for every earlier load, so each 256-weight
// block waits for its in-flight DRAM reads; on a Zen 5 desktop CPU cold experts ran 10-25% slower and cached ones
// about 1.5x slower. The kernels only read model weights, activations and constant tables: table indices are masked
// weight bits, in range by construction, and loop bounds come from validated tensor shapes, so no bounds check guards
// a load a caller controls. The translation units are still compiled with /Qspectre; only these functions skip it.
#if defined(_MSC_VER) && !defined(__clang__)
#define ORT_MOE_PACKED_CPU_KERNEL __declspec(spectre(nomitigation))
#else
#define ORT_MOE_PACKED_CPU_KERNEL
#endif

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_cpu {

#if ORT_MOE_PACKED_CPU_X86_64
// Runtime CPUID check for AVX-512F + AVX-512BW + AVX-512VL + AVX-512DQ + AVX-512VNNI + FMA + F16C + OS ZMM state.
// Defined in moe_packed.cc, which is built for the baseline ISA, so it can run on any x86-64 CPU.
bool CpuHasAvx512Vnni() noexcept;

// BF16/FP16 -> FP32 row conversion, SwiGLU, and GGUF Q8 quantization. The *Avx512 functions are in
// moe_packed_cpu_avx512.cc and QuantizeRowQ8Avx2 is in moe_packed_cpu_avx2.cc; callers pick one after the runtime CPU
// checks.
void ConvertActRowToFloatAvx512(const uint16_t* src, bool is_bf16, int count, float* dst, int* out_nnz) noexcept;
void SwiGLURoundActAvx512(const float* gate, const float* up, bool is_bf16, int count, float* out) noexcept;
// relu(c * tanh(g / c))^2, or relu(g)^2 when softcap c is 0, rounded to the activation type. The inputs are the FC1
// projections already rounded to the activation type (matches CptcRelu2FromScaled).
void Relu2SoftcapRoundActAvx512(const float* gate, bool is_bf16, int count, float softcap, float* out) noexcept;
// MXFP4 on the schema N-packed layout: `weights` is [k, n / 2] E2M1 codes (column c in the low nibble of byte c / 2
// when c is even, the high nibble when odd) and `scales` is [n, k / 32] E8M0. For c in [n_begin, n_end):
// out[r * out_ld + c - n_begin] = global_scale * sum_k x[r * x_ld + k] * w[k, c], summed in FP32 by 32-row blocks.
// k is a multiple of 32 and n_begin, n_end and n are multiples of 64.
void Mxfp4NPackedGemvAvx512(const uint8_t* weights, const uint8_t* scales, float global_scale, int k, int n,
                            const float* x, int rows, int x_ld, float* out, int out_ld, int n_begin,
                            int n_end) noexcept;
// The same product rounded to the activation type, then relu(c * tanh(y / c))^2 (relu(y)^2 when c is 0) rounded to
// it again: the relu2 FC1 of the GPU path, whose FC1 output and activation are both stored in the activation type.
void Mxfp4NPackedRelu2Avx512(const uint8_t* weights, const uint8_t* scales, float global_scale, int k, int n,
                             const float* x, int rows, int x_ld, float* out, int out_ld, int n_begin, int n_end,
                             float softcap, bool is_bf16) noexcept;
void QuantizeRowQ8Avx512(const float* x, int K, gguf_quant::GgufQ8Block* out_q8) noexcept;
void QuantizeRowQ8Avx2(const float* x, int K, gguf_quant::GgufQ8Block* out_q8) noexcept;

// AVX-512 VNNI (_mm512_dpbusd_epi32) Q8 dot-product kernels (implemented in moe_packed_cpu_avx512.cc).
// Return false if `type` is not handled by the AVX-512 VNNI path so callers fall back to AVX2 Q8 / scalar.
bool VecDotRowQ8Avx512(int type, const uint8_t* row, const gguf_quant::GgufQ8Block* x_q8, int K, float* out) noexcept;
bool VecDotRow4xQ8Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                         const gguf_quant::GgufQ8Block* x_q8, int K, float* out4) noexcept;
bool VecDotRow4xQ8Batch2Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                               int K, float* out4_a, float* out4_b) noexcept;
bool VecDotRow4xQ8Batch4Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                               const gguf_quant::GgufQ8Block* x_qc, const gguf_quant::GgufQ8Block* x_qd,
                               int K, float* out4_a, float* out4_b, float* out4_c, float* out4_d) noexcept;
// Four rows against eight activations, decoding each weight block once. Each (row, activation) dot product adds up in
// the same order as with fewer activations, so the results equal the narrower kernels'.
bool VecDotRow4xQ8Batch8Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               const gguf_quant::GgufQ8Block* const* x8, int K, float* const* out8) noexcept;
// The weight rows the caller reads next (up to two contiguous regions of `bytes` each). The 8-row kernels spread
// software prefetches of them across their block loop: decode rows are only ~15 cache lines long, too short for the
// hardware stream prefetchers to train on, which otherwise leaves cold-expert reads DRAM-latency bound. `p2` is an
// optional third region of `bytes2` bytes, rows a later phase reads, streamed in while this compute-bound call leaves
// DRAM bandwidth spare.
struct RowPrefetch {
  const uint8_t* p0{nullptr};
  const uint8_t* p1{nullptr};
  int bytes{0};
  const uint8_t* p2{nullptr};
  int bytes2{0};
};

bool VecDotRow8xQ8Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                         const uint8_t* r4, const uint8_t* r5, const uint8_t* r6, const uint8_t* r7,
                         const gguf_quant::GgufQ8Block* x_q8, int K, float* out8,
                         const RowPrefetch* pf = nullptr) noexcept;
bool VecDotRow8xQ8Batch2Avx512(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               const uint8_t* r4, const uint8_t* r5, const uint8_t* r6, const uint8_t* r7,
                               const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                               int K, float* out8_a, float* out8_b, const RowPrefetch* pf = nullptr) noexcept;

// AVX2 + FMA + F16C Q8 dot-product kernels (implemented in moe_packed_cpu_avx2.cc, including MSVC /arch:AVX2).
bool VecDotRowQ8Avx2Entry(int type, const uint8_t* row, const gguf_quant::GgufQ8Block* x_q8, int K, float* out) noexcept;
bool VecDotRow4xQ8Avx2Entry(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                            const gguf_quant::GgufQ8Block* x_q8, int K, float* out4) noexcept;
bool VecDotRow4xQ8Batch2Avx2Entry(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                                  const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                                  int K, float* out4_a, float* out4_b) noexcept;
bool VecDotRow4xQ8Batch4Avx2Entry(int type, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                                  const gguf_quant::GgufQ8Block* x_qa, const gguf_quant::GgufQ8Block* x_qb,
                                  const gguf_quant::GgufQ8Block* x_qc, const gguf_quant::GgufQ8Block* x_qd,
                                  int K, float* out4_a, float* out4_b, float* out4_c, float* out4_d) noexcept;

// AVX2 + FMA + F16C kernels implemented in moe_packed_cpu_avx2.cc. Call them only after
// qmoe_shared::CpuHasAvx2FmaF16c() returns true. Each returns false, without writing outputs, when `type` has no AVX2
// kernel so the caller can use the scalar path. K must be a multiple of the GGUF block size of `type`.

// dots[r] = dot(row, x_rows[r]) for r in [0, R).
bool GgufDotRowAvx2(const uint8_t* row, int type, int K, const float* const* x_rows, int R, float* dots);

// Gate and up rows of the same type: gate_dots[r] = dot(gate_row, x_rows[r]), up_dots[r] = dot(up_row, x_rows[r]).
bool GgufDualDotRowAvx2(const uint8_t* gate_row, const uint8_t* up_row, int type, int K,
                        const float* const* x_rows, int R, float* gate_dots, float* up_dots);

// Two gate/up channel pairs of the same type, evaluated with register accumulators only.
bool GgufDualDot2ChAvx2(const uint8_t* gate_row0, const uint8_t* up_row0, const uint8_t* gate_row1,
                        const uint8_t* up_row1, int type, int K, const float* const* x_rows, int R,
                        float* gate_dots0, float* up_dots0, float* gate_dots1, float* up_dots1);

// Rows [0, n) starting at row0 with a stride of row_bytes, where n is n_rows rounded down to a multiple of 4:
// dots[r * dots_ld + i] = dot(row_i, x_rows[r]). Returns n, or 0 when `type` has no AVX2 kernel.
int GgufDotRowsBy4Avx2(const uint8_t* row0, size_t row_bytes, int n_rows, int type, int K,
                       const float* const* x_rows, int R, float* dots, int dots_ld);

// Vectorized BF16-rounded FC1 SwiGLU / SiTU activation over `count` elements:
//   gv = RoundBf16(gate_in[i] * gu_scale), uv = RoundBf16(up_in[i] * gu_scale)
//   out[i] = RoundBf16(situ ? (beta * tanh(gv / beta) * sigmoid(gv)) * (lin_beta > 0 ? lin_beta * tanh(uv / lin_beta) : uv)
//                           : uv * gv * sigmoid(gv)).
void ApplyFc1ActBf16Avx2(const float* gate_in, const float* up_in, float* out, int count,
                         float gu_scale, bool situ, float situ_beta, float situ_linear_beta);

void ConvertBf16ToFp32Avx2(const uint16_t* src, float* dst, int count);
#endif

}  // namespace moe_packed_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
