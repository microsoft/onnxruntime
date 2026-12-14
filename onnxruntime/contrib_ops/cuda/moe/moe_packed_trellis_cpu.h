// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_trellis_cpu {

#if defined(USE_TRELLIS)
// Row bytes of an EXL3 MoE expert slab [n, row_bytes] for a [n outputs, k inputs] matrix: the trellis bytes per output
// plus the smallest side band that holds suh (fp16[k]) and svh (fp16[n]) and keeps the slab a multiple of 16 bytes.
int64_t SlabRowBytes(int type, int64_t k, int64_t n);

// out[r * k + i] = H128(x[r] * suh)[i] / sqrt(128) with the slab's suh, for each 128-block of the k inputs.
void RotateRows(const float* const* x, int rows, const uint8_t* slab, int type, int k, int n, float* out);

// INT8 activations of RotateRows outputs [rows, k], quantized once per 128-input block and shared by every output
// block of the same rows: q [rows, k], scale [rows, k / 128] (amax / 127), isum [rows, k / 128] (sum of the block's
// q) and xsum [rows] (sum over blocks of isum * scale). As on CUDA, a block with a non-finite input has zero codes and
// a NaN scale, so the non-finite value reaches the output.
struct QuantizedRows {
  const int8_t* q = nullptr;
  const float* scale = nullptr;
  const int32_t* isum = nullptr;
  const float* xsum = nullptr;
};

// Quantizes x [rows, k] into the caller's buffers as described for QuantizedRows. Every host CPU gives the same codes.
void QuantizeRows(const float* x, int rows, int k, int8_t* q, float* scale, int32_t* isum, float* xsum);

// Whether MatBlock reads INT8 activations for this format and int8_x setting (and therefore can take QuantizedRows).
bool MatBlockUsesInt8(int type, int rows, bool int8_x);

// y[r * 128 + o] = svh[128 ob + o] * H128(W^T xr[r])[o] / sqrt(128) for output block ob, where W is the decoded
// trellis (mul1 values) and xr holds RotateRows outputs.
// CPTC (INT8-table) formats always use INT8 activations (QuantizedRows), on every CPU path and as CUDA does, so the
// output does not depend on the host CPU's SIMD support beyond float summation order.
// EXL3 formats use the float xr, except that with int8_x on a CPU with AVX-VNNI each 128-block of xr is quantized to
// int8 and W is taken before its fp16 rounding (TrellisBlockAvxVnni), which is about 1.7 times as fast and adds the
// error of the int8 inputs (about 0.6% relative RMS on Gaussian inputs).
// xq, when given, must be QuantizeRows(xr) and is used instead of quantizing xr again for each output block.
void MatBlock(const uint8_t* slab, int type, int k, int n, int ob, const float* xr, int rows, float* y,
              bool int8_x = false, const QuantizedRows* xq = nullptr);
#else
struct QuantizedRows {
  const int8_t* q = nullptr;
  const float* scale = nullptr;
  const int32_t* isum = nullptr;
  const float* xsum = nullptr;
};
inline int64_t SlabRowBytes(int, int64_t, int64_t) { return 0; }
inline void RotateRows(const float* const*, int, const uint8_t*, int, int, int, float*) {}
inline void QuantizeRows(const float*, int, int, int8_t*, float*, int32_t*, float*) {}
inline bool MatBlockUsesInt8(int, int, bool) { return false; }
inline void MatBlock(const uint8_t*, int, int, int, int, const float*, int, float*, bool = false,
                     const QuantizedRows* = nullptr) {}
#endif

// State extraction for a tile's 32 groups of 8 positions (in trellis order). Broadcast four wrapped code words at
// base[v] to both 128-bit lanes, shuffle their bytes with byte_idx[v * 32 .. v * 32 + 31], and shift each dword by
// shift[v * 8 .. v * 8 + 7]. The low 16 bits of each lane are its trellis state.
// For 512-bit CPTC extraction (16 groups of paired lanes (v_a, v_b) for c = 0..3 x 4 slots), base512_a/b,
// byte_idx512 and shift512 pack two lanes into one ZMM so vpshufb + vpsrlvd + vpmovdw produces 16 u16 states at once.
struct TilePositions {
  int nw{0};
  int32_t base[32]{};
  alignas(32) uint8_t byte_idx[1024]{};
  alignas(32) int32_t shift[256]{};
  int32_t base512_a[16]{};
  int32_t base512_b[16]{};
  alignas(64) uint8_t byte_idx512[1024]{};
  alignas(64) int32_t shift512[256]{};
  // Zero-memcpy 512-bit direct permutation tables for nw <= 32 (rates 1, 2, 2.5, 3, 3.5, 4):
  // W0/W1 hold w[0..nw-1], C0/C1 hold (w[i] << 16) | (w[(i+1)%nw] >> 16).
  alignas(64) int32_t next_idx0[16]{};
  alignas(64) int32_t next_idx1[16]{};
  alignas(64) int32_t widx512[256]{};
  alignas(64) int32_t wshift512[256]{};
  uint16_t cross_mask512[16]{};
};

// AVX2 + FMA + F16C body of MatBlock before the output transform: y[r * 128 + o] = (W^T xr[r])[o] for the 128 outputs
// of block ob, where codes points at the slab's trellis words. Callers check qmoe_shared::CpuHasAvx2FmaF16c() first.
void TrellisBlockAvx2(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob, const float* xr,
                      int rows, float* y);

// AVX-VNNI form of TrellisBlockAvx2 for int8 inputs: xr[r * k + i] = xq[r * k + i] * xscale[r * (k / 128) + i / 128],
// and xsum[r] is the sum of row r of xr. mul1 is affine in the byte sum b of the state product,
// (1024 + b) * inv + bias, so without its fp16 rounding W^T xr = inv * (B^T xr) + (1024 inv + bias) * xsum, and
// vpdpbusd forms B^T xq from the product bytes. Callers check CpuHasAvxVnni() first.
void TrellisBlockAvxVnni(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob,
                         const int8_t* xq, const float* xscale, const float* xsum, int rows, float* y);

// Runtime check for AVX2, FMA, F16C and AVX-VNNI with OS support for the YMM state.
bool CpuHasAvxVnni();

// Runtime check for AVX-512F, DQ, BW, VL, VNNI, BMI2, FMA and F16C with OS support for the ZMM state.
bool CpuHasAvx512Vnni();

// INT8-table CPTC CPU kernels (16-bit vpmullw + in-register 64-byte mirrored table + 32/64-MAC INT8 dot product).
// xisum[r * (k / 128) + kb] holds the integer sum of the 128 quantized int8 inputs of block kb for row r.
void CptcBlockAvx2(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob,
                   const int8_t* xq, const float* xscale, int rows, float* y);

void CptcBlockAvxVnni(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob,
                      const int8_t* xq, const float* xscale, const int32_t* xisum, int rows, float* y);

void CptcBlockAvx512Vnni(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob,
                         const int8_t* xq, const float* xscale, const int32_t* xisum, int rows, float* y);

// AVX2 + F16C form of one RotateRows block: out[i] = scale * H128(x * suh)[i] for 128 inputs and fp16 signs suh.
// Callers check qmoe_shared::CpuHasAvx2FmaF16c() first.
void RotateBlock128Avx2(const float* x, const uint8_t* suh, float scale, float* out);

// Finish a MatBlock output in place: y[i] = H128(y)[i] * (scale * svh[i]) for fp16 scales svh.
// Callers check qmoe_shared::CpuHasAvx2FmaF16c() first.
void FinishBlock128Avx2(float* y, const uint8_t* svh, float scale);

// AVX2 int8 quantization of 128 values as QuantizeRows does it: q[i] = nearbyint(x[i] * 127 / amax) (0 when amax is
// 0), *isum = sum of q. Returns amax, or NaN with zero codes when an input is not finite. Callers check
// qmoe_shared::CpuHasAvx2FmaF16c() first.
float QuantizeBlock128Avx2(const float* x, int8_t* q, int* isum);

#if defined(_M_ARM64) || defined(__aarch64__)
// Runtime check for ARMv8.2-A DotProd (SDOT) support.
bool CpuHasNeonDotProd();

// ARM64 NEON + SDOT CPTC block kernel (16-bit vmulq_u16 + single-instruction 64-byte vqtbl4q_s8 + vdotq_s32).
void CptcBlockNeonDotProd(const uint8_t* codes, const TilePositions& pos, int k, int n_tiles, int ob,
                          const int8_t* xq, const float* xscale, int rows, float* y);

void RotateBlock128Neon(const float* x, const uint8_t* suh, float scale, float* out);
void FinishBlock128Neon(float* y, const uint8_t* svh, float scale);
float QuantizeBlock128Neon(const float* x, int8_t* q, int* isum);
#endif

}  // namespace moe_packed_trellis_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
