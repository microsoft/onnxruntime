// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace moe_packed_exl3_cpu {

#if defined(USE_TRELLIS)
// Row bytes of an EXL3 MoE expert slab [n, row_bytes] for a [n outputs, k inputs] matrix: the trellis bytes per output
// plus the smallest side band that holds suh (fp16[k]) and svh (fp16[n]) and keeps the slab a multiple of 16 bytes.
int64_t SlabRowBytes(int type, int64_t k, int64_t n);

// out[r * k + i] = H128(x[r] * suh)[i] / sqrt(128) with the slab's suh, for each 128-block of the k inputs.
void RotateRows(const float* const* x, int rows, const uint8_t* slab, int type, int k, int n, float* out);

// y[r * 128 + o] = svh[128 ob + o] * H128(W^T xr[r])[o] / sqrt(128) for output block ob, where W is the decoded
// trellis (mul1 values) and xr holds RotateRows outputs. With int8_x on a CPU with AVX-VNNI, each 128-block of xr is
// quantized to int8 with its own scale and W is taken before its fp16 rounding (TrellisBlockAvxVnni), which is about
// 1.7 times as fast and adds the error of the int8 inputs (about 0.6% relative RMS on Gaussian inputs).
void MatBlock(const uint8_t* slab, int type, int k, int n, int ob, const float* xr, int rows, float* y,
              bool int8_x = false);
#else
inline int64_t SlabRowBytes(int, int64_t, int64_t) { return 0; }
inline void RotateRows(const float* const*, int, const uint8_t*, int, int, int, float*) {}
inline void MatBlock(const uint8_t*, int, int, int, int, const float*, int, float*, bool = false) {}
#endif

// State extraction for a tile's 32 groups of 8 positions (in trellis order). Broadcast four wrapped code words at
// base[v] to both 128-bit lanes, shuffle their bytes with byte_idx[v * 32 .. v * 32 + 31], and shift each dword by
// shift[v * 8 .. v * 8 + 7]. The low 16 bits of each lane are its trellis state.
struct TilePositions {
  int nw{0};
  int32_t base[32]{};
  alignas(32) uint8_t byte_idx[1024]{};
  alignas(32) int32_t shift[256]{};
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

// AVX2 + F16C form of one RotateRows block: out[i] = scale * H128(x * suh)[i] for 128 inputs and fp16 signs suh.
// Callers check qmoe_shared::CpuHasAvx2FmaF16c() first.
void RotateBlock128Avx2(const float* x, const uint8_t* suh, float scale, float* out);

// Finish a MatBlock output in place: y[i] = H128(y)[i] * (scale * svh[i]) for fp16 scales svh.
// Callers check qmoe_shared::CpuHasAvx2FmaF16c() first.
void FinishBlock128Avx2(float* y, const uint8_t* svh, float scale);

// AVX2 int8 quantization of 128 values as MatBlock's int8_x path does it: q[i] = nearbyint(x[i] * 127 / amax) (0 when
// amax is 0), *isum = sum of q. Returns amax. Callers check qmoe_shared::CpuHasAvx2FmaF16c() first.
float QuantizeBlock128Avx2(const float* x, int8_t* q, int* isum);

}  // namespace moe_packed_exl3_cpu
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
