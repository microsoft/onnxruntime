// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/matmul_block_scaled_fp4_decode.cuh"

namespace onnxruntime::contrib::cuda::fp4_decode {

namespace {

// Tile configurations by shape and row count (H200, weights streamed from DRAM, 15 configurations per shape; us per Muse
// Glimmer projection at 8 / 16 rows, with INT4 group 32 weights in parentheses). Decoding NVFP4 takes half as many
// instructions again as INT4; where the memory bandwidth is the limit, as on GeForce, both formats read as many bytes.
template <typename T, int RowTiles>
bool LaunchRows(const Params& p, cudaStream_t stream) {
  const bool wide_tiles = p.n % 64 == 0;
  // LM head: 231 / 282 us (189 / 266).
  if (p.n >= 65536 && wide_tiles) {
    return RowTiles == 1 ? Launch<T, 4, RowTiles, 4, 1, 3>(p, stream) : Launch<T, 2, RowTiles, 4, 1, 6>(p, stream);
  }
  // Gate/up, N = 39936: 50.0 / 58.4 us (40.8 / 50.5).
  if (p.n >= 32768 && wide_tiles) return Launch<T, 4, RowTiles, 4, 1, 3>(p, stream);
  // Q/K/V/gate, N = 8704, with 16 rows: K split over a cluster of two blocks, 20.6 us (16.8), else 22.1 us.
  if (RowTiles == 2 && p.k > 4096 && p.k < 16384 && p.n >= 8192 && wide_tiles &&
      Launch<T, 4, RowTiles, 4, 1, 3, 2>(p, stream)) {
    return true;
  }
  // Q/K/V/gate with 8 rows 17.0 us (13.7), O 7.3 / 9.0 us (6.5 / 8.0), down 29.6 / 35.3 us (23.8 / 28.5).
  if (p.n % 32 == 0) return Launch<T, 8, RowTiles, 2, 1, 2>(p, stream);
  return Launch<T, 8, RowTiles, 1, 4, 2>(p, stream);
}

}  // namespace

bool LaunchDecodeGemv(const Params& p, cudaStream_t stream) {
  if (p.device_sm < 80 || p.m < 1 || p.m > 16 || p.n < 16 || p.n % 16 != 0 || p.k < 128 || p.k % 128 != 0 ||
      (reinterpret_cast<uintptr_t>(p.act) | reinterpret_cast<uintptr_t>(p.weight)) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(p.scales) % 2 != 0) {
    return false;
  }
  if (p.is_bf16) return p.m <= 8 ? LaunchRows<nv_bfloat16, 1>(p, stream) : LaunchRows<nv_bfloat16, 2>(p, stream);
  return p.m <= 8 ? LaunchRows<half, 1>(p, stream) : LaunchRows<half, 2>(p, stream);
}

}  // namespace onnxruntime::contrib::cuda::fp4_decode
