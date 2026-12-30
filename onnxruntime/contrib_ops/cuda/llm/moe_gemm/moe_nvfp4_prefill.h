// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace onnxruntime::llm::kernels::moe_nvfp4_prefill {

constexpr size_t kWeightAlignment = 32;  // required of the weight and block scale pointers
constexpr size_t kInputAlignment = 16;   // required of the input

// Fused NVFP4 x NVFP4 experts for the QMoE prompt path on SM 12.0 and 12.1.
//
// The grouped-GEMM path quantizes the tokens, copies them to their experts and runs FC1, SwiGLU + quantize and FC2 in
// separate kernels that pass full-size tensors through device memory. Here one thread block computes FC1, SwiGLU and
// FC2 of an expert for up to 64 routes. It reads the quantized tokens without a copy per expert and keeps the activation
// in shared memory. The rounding points are those of the grouped-GEMM path (FC1 output and activation rounded to the
// activation type, one MMA chain over K in ascending order), so both paths produce the same bits.
struct Params {
  const void* input{};                          // [num_rows, hidden_size], BFLOAT16 or FLOAT16
  bool is_fp16{};                               // activation type: FLOAT16 when true, else BFLOAT16
  const uint8_t* fc1_weights{};                 // [num_experts, 2 * inter_size, hidden_size / 2], row-major E2M1, even K in the low nibble
  const uint8_t* fc1_scales{};                  // [num_experts, 2 * inter_size, hidden_size / 16], row-major E4M3
  const float* fc1_global_scales{};             // [num_experts]
  const uint8_t* fc2_weights{};                 // [num_experts, hidden_size, inter_size / 2]
  const uint8_t* fc2_scales{};                  // [num_experts, hidden_size, inter_size / 16]
  const float* fc2_global_scales{};             // [num_experts]
  const int64_t* expert_first_route{};          // [num_experts + 1]
  const int* permuted_row_to_unpermuted_row{};  // [num_rows * top_k], values are rank * num_rows + row
  void* expert_output{};                        // [num_rows * top_k, hidden_size], activation type, in permuted route order
  int64_t num_rows{};
  int hidden_size{};
  int inter_size{};
  int num_experts{};
  int top_k{};
};

constexpr int kTileRoutes = 64;    // routes per tile, the N side of the MMA
constexpr int kUnitsPerWarp = 32;  // weight rows a warp computes at a time, the M side of the MMA
constexpr int kStepValues = 64;    // K values per MMA
constexpr int kBlockValues = 16;   // K values per NVFP4 block scale
constexpr int kStageSteps = 4;     // K steps per weight load: 256 codes, one 128-byte line of a weight row
constexpr int kStageValues = kStageSteps * kStepValues;
constexpr int kLineBytes = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

constexpr int kMaxSharedMemoryBytes = 101376;  // the per-block limit of SM 12.0 and 12.1

// Shared memory of a thread block: the quantized rows of its routes, the quantized activation (one K step of FC2 per 64
// units) and a transpose buffer of one K step x 8 rows x 4 steps per warp.
__host__ __device__ constexpr int RowScaleOffset(int hidden_size) { return kTileRoutes * hidden_size / 2; }
__host__ __device__ constexpr int ActivationOffset(int hidden_size) {
  return RowScaleOffset(hidden_size) + kTileRoutes * hidden_size / kBlockValues;
}
__host__ __device__ constexpr int ActivationScaleOffset(int hidden_size, int inter_size) {
  return ActivationOffset(hidden_size) + kTileRoutes * inter_size / 2;
}
__host__ __device__ constexpr int TransposeOffset(int hidden_size, int inter_size) {
  return ActivationScaleOffset(hidden_size, inter_size) + kTileRoutes * inter_size / kBlockValues;
}
constexpr int kTransposeBytes = 8 * kLineBytes;
constexpr int SharedMemoryBytes(int hidden_size, int inter_size) {
  return TransposeOffset(hidden_size, inter_size) + kWarps * kTransposeBytes;
}

// Whether the fused kernels can take a call on a device of compute capability `sm`. `has_image`: the provider has code of
// the kernels for that device. A build can lack it, because sm_120a code runs on SM 12.0 only, sm_121a code on SM 12.1
// only, and sm_120f code on both. SwiGLU must be interleaved with alpha 1, beta 0 and no limit, without expert biases;
// the caller checks those.
constexpr bool IsSupported(int sm, bool has_image, int64_t num_rows, int64_t hidden_size, int64_t inter_size,
                           int64_t num_experts, int64_t top_k) {
  constexpr int64_t kStagePairValues = 2 * kStageValues;  // block scales are loaded for two stages at a time
  constexpr int64_t kMaxRoutes = 1 << 24;
  return (sm == 120 || sm == 121) && has_image && num_rows > 0 && top_k > 0 && num_experts > 0 && num_experts <= 4096 &&
         num_rows <= kMaxRoutes / top_k && hidden_size > 0 && hidden_size <= 8192 && hidden_size % (4 * kStagePairValues) == 0 &&
         inter_size > 0 && inter_size <= 8192 && inter_size % kStagePairValues == 0 &&
         SharedMemoryBytes(static_cast<int>(hidden_size), static_cast<int>(inter_size)) <= kMaxSharedMemoryBytes;
}

// Whether the driver finds code of the fused kernels for the current device. The answer holds for the native NVFP4 grouped
// GEMM too, which the build compiles for the same targets.
bool HasImage(bool is_fp16);

// IsSupported for the current device.
bool CanLaunch(int sm, bool is_fp16, int64_t num_rows, int64_t hidden_size, int64_t inter_size, int64_t num_experts,
               int64_t top_k);

// Bytes of device scratch (quantized rows and the tile list) for num_rows tokens.
size_t GetWorkspaceSize(int64_t num_rows, int64_t hidden_size, int64_t num_experts, int64_t top_k);

// Launches the kernels on stream. workspace must be 256-byte aligned and hold GetWorkspaceSize bytes.
void Launch(const Params& params, void* workspace, cudaStream_t stream);

}  // namespace onnxruntime::llm::kernels::moe_nvfp4_prefill
