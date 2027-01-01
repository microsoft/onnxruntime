// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Y = A * W for many rows with INT8 tensor cores: rows and weight columns are quantized to INT8 with one scale each,
// the INT32 sums stay in registers and are scaled and rounded once. This is the arithmetic of the W8A8 route of
// MatMulNBits (quantize_rows_to_int8, cuBLAS INT8 GEMM, dequantize_int32_gemm_output) with the same result bits,
// without writing the INT32 matrix to memory and reading it back.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace onnxruntime::llm::kernels::w8a8_prefill {

struct Params {
  const void* input;          // [num_rows, k], FP16 or BF16
  const uint8_t* weights;     // INT8 or INT4 weights in the SM80 interleaved layout of fpA_intB_gemv
  const void* weight_scales;  // [k / block_size, n], type of the input
  void* output;               // [num_rows, n], type of the input
  int num_rows;
  int n;
  int k;
  int block_size;
  int weight_bits;  // 4 or 8
  bool is_bf16;
  // With a consumer, every launch writes at most max_rows_per_launch rows to the start of the output, and consume() queues
  // the work that reads them before the next launch overwrites them. The weights are quantized once either way.
  int max_rows_per_launch = 0;
  std::function<void(int first_row, int num_rows)> consume;
};

constexpr size_t kAlignment = 32;  // of the input and the output

bool IsSupported(int n, int k, int block_size);

// Whether this build has code of the kernel for a CUDA device, which need not be the current one of the calling thread.
// Native code for sm_120a does not run on SM 12.1.
bool IsAvailable(int device);

// num_sms and integrated are those of cudaDeviceProp. The size stops growing when the INT8 copy of the rows reaches
// 32 MiB (8 MiB on integrated GPUs); more rows run in several launches.
size_t GetWorkspaceSize(int64_t num_rows, int n, int k, int num_sms, bool integrated);
void Launch(const Params& params, void* workspace, int num_sms, bool integrated, cudaStream_t stream);

}  // namespace onnxruntime::llm::kernels::w8a8_prefill
