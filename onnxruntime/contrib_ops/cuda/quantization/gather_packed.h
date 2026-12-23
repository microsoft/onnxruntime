// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// Leave room for the scalar kernel's final 256-element loop increment.
inline constexpr int64_t kGatherPackedMaxK = std::numeric_limits<int>::max() - 256;
inline constexpr int64_t kGatherPackedMaxRows = std::numeric_limits<int>::max();

#ifdef USE_TRELLIS
struct GatherPackedTrellisParams {
  const uint8_t* data{nullptr};
  const void* indices{nullptr};
  bool indices_are_int64{false};
  const float* pre{nullptr};   // optional fp32 [K]
  const float* post{nullptr};  // optional fp32 [vocab_size]
  int64_t num_rows{0};
  int64_t vocab_size{0};
  int64_t k{0};
  int rate_code{0};
  bool had_in{false};
};

Status LaunchGatherPackedTrellisCuda(
    cudaStream_t stream,
    const GatherPackedTrellisParams& params,
    void* output,
    int output_dtype);
#endif

Status LaunchGatherPackedCuda(
    cudaStream_t stream,
    const uint8_t* data,
    const void* indices,
    bool indices_are_int64,
    void* output,
    int output_dtype,
    int64_t num_rows,
    int64_t vocab_size,
    int64_t k,
    int64_t row_bytes,
    int ggml_type);

template <typename T2, typename Tind>
class GatherPacked final : public CudaKernel {
 public:
  explicit GatherPacked(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t k_{0};
  int64_t ggml_type_{-1};
  int64_t row_bytes_{0};
  bool is_trellis_{false};
  // Input-side (column) Hadamard of a native EXL3 table; validated from trellis_desc at kernel creation.
  bool trellis_had_in_{false};
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
