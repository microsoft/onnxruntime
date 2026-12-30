// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#ifdef USE_TRELLIS
#include "contrib_ops/cpu/quantization/trellis_quant.h"
#endif
#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// Leave room for the largest (32-column) decode tile.
inline constexpr int64_t kMatMulPackedMaxDimension = std::numeric_limits<int>::max() - 31;
inline constexpr int kMatMulPackedPrefillNTile = 4096;
inline constexpr int kMatMulPackedPrefillMTile = 128;
inline constexpr int kMatMulPackedBf16TcMinN = 65536;

inline constexpr int kMatMulPackedSm90SplitKMaxN = 16384;

inline constexpr int GetMatMulPackedSm90SplitK(int64_t k, int64_t n) {
  if (n <= 0 || n > kMatMulPackedSm90SplitKMaxN || k < 1024) return 1;
  const int64_t n_tiles = (n + 63) / 64;
  // Keep the grid within one 528-CTA Hopper wave and at least 512 K elements per split.
  const int64_t max_by_wave = 528 / n_tiles;
  const int64_t max_by_k = k / 512;
  const int64_t splits = max_by_wave < max_by_k ? max_by_wave : max_by_k;
  return static_cast<int>(splits < 16 ? splits : 16);
}

struct MatMulPackedParams {
  const uint8_t* b_data{nullptr};
  const float* global_scale{nullptr};
  bool allow_unrounded_gemv{false};
  // B is a constant initializer: a kernel launched with programmatic dependent launch may read it before it waits for
  // the producer of A.
  bool b_is_constant{false};
  int k{0};
  int n{0};
  int64_t row_bytes{0};
  int ggml_type{0};
  int activation_type{0};
  float softcap{0.0f};
  bool output_float{false};
  bool bf16_tc_supported{false};
  bool sm90_wgmma_supported{false};
  bool fp32_prefill{false};
  bool is_bf16{false};
  int l2_cache_bytes{0};
  int sm_arch{0};
  bool deterministic{false};
  bool q8_w8a8_prefill{false};
  bool is_capturing{false};
  // Fused input FastWalshHadamard (input_hadamard_block_size == 1024) applied by the PTQ1_0 fast-path quantizers;
  // signs may be null. Other paths receive an already-transformed A and leave these unset.
  int input_hadamard_block{0};
  const float* input_hadamard_signs{nullptr};
};

#ifdef USE_TRELLIS
struct MatMulPackedTrellisParams {
  const uint8_t* codes{nullptr};
  const float* pre{nullptr};
  const float* post{nullptr};
  int k{0};
  int n{0};
  int rate_code{0};
  bool is_cptc{false};
  bool had_in{false};
  bool had_out{false};
  int activation_type{0};
  float softcap{0.0f};
  bool output_float{false};
  int sm_count{1};
  int sm_arch{80};
};
#endif

Status StageMatMulPackedHostInput(cudaStream_t stream, const uint32_t* ready,
                                  const void* host_input, void* device_input, size_t bytes);

Status GetMatMulPackedBf16KernelSupport(int device_id, bool& supported, bool* sm90_wgmma_supported = nullptr);

Status GetMatMulPackedWorkspaceBytes(const MatMulPackedParams& params, int64_t m, size_t& workspace_bytes);

#ifdef USE_TRELLIS
Status GetMatMulPackedTrellisKernelSupport(int device_id, bool& supported);
Status GetMatMulPackedTrellisWorkspaceBytes(const MatMulPackedTrellisParams& params, int64_t m, size_t& workspace_bytes);
#endif

Status LaunchMatMulPackedCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedParams& params,
    void* scratch_w,
    void* y,
    int64_t m);

#ifdef USE_TRELLIS
Status LaunchMatMulPackedTrellisCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedTrellisParams& params,
    void* scratch_w,
    size_t scratch_bytes,
    void* y,
    int64_t m);
#endif

template <typename T>
class MatMulPacked final : public CudaKernel {
 public:
  explicit MatMulPacked(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t k_{0};
  int64_t n_{0};
  int64_t ggml_type_{-1};
  int activation_type_{0};
  float softcap_{0.0f};
  int64_t output_dtype_{0};
  bool bf16_tc_supported_{false};
  bool sm90_wgmma_supported_{false};
  bool allow_unrounded_gemv_{false};
  bool q8_w8a8_prefill_{false};
  bool b_is_constant_{false};
  bool is_trellis_{false};
  int64_t input_hadamard_block_size_{0};
  float input_hadamard_inv_sqrt_{1.0f};
#ifdef USE_TRELLIS
  trellis_quant::TrellisDesc trellis_desc_{};
#endif
};

#ifdef USE_TRELLIS
inline constexpr int kMaxTrellisGroupMembers = 8;

struct MatMulPackedGroupMember {
  const uint8_t* codes{nullptr};
  const float* pre{nullptr};
  const float* post{nullptr};
  int n{0};
  int rate_code{0};
  bool is_cptc{false};
  bool had_in{false};
  bool had_out{false};
  int output_index{0};
  int col_offset{0};
  int out_stride{0};
  int activation_type{0};
};

struct MatMulPackedGroupParams {
  int k{0};
  int count{0};
  int sm_count{1};
  int sm_arch{80};
  MatMulPackedGroupMember members[kMaxTrellisGroupMembers]{};
};

Status GetMatMulPackedGroupWorkspaceBytes(
    const MatMulPackedGroupParams& params, int64_t m, size_t& workspace_bytes);

Status LaunchMatMulPackedGroupCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedGroupParams& params,
    void* scratch_w,
    size_t scratch_bytes,
    void* const* outputs,
    int64_t m);

template <typename T>
class MatMulPackedGroup final : public CudaKernel {
 public:
  explicit MatMulPackedGroup(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  struct MemberMeta {
    int n{0};
    int64_t packed_type{0};
    int rate_code{0};
    bool had_in{false};
    bool had_out{false};
    int input_b{0};
    int input_pre{-1};
    int input_post{-1};
    bool b_is_constant{false};
    int64_t expected_rb{0};
    int output_index{0};
    int col_offset{0};
    int activation_type{0};
  };

  int64_t k_{0};
  int count_{0};
  int num_outputs_{0};
  std::array<MemberMeta, kMaxTrellisGroupMembers> members_{};
  std::array<int64_t, kMaxTrellisGroupMembers> output_cols_{};
};
#endif

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
