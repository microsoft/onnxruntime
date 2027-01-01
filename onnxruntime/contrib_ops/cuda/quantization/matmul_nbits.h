// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

//
// This module define MatMulNBits operator, it is basically
// matmul float with right hand side being a 2-D matrix
// pre-packed and block-compacted into int4
//
#pragma once

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "core/common/parse_string.h"
#include "core/common/safeint.h"
#include "core/common/string_utils.h"
#include "core/framework/level1_memory_estimate.h"
#include "core/framework/workspace_input_shape.h"
#include "core/providers/cuda/cuda_kernel.h"
#include "core/providers/cuda/shared_inc/fpgeneric.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#if USE_FPA_INTB_GEMM
#include "contrib_ops/cuda/llm/fpA_intB_gemm_profiler.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/w8a8_prefill.h"
#endif
#include "contrib_ops/cuda/cuda_session_options.h"
#include "contrib_ops/cuda/quantization/matmul_nbits_workspace_estimate.h"
#include "contrib_ops/cuda/quantization/matmul_nbits_sm90_validation.h"
#include "contrib_ops/cuda/quantization/matmul_nbits_unaligned4.h"
#include "core/platform/env_var_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
using namespace onnxruntime::cuda;

// Environment variables to force the chunked dequant+GEMM path for testing.
// ORT_MATMULNBITS_FORCE_CHUNKED=1 bypasses the scratch-size and min-N guards.
// ORT_MATMULNBITS_CHUNK_SIZE overrides the default chunk size (32768).
constexpr const char* kForceChunkedEnvVar = "ORT_MATMULNBITS_FORCE_CHUNKED";
constexpr const char* kChunkSizeEnvVar = "ORT_MATMULNBITS_CHUNK_SIZE";
constexpr int64_t kDefaultChunkTargetRows = 32768;
constexpr size_t kMatMulNBitsLegacyScratchLimitBytes = 256 * 1024 * 1024;
constexpr int64_t kMatMulNBitsWeightNotPrepacked = 0;
constexpr int64_t kMatMulNBitsWeightPrepackedSm80 = 1;
constexpr int64_t kMatMulNBitsWeightPrepackedSm90 = 2;

struct MatMulNBitsLegacyWorkspacePlan {
  int64_t k_padded = 0;
  int64_t scratch_rows = 0;
  size_t workspace_bytes = 0;
  bool use_chunked = false;
};

inline std::optional<MatMulNBitsLegacyWorkspacePlan> ComputeMatMulNBitsLegacyWorkspacePlan(
    int64_t n, int64_t k, int64_t block_size, size_t element_size,
    bool can_chunk, bool force_chunked, int64_t chunk_target_rows) {
  if (n < 0 || k < 0 || block_size <= 0 || element_size == 0 ||
      chunk_target_rows <= 0) {
    return std::nullopt;
  }

  try {
    const int64_t k_padded = static_cast<int64_t>(
        ((SafeInt<int64_t>(k) + block_size - 1) / block_size) * block_size);
    const size_t full_workspace_bytes = static_cast<size_t>(
        SafeInt<size_t>(n) * SafeInt<size_t>(k_padded) * element_size);
    const int64_t minimum_n_for_chunking =
        static_cast<int64_t>(SafeInt<int64_t>(chunk_target_rows) * 2);
    const bool use_chunked =
        can_chunk &&
        (force_chunked ||
         (full_workspace_bytes > kMatMulNBitsLegacyScratchLimitBytes &&
          n > minimum_n_for_chunking));
    const int64_t scratch_rows = use_chunked ? chunk_target_rows : n;
    const size_t workspace_bytes = static_cast<size_t>(
        SafeInt<size_t>(scratch_rows) * SafeInt<size_t>(k_padded) * element_size);
    return MatMulNBitsLegacyWorkspacePlan{
        k_padded, scratch_rows, workspace_bytes, use_chunked};
  } catch (const OnnxRuntimeException&) {
    return std::nullopt;
  }
}

#if USE_FPA_INTB_GEMM
using onnxruntime::llm::kernels::cutlass_kernels::CutlassFpAIntBGemmRunner;
using onnxruntime::llm::kernels::weight_only::GemmDims;
using onnxruntime::llm::kernels::weight_only::GemmIdCore;
using onnxruntime::llm::kernels::weight_only::GemmPluginProfilerManager;
using onnxruntime::llm::kernels::weight_only::WeightOnlyGroupwiseQuantGemmPluginProfiler;
using GemmProfilerPtr = std::shared_ptr<WeightOnlyGroupwiseQuantGemmPluginProfiler>;
using WeightOnlyGemmRunnerPtr = std::shared_ptr<onnxruntime::llm::kernels::cutlass_kernels::CutlassFpAIntBGemmRunnerInterface>;

// Environment variable to enable/disable the fpA_intB path: unset/0/off to disable, other value to enable.
// This only affects nodes whose weights are NOT prepacked (see the constructor).
constexpr const char* kFpAIntBGemmOption = "ORT_FPA_INTB_GEMM";
constexpr const char* kFpAIntBGemvPairedKOption = "ORT_FPA_INTB_GEMV_PAIRED_K";
// Env fallback for kOrtSessionOptionsCudaDisableFpAIntBGemvTc.
constexpr const char* kDisableFpAIntBGemvTcEnvVar = "ORT_DISABLE_FPA_INTB_GEMV_TC";

// Env fallback for kOrtSessionOptionsCudaMatMulNBitsMChunkSize (max rows of A per fpA_intB launch).
constexpr const char* kMChunkSizeEnvVar = "ORT_MATMULNBITS_M_CHUNK_SIZE";
// M chunking applies only when the M x (N + K) profiler buffers (A and C) would exceed this size.
constexpr int64_t kMChunkMinBytes = 256 * 1024 * 1024;

// Large-M INT8 prefill: dequantize the prepacked weights into a scratch [N, K] matrix and run one cuBLAS GEMM instead
// of row-chunked CUTLASS mixed-input launches, which convert the weights again for every chunk. The session option
// ep.cuda.fpa_intb_dequant_gemm_min_m (else this env var) sets the minimum M that takes this path; 0 disables it. The
// default is tuned on Hopper only, so other architectures stay off unless it is set.
constexpr const char* kFpAIntBDequantGemmMinMEnvVar = "ORT_FPA_INTB_DEQUANT_GEMM_MIN_M";
constexpr int kFpAIntBDequantGemmDefaultMinM = 512;
constexpr int64_t kFpAIntBDequantGemmMaxScratchBytes = 256 * 1024 * 1024;

// INT4 weights take the same route in column slices of whole dequantization blocks (a multiple of this many columns),
// each sized to stay within kFpAIntBDequantGemmMaxScratchBytes, so any N is eligible.
constexpr int64_t kFpAIntBDequantInt4SliceAlign = 64;

// Columns per dequantized slice: all of N when the whole [N, K] copy fits the scratch cap (always the case for an
// eligible INT8 node), else the largest multiple of kFpAIntBDequantInt4SliceAlign that does.
inline int64_t FpAIntBDequantGemmSliceColumns(int64_t n, int64_t k, size_t element_size) {
  const int64_t row_bytes = k * static_cast<int64_t>(element_size);
  if (n * row_bytes <= kFpAIntBDequantGemmMaxScratchBytes) {
    return n;
  }
  const int64_t cols = kFpAIntBDequantGemmMaxScratchBytes / row_bytes / kFpAIntBDequantInt4SliceAlign *
                       kFpAIntBDequantInt4SliceAlign;
  return std::max<int64_t>(cols, kFpAIntBDequantInt4SliceAlign);
}

// Returns the configured minimum M for nodes that can use the path, else 0.
inline int ComputeFpAIntBDequantGemmMinM(
    int configured_min_m, int packing_sm, int64_t n, int64_t k, int64_t nbits, int64_t block_size,
    bool has_zero_points, bool has_bias, size_t element_size) {
  const bool group_ok = block_size >= 16 && (block_size & (block_size - 1)) == 0 && k % block_size == 0;
  const bool common = !has_zero_points && !has_bias && packing_sm == 80 && k % 64 == 0 && group_ok;
  const bool int8_ok = nbits == 8 && n % 16 == 0 &&
                       n * k * static_cast<int64_t>(element_size) <= kFpAIntBDequantGemmMaxScratchBytes;
  const bool int4_ok = nbits == 4 && n % kFpAIntBDequantInt4SliceAlign == 0 &&
                       (block_size == 32 || block_size == 64 || block_size == 128);
  return common && (int8_ok || int4_ok) ? configured_min_m : 0;
}

// SM12x/SM89 W8A8 INT8 Tensor Core prefill: quantize activation rows and weight columns to INT8 with one scale each.
// The option kOrtSessionOptionsCudaMatMulNBitsW8A8Prefill (else this env var) opts accuracy_level 0 nodes in;
// accuracy_level 4 nodes are always eligible, but 4-bit weights need the option value "2". kW8A8MinMEnvVar overrides
// the minimum M (512 on SM 12.0 and SM 8.9, else disabled).
constexpr const char* kW8A8PrefillEnvVar = "ORT_MATMUL_NBITS_W8A8_PREFILL";
constexpr const char* kW8A8MinMEnvVar = "ORT_FPA_INTB_W8A8_MIN_M";
constexpr int kW8A8DefaultMinM = 512;
// Rows of an activation="swiglu" product that are staged at a time, so that the [rows, N] product stays in the L2 cache.
constexpr int kW8A8SwiGluRows = 1024;
constexpr int64_t kW8A8MaxCBytes = 128 * 1024 * 1024;
constexpr int64_t kW8A8CublasMaxWeightElements = 128LL * 1024 * 1024;
constexpr int64_t kW8A8FusedMaxWeightElements = 512LL * 1024 * 1024;

inline bool IsW8A8WeightSizeSupported(int64_t n, int64_t k, int64_t max_weight_elements) {
  return n > 0 && k > 0 && n <= max_weight_elements / k;
}

inline bool CanUseW8A8Cublas(int64_t n, int64_t k, int64_t nbits, bool swiglu) {
  return nbits == 8 && !swiglu && IsW8A8WeightSizeSupported(n, k, kW8A8CublasMaxWeightElements);
}

inline int64_t MatMulNBitsW8A8SwiGluStagingRows(int64_t m) {
  return std::min<int64_t>(m, kW8A8SwiGluRows);
}

inline bool IsValidW8A8PrefillOption(const std::string& option) {
  return option.empty() || option == "0" || option == "1" || option == "2";
}

// On SM 12.x the products and the scaling run as one kernel that keeps the INT32 sums in registers (w8a8_prefill.h),
// with the result bits of the cuBLAS INT8 GEMM that "0" restores. 4-bit weights have no other W8A8 route.
constexpr const char* kW8A8FusedEnvVar = "ORT_FPA_INTB_W8A8_FUSED";
// Not inline: the kernel only exists in builds with ORT_ENABLE_SM120_KERNELS, which not every target that includes this
// header defines. Both answer for the CUDA device device_id with the compute capability device_sm, whatever device is
// current on the calling thread.
bool HasFusedW8A8Kernel(int device_id, int device_sm);
bool UseFusedW8A8(int device_id, int device_sm, int64_t n, int64_t k, int64_t block_size);

// Returns the minimum M of the W8A8 route for nodes whose attributes and device can take it, else 0. Shared by
// ComputeInternal and both workspace estimates so they agree on reachability.
inline int ComputeMatMulNBitsW8A8MinM(int min_m_env, int device_sm, int packing_sm, int64_t n, int64_t k,
                                      int64_t nbits, int64_t accuracy_level, const std::string& w8a8_prefill,
                                      bool fused, bool has_zero_points, bool has_bias, bool swiglu) {
  const int min_m = min_m_env >= 0 ? min_m_env : ((device_sm == 120 || device_sm == 89) ? kW8A8DefaultMinM : 0);
  // With |a|, |w| <= 127 the INT32 accumulator cannot overflow while K <= (2^31 - 1) / 127^2.
  constexpr int64_t kMaxK = std::numeric_limits<int32_t>::max() / (127 * 127);
  const bool accuracy_ok =
      accuracy_level == 4 || (accuracy_level == 0 && (w8a8_prefill == "1" || w8a8_prefill == "2"));
  const bool weights_ok = fused ? (nbits == 8 || (nbits == 4 && w8a8_prefill == "2")) &&
                                      IsW8A8WeightSizeSupported(n, k, kW8A8FusedMaxWeightElements)
                                : CanUseW8A8Cublas(n, k, nbits, swiglu);
  const bool supported = weights_ok && accuracy_ok && k <= kMaxK && !has_zero_points && !has_bias &&
                         packing_sm == 80 && n % 16 == 0 && k % 64 == 0;
  return supported ? min_m : 0;
}

// Rows of A per INT8 GEMM launch of the W8A8 route; the INT32 output chunk stays within kW8A8MaxCBytes.
inline int64_t MatMulNBitsW8A8ChunkRows(int64_t m, int64_t n) {
  const int64_t max_c_rows = std::max<int64_t>(256, kW8A8MaxCBytes / (n * static_cast<int64_t>(sizeof(int32_t))));
  return std::min(m, max_c_rows);
}

// Scratch of the W8A8 route for M rows with the cuBLAS GEMM: the row-major INT8 weights and scales plus one chunk of INT8
// activations, activation scales and INT32 output.
inline size_t MatMulNBitsW8A8CublasScratchBytes(int64_t m, int64_t n, int64_t k) {
  const auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t{255u}; };
  const size_t chunk_m = static_cast<size_t>(MatMulNBitsW8A8ChunkRows(m, n));
  return align256(static_cast<size_t>(n) * static_cast<size_t>(k)) + align256(static_cast<size_t>(n) * sizeof(float)) +
         align256(chunk_m * static_cast<size_t>(k)) + align256(chunk_m * sizeof(float)) +
         align256(chunk_m * static_cast<size_t>(n) * sizeof(int32_t));
}

// Scratch of the W8A8 route for M rows with the fused kernel; 0 in builds without it.
size_t MatMulNBitsW8A8FusedScratchBytes(int64_t m, int64_t n, int64_t k, const cudaDeviceProp& device_prop);

enum class W8A8Kernel {
  kNone,
  kFused,
  kCublas,
};

// The W8A8 kernel for one call, by the alignment of its tensors. fused is the result of UseFusedW8A8 for the node. The
// cuBLAS route reads A in 16-byte and writes Y in 8-byte vectors, while the fused kernel uses 32-byte vectors for both.
inline W8A8Kernel SelectW8A8Kernel(bool fused, int64_t nbits, int64_t n, int64_t k, bool swiglu,
                                   const void* a, const void* y) {
  const auto aligned = [](const void* p, size_t alignment) { return reinterpret_cast<uintptr_t>(p) % alignment == 0; };
  constexpr size_t kFusedAlignment = onnxruntime::llm::kernels::w8a8_prefill::kAlignment;
  if (fused && aligned(a, kFusedAlignment) && aligned(y, kFusedAlignment)) {
    return W8A8Kernel::kFused;
  }
  return CanUseW8A8Cublas(n, k, nbits, swiglu) && aligned(a, 16) && aligned(y, 8) ? W8A8Kernel::kCublas
                                                                                  : W8A8Kernel::kNone;
}

// Scratch that covers every kernel SelectW8A8Kernel can return for a node, for both workspace estimates: they do not
// know the alignment of the tensors.
inline size_t MatMulNBitsW8A8ScratchBytes(int64_t m, int64_t n, int64_t k, int64_t nbits, bool fused, bool swiglu,
                                          const cudaDeviceProp& device_prop) {
  return std::max(fused ? MatMulNBitsW8A8FusedScratchBytes(m, n, k, device_prop) : 0,
                  CanUseW8A8Cublas(n, k, nbits, swiglu) ? MatMulNBitsW8A8CublasScratchBytes(m, n, k) : 0);
}

// Opt-in FP8 prefill for INT4 nodes on SM 9.0 (kOrtSessionOptionsCudaMatMulNBitsFp8Prefill, else this env var): the
// rows that take the dequantize + cuBLAS route run as FP8 E4M3 cuBLASLt GEMMs instead, with power-of-two per-row
// activation and per-column weight scales applied to the FP32 sums (outer-vector scaling).
constexpr const char* kFp8PrefillEnvVar = "ORT_MATMUL_NBITS_FP8_PREFILL";
// Activation rows quantized at a time.
constexpr int64_t kFp8PrefillRowChunk = 8192;
constexpr size_t kFp8PrefillLtWorkspaceBytes = size_t{4} << 20;

// Scratch of the FP8 prefill route for M rows: one E4M3 column slice of the weights (the slice of the BF16/FP16 route)
// with its column scales and their inverses, one chunk of E4M3 activation rows with their scales, and the cuBLASLt
// workspace.
inline size_t MatMulNBitsFp8PrefillScratchBytes(int64_t m, int64_t n, int64_t k, size_t element_size) {
  const auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t{255u}; };
  const size_t slice = static_cast<size_t>(FpAIntBDequantGemmSliceColumns(n, k, element_size));
  const size_t rows = static_cast<size_t>(std::min(m, kFp8PrefillRowChunk));
  return align256(slice * static_cast<size_t>(k)) + 2 * align256(slice * sizeof(float)) +
         align256(rows * static_cast<size_t>(k)) + align256(rows * sizeof(float)) + kFp8PrefillLtWorkspaceBytes;
}

// Computes the prepack portion of the Level-1 estimate from model metadata only.
// Persistent bytes describe newly allocated packed weight/scale/zero-point
// destinations. An offline-prepacked weight is already a CUDA initializer and
// is reused in place, so its bytes remain in base initializer accounting.
// Temporary bytes describe the runtime weight-layout conversion scratch.
inline std::optional<Level1MemoryEstimate> ComputeMatMulNBitsPrepackMemoryEstimate(
    int64_t n, int64_t k, int64_t nbits, int64_t block_size,
    int64_t weight_prepacked, bool has_zero_points) {
  if (n <= 0 || k <= 0 ||
      (nbits != 2 && nbits != 4 && nbits != 8) ||
      block_size <= 0) {
    return std::nullopt;
  }

  try {
    const SafeInt<size_t> safe_n = n;
    const SafeInt<size_t> safe_k = k;
    const SafeInt<size_t> packed_weight_bytes = safe_n * safe_k / (8 / nbits);
    const SafeInt<size_t> k_blocks = (safe_k + (block_size - 1)) / block_size;
    const SafeInt<size_t> scale_bytes = safe_n * k_blocks * sizeof(uint16_t);

    Level1MemoryEstimate estimate;
    SafeInt<size_t> persistent_prepack_bytes =
        scale_bytes + (has_zero_points ? scale_bytes : SafeInt<size_t>(0));
    if (weight_prepacked == kMatMulNBitsWeightNotPrepacked) {
      persistent_prepack_bytes += packed_weight_bytes;
      constexpr size_t kPermutationMapBytes = 32 * sizeof(int32_t);
      estimate.initialization_scratch_bytes =
          static_cast<size_t>(packed_weight_bytes + kPermutationMapBytes);
    }
    estimate.persistent_prepack_bytes = static_cast<size_t>(persistent_prepack_bytes);

    return estimate;
  } catch (const OnnxRuntimeException&) {
    return std::nullopt;
  }
}

// Resolves a setting from the session config first (per-session, EP-agnostic), then the environment
// variable, else empty. Session config wins so a model/session can override a process-wide env var.
inline std::string ResolveFpAIntBConfigOrEnv(const OpKernelInfo& info, const char* config_key,
                                             const char* env_key) {
  const auto from_config = info.GetConfigOptions().GetConfigEntry(config_key);
  if (from_config.has_value()) {
    return *from_config;
  }
  return ParseEnvironmentVariableWithDefault<std::string>(env_key, "");
}

// Parses the fpA_intB enable flag. "on" enables the full fpA_intB path (the CUTLASS GEMM and, where
// supported, the GEMV decode kernel; they share one weight layout and cannot be split). Accepts
// (case-insensitive): "" / "0" / "off" -> disabled; otherwise, enabled (a non-zero numeric value
// still enables, for backward compatibility).
inline bool ParseFpAIntBEnabled(const std::string& value) {
  const std::string lowered = onnxruntime::utils::GetLowercaseString(onnxruntime::utils::TrimString(value));
  if (lowered.empty() || lowered == "0" || lowered == "off") {
    return false;
  }
  return true;
}

// Parses the fpA_intB M chunk size. Empty -> 0 (chunking disabled); otherwise a non-negative integer.
inline int ParseMatMulNBitsMChunkSize(const std::string& value) {
  const std::string trimmed = onnxruntime::utils::TrimString(value);
  if (trimmed.empty()) {
    return 0;
  }
  int chunk_size = 0;
  ORT_ENFORCE(TryParseStringWithClassicLocale(trimmed, chunk_size) && chunk_size >= 0,
              "Invalid MatMulNBits M chunk size '", value, "': expected a non-negative integer.");
  return chunk_size;
}

// The tactic profiler rounds M up to a power-of-two bucket, capped at kMaxProfileM. Keep limits below
// that cap on a bucket boundary so initial and lazy profiling cannot allocate scratch above the limit.
inline int64_t FpAIntBProfileSafeMCap(int64_t max_m) {
  if (max_m <= 0) {
    return 0;
  }
  constexpr int64_t kMaxProfileM = onnxruntime::llm::kernels::weight_only::kMaxProfileM;
  if (max_m >= kMaxProfileM) {
    return max_m;
  }
  int64_t profile_m = 1;
  while (profile_m <= max_m / 2) {
    profile_m *= 2;
  }
  return profile_m;
}

inline int64_t ComputeMatMulNBitsFpAIntBChunkMinRows(
    int64_t n, int64_t k, size_t element_size) {
  const int64_t profile_elements_per_row =
      static_cast<int64_t>(SafeInt<int64_t>(n) + k);
  const int64_t scratch_elements_limit =
      static_cast<int64_t>(kMChunkMinBytes / element_size);
  return FpAIntBProfileSafeMCap(
      scratch_elements_limit / std::max<int64_t>(1, profile_elements_per_row));
}

inline int64_t MatMulNBitsFpAIntBRowsPerLaunch(
    int64_t m, int m_chunk_size, int64_t m_chunk_min_rows,
    bool force_chunked) {
  const bool chunk =
      m_chunk_size > 0 && m > m_chunk_size &&
      (force_chunked || m > m_chunk_min_rows);
  return chunk ? m_chunk_size : m;
}

inline int64_t MatMulNBitsFpAIntBMaxRowsPerLaunch(
    int64_t max_m, int m_chunk_size, int64_t m_chunk_min_rows,
    bool force_chunked) {
  if (m_chunk_size <= 0) {
    return max_m;
  }

  const int64_t maximum_unchunked_rows =
      force_chunked ? m_chunk_size
                    : std::max<int64_t>(m_chunk_size, m_chunk_min_rows);
  return std::min(max_m, maximum_unchunked_rows);
}

// Architecture selector for fpA_intB packing and workspace sizing. Native SM90 weights need the
// Hopper layout and workspace formula; all non-Hopper kernels share the SM80 layout and workspace
// formula, including compact runners targeting SM75 or SM89.
inline int EffectiveFpAIntBWorkspaceSm(int device_sm, int64_t weight_prepacked) {
  return (device_sm == 90 && weight_prepacked == kMatMulNBitsWeightPrepackedSm90) ? 90 : 80;
}

// Single source of truth for the fpA_intB / CUTLASS weight-only-GEMM eligibility decision. Reads
// only node attributes + input-0 dtype + device SM (no kernel instance required). Called from BOTH
// the MatMulNBits constructor (to compute has_fpA_intB_gemm_) and EstimateMatMulNBitsMemory
// (Level 1), so the two can never disagree about whether a node takes the fpA_intB path. Returns
// true iff the node is eligible for the fpA_intB path.
//
// input0_elem_type is an onnx::TensorProto_DataType (FLOAT16 / BFLOAT16 are eligible; FLOAT is not).
// fpa_intb_option is the resolved ORT_FPA_INTB_GEMM / ep.cuda.fpa_intb_gemm flag (0 = off). A
// prepacked weight (weight_prepacked != 0) forces the fpA_intB path on regardless of the option.
bool CheckFpAIntBEligibility(int32_t input0_elem_type, int64_t N, int64_t K,
                             int64_t nbits, int64_t block_size,
                             int64_t weight_prepacked, bool has_zero_points, bool has_g_idx, bool has_bias,
                             int device_sm, int fpa_intb_option);

#endif

template <typename T>
class MatMulNBits final : public CudaKernel {
 public:
  MatMulNBits(const OpKernelInfo& info) : CudaKernel(info) {
    ORT_ENFORCE(Status::OK() == info.GetAttr<int64_t>("K", &K_));
    ORT_ENFORCE(Status::OK() == info.GetAttr<int64_t>("N", &N_));
    ORT_ENFORCE(Status::OK() == info.GetAttr<int64_t>("block_size", &block_size_));
    ORT_ENFORCE(Status::OK() == info.GetAttr<int64_t>("bits", &nbits_));
    accuracy_level_ = info.GetAttrOrDefault<int64_t>("accuracy_level", 0);
    ORT_ENFORCE(block_size_ > 0, "block_size must be greater than zero");
    // The op schema and matmul_nbits_helper::CheckInputs accept bits in {2, 4, 8}. Keep this in
    // lockstep with the widths the CUDA kernels actually implement: without it a node with an
    // unimplemented width is accepted and then read with the wrong stride, silently producing
    // garbage instead of failing.
    ORT_ENFORCE(nbits_ == 2 || nbits_ == 4 || nbits_ == 8,
                "MatMulNBits on the CUDA execution provider supports bits = 2, 4 or 8, but got bits = ", nbits_);

    constexpr int kInputIndexScale = 2;
    constexpr int kInputIndexZeroPoints = 3;
    constexpr int kInputIndexGroupIndex = 4;
    constexpr int kInputIndexBias = 5;

    has_zero_points_ = InputExists(info, kInputIndexZeroPoints);
    has_g_idx_ = InputExists(info, kInputIndexGroupIndex);
    has_bias_ = InputExists(info, kInputIndexBias);
    is_zero_points_scale_same_type_ = has_zero_points_ && GetInputElementType(info, kInputIndexZeroPoints) == GetInputElementType(info, kInputIndexScale);
    const std::string activation = info.GetAttrOrDefault<std::string>("activation", "");
    ORT_ENFORCE(activation.empty() || activation == "swiglu", "MatMulNBits: unsupported activation '", activation, "'");
    swiglu_ = activation == "swiglu";

    const Tensor* group_index_initializer = nullptr;
    group_index_is_initializer_ = has_g_idx_ &&
                                  info.TryGetConstantInput(kInputIndexGroupIndex, &group_index_initializer);
    sm_ = this->GetDeviceProp().major * 10 + this->GetDeviceProp().minor;

    force_chunked_ = ParseEnvironmentVariableWithDefault<int>(kForceChunkedEnvVar, 0) != 0;
    chunk_target_rows_ = ParseEnvironmentVariableWithDefault<int64_t>(kChunkSizeEnvVar, kDefaultChunkTargetRows);
    if (chunk_target_rows_ < 1) {
      chunk_target_rows_ = kDefaultChunkTargetRows;
    }

#if USE_FPA_INTB_GEMM
    const Tensor* constant_b = nullptr;
    b_is_constant_ = info.TryGetConstantInput(1, &constant_b);
    // The decode kernels may start, and load constant weights, while the preceding kernel still runs.
    programmatic_launch_ = sm_ >= 90 && ParseEnvironmentVariableWithDefault<int>("ORT_MATMUL_NBITS_PDL", 1) != 0 &&
                           onnxruntime::llm::kernels::fpA_intB_gemv::OverlapAvailable();
    // The prefetch hides the latency of the slow memory of an integrated GPU. With the memory of a discrete one it only
    // takes bandwidth from the kernels that still run. A K step has at least 64 elements, so K / 64 steps are all of them.
    const int prefetch_steps = ParseEnvironmentVariableWithDefault<int>(
        "ORT_MATMUL_NBITS_L2_PREFETCH", this->GetDeviceProp().integrated != 0 ? 4 : 0);
    prefetch_steps_ = static_cast<int>(std::min<int64_t>(std::max(prefetch_steps, 0), K_ / 64));
    weight_prepacked_ = info.GetAttrOrDefault<int64_t>("weight_prepacked", kMatMulNBitsWeightNotPrepacked);
    ORT_ENFORCE(weight_prepacked_ == kMatMulNBitsWeightNotPrepacked ||
                    weight_prepacked_ == kMatMulNBitsWeightPrepackedSm80 ||
                    weight_prepacked_ == kMatMulNBitsWeightPrepackedSm90,
                "weight_prepacked must be 0 (not prepacked), 1 (SM80 layout), or 2 (SM90 layout), but got ",
                weight_prepacked_);
    tensor_core_gemv_ = ReadCudaSessionOption(info, kOrtSessionOptionsCudaDisableFpAIntBGemvTc,
                                              kDisableFpAIntBGemvTcEnvVar, 0, 0, 1) == 0;
    const std::string wave_aware = info.GetConfigOptions()
                                       .GetConfigEntry(kOrtSessionOptionsCudaFpAIntBGemvWaveAware)
                                       .value_or("0");
    ORT_ENFORCE(wave_aware == "0" || wave_aware == "1",
                "Invalid MatMulNBits wave-aware GEMV option '", wave_aware, "': expected 0 or 1.");
    wave_aware_gemv_ = wave_aware == "1" && std::is_same_v<T, MLFloat16> && sm_ / 10 == 12 &&
                       nbits_ == 4 && !has_zero_points_ && FpAIntBPackingSmForKernel() == 80;
    const std::string short_gemm =
        ResolveFpAIntBConfigOrEnv(info, kOrtSessionOptionsCudaFpAIntBShortGemm, "ORT_FPA_INTB_SHORT_GEMM");
    ORT_ENFORCE(short_gemm.empty() || short_gemm == "0" || short_gemm == "1",
                "Invalid MatMulNBits short GEMM option '", short_gemm, "': expected 0 or 1.");
    const bool short_gemm_shape_ok = (std::is_same_v<T, BFloat16> || std::is_same_v<T, MLFloat16>) &&
                                     sm_ / 10 == 12 && nbits_ == 4 && block_size_ == 32 &&
                                     !has_zero_points_ && !has_g_idx_ && !has_bias_ &&
                                     FpAIntBPackingSmForKernel() == 80;
    short_gemm_ = short_gemm == "1" && short_gemm_shape_ok;
    short_gemm_auto_ = short_gemm.empty() && short_gemm_shape_ok;
    const std::string w8a8_prefill_opt =
        ResolveFpAIntBConfigOrEnv(info, kOrtSessionOptionsCudaMatMulNBitsW8A8Prefill, kW8A8PrefillEnvVar);
    ORT_ENFORCE(IsValidW8A8PrefillOption(w8a8_prefill_opt),
                "Invalid MatMulNBits W8A8 prefill option '", w8a8_prefill_opt, "': expected 0, 1 or 2.");
    w8a8_fused_ = UseFusedW8A8(this->GetDeviceId(), sm_, N_, K_, block_size_);
    w8a8_min_m_ = ComputeMatMulNBitsW8A8MinM(
        ParseEnvironmentVariableWithDefault<int>(kW8A8MinMEnvVar, -1), sm_, FpAIntBPackingSmForKernel(), N_, K_,
        nbits_, accuracy_level_, w8a8_prefill_opt, w8a8_fused_, has_zero_points_, has_bias_, swiglu_);
    const std::string fp8_prefill_opt =
        ResolveFpAIntBConfigOrEnv(info, kOrtSessionOptionsCudaMatMulNBitsFp8Prefill, kFp8PrefillEnvVar);
    ORT_ENFORCE(fp8_prefill_opt.empty() || fp8_prefill_opt == "0" || fp8_prefill_opt == "1",
                "Invalid MatMulNBits FP8 prefill option '", fp8_prefill_opt, "': expected 0 or 1.");
    // The route also needs the dequantize + cuBLAS route's conditions (dequant_gemm_min_m_ > 0), checked per call.
    fp8_prefill_ = fp8_prefill_opt == "1" && sm_ == 90 && nbits_ == 4 &&
                   (std::is_same_v<T, BFloat16> || std::is_same_v<T, MLFloat16>);
    m_chunk_size_ = ParseMatMulNBitsMChunkSize(ResolveFpAIntBConfigOrEnv(
        info, kOrtSessionOptionsCudaMatMulNBitsMChunkSize, kMChunkSizeEnvVar));
    m_chunk_size_ = static_cast<int>(FpAIntBProfileSafeMCap(m_chunk_size_));
    m_chunk_min_rows_ =
        ComputeMatMulNBitsFpAIntBChunkMinRows(N_, K_, sizeof(T));
    // Parsed for every node so that an invalid value fails the session before any profiling starts.
    const int dequant_gemm_min_m_option = ReadCudaSessionOption(
        info, kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, kFpAIntBDequantGemmMinMEnvVar,
        sm_ == 90 ? kFpAIntBDequantGemmDefaultMinM : 0, 0, std::numeric_limits<int>::max());
    if (weight_prepacked_ == kMatMulNBitsWeightPrepackedSm90) {
      // See matmul_nbits_sm90_validation.h / matmul_nbits.cc for the validation logic (extracted
      // into a pure function of (sm, block_size) so it can be unit-tested without a Hopper GPU).
      ValidateSm90PrepackedWeightSupport(sm_, block_size_);
    }

    if constexpr (std::is_same<T, MLFloat16>::value || std::is_same<T, BFloat16>::value) {
      const bool prepacked = weight_prepacked_ != kMatMulNBitsWeightNotPrepacked;
      // The enable flag (session config ep.cuda.fpa_intb_gemm, else ORT_FPA_INTB_GEMM env) only
      // chooses the path for weights that are NOT prepacked. A prepacked weight is already stored in
      // the fpA_intB layout, so the choice was made at export time and cannot be turned off here.
      const int fpa_intb_option =
          ParseFpAIntBEnabled(ResolveFpAIntBConfigOrEnv(
              info, kOrtSessionOptionsCudaFpAIntBGemm, kFpAIntBGemmOption))
              ? 1
              : 0;
      // Route the fpA_intB path decision through the single shared eligibility function so the
      // constructor and the Level-1 EstimateMatMulNBitsMemory estimate can never disagree.
      const bool fpa_intb_eligible = CheckFpAIntBEligibility(
          onnxruntime::utils::ToTensorProtoElementType<T>(), N_, K_, nbits_, block_size_,
          weight_prepacked_, has_zero_points_, has_g_idx_, has_bias_, sm_, fpa_intb_option);
      // CheckFpAIntBEligibility applies the build-specific quantization and bias restrictions.
      // g_idx/reorder is unsupported in both compact and full builds.
      if (fpa_intb_eligible) {
        // The CUTLASS GEMM and the GEMV decode kernel consume the same fpA_intB weight layout, so
        // enable GEMV whenever it is supported; a node cannot mix fpA_intB and legacy layouts.
        using onnxruntime::llm::kernels::fpA_intB_gemv::KernelType;
        KernelType cuda_kernel_type;
        if constexpr (std::is_same<T, MLFloat16>::value) {
          cuda_kernel_type = (nbits_ == 8)   ? KernelType::FP16Int8Groupwise
                             : (nbits_ == 4) ? KernelType::FP16Int4Groupwise
                                             : KernelType::FP16Int2Groupwise;
        } else if constexpr (std::is_same<T, BFloat16>::value) {
          cuda_kernel_type = (nbits_ == 8)   ? KernelType::BF16Int8Groupwise
                             : (nbits_ == 4) ? KernelType::BF16Int4Groupwise
                                             : KernelType::BF16Int2Groupwise;
        }
        const bool gemv_group_supported =
            FpAIntBGemvGroupSupported(sm_, std::is_same_v<T, BFloat16>, nbits_, block_size_);
        if (gemv_group_supported && onnxruntime::llm::kernels::fpA_intB_gemv::is_supported(
                                        sm_, FpAIntBPackingSmForKernel(), cuda_kernel_type)) {
          has_fpA_intB_gemv_ = true;
        }

        InitGemmProfiler(FpAIntBPackingSmForKernel());

        // Opt-in: let the tactic profiler also try the paired-K fp16 int4 GEMV for M = 5..8 ("1"), or use
        // only it ("force", for testing). Nodes that the kernel cannot run ignore both: it reads only the
        // SM80-interleaved layout and has no fused SwiGLU epilogue.
        if constexpr (std::is_same<T, MLFloat16>::value) {
          const int packing_sm = FpAIntBPackingSmForKernel();
          const std::string paired_option = ResolveFpAIntBConfigOrEnv(
              info, kOrtSessionOptionsCudaFpAIntBGemvPairedK, kFpAIntBGemvPairedKOption);
          const bool paired_eligible = has_fpA_intB_gemv_ && nbits_ == 4 && block_size_ == 32 &&
                                       !has_zero_points_ && !has_bias_ && !swiglu_ &&
                                       !(packing_sm >= 90 && packing_sm < 100);
          if (paired_eligible && ParseFpAIntBEnabled(paired_option)) {
            paired_gemv_mode_ =
                onnxruntime::utils::GetLowercaseString(onnxruntime::utils::TrimString(paired_option)) == "force" ? 2 : 1;
          }
          gemmProfiler_->setPairedGemvMode(paired_gemv_mode_);
        }

        // Initial profile M buckets from session config (ep.cuda.fpa_intb_profile_m) with
        // ORT_FPA_INTB_PROFILE_M env fallback; empty -> profiler uses its default bucket set.
        std::vector<int> profile_m = WeightOnlyGroupwiseQuantGemmPluginProfiler::ParseProfileMList(
            ResolveFpAIntBConfigOrEnv(info, kOrtSessionOptionsCudaFpAIntBProfileM,
                                      onnxruntime::llm::kernels::weight_only::kEnvProfileM));
        gemmProfiler_->setProfileMOverride(profile_m);
        {
          const std::string reuse = onnxruntime::utils::TrimString(ResolveFpAIntBConfigOrEnv(
              info, kOrtSessionOptionsCudaFpAIntBLargeMReuseMinM,
              onnxruntime::llm::kernels::weight_only::kEnvLargeMReuseMinM));
          int reuse_min_m = 0;
          ORT_ENFORCE(reuse.empty() || (TryParseStringWithClassicLocale(reuse, reuse_min_m) && reuse_min_m >= 0),
                      "Invalid ", kOrtSessionOptionsCudaFpAIntBLargeMReuseMinM, " value '", reuse,
                      "': expected a non-negative integer.");
          gemmProfiler_->setLargeMReuseMinM(reuse_min_m);
        }

        int max_m = profile_m.empty() ? onnxruntime::llm::kernels::weight_only::kDefaultProfileMaxM
                                      : profile_m.back();
        // Unchunked launches never exceed this many rows, so larger buckets are never looked up.
        if (m_chunk_size_ > 0) {
          const int64_t max_unchunked_m =
              force_chunked_ ? m_chunk_size_ : std::max<int64_t>(m_chunk_size_, m_chunk_min_rows_);
          gemmProfiler_->setMaxProfileM(static_cast<int>(
              std::min<int64_t>(max_unchunked_m, onnxruntime::llm::kernels::weight_only::kMaxProfileM)));
          max_m = static_cast<int>(std::min<int64_t>(max_m, max_unchunked_m));
        }
        RunGemmProfile(has_fpA_intB_gemv_, 1, max_m);
        has_fpA_intB_gemm_ = true;
        dequant_gemm_min_m_ = ComputeFpAIntBDequantGemmMinM(
            dequant_gemm_min_m_option, FpAIntBPackingSmForKernel(), N_, K_, nbits_, block_size_, has_zero_points_,
            has_bias_, sizeof(T));
        if (dequant_gemm_min_m_ > 0 || w8a8_min_m_ > 0) {
#ifdef BUILD_CUDA_EP_AS_PLUGIN
          graph_capture_enabled_ = onnxruntime::cuda::detail::GetCudaKernelAdapterRuntimeConfigForProvider(
                                       info.GetExecutionProvider())
                                       ->enable_cuda_graph;
#else
          graph_capture_enabled_ =
              static_cast<const CUDAExecutionProvider*>(info.GetExecutionProvider())->IsGraphCaptureEnabled();
#endif
        }
      }

      if (prepacked) {
#if USE_COMPACT_FPA_INTB_GEMM
        ORT_ENFORCE(has_fpA_intB_gemm_,
                    "This compact fpA_intB build supports prepacked weights for FP16/BF16 activations with "
                    "INT2 (block_size=64), INT4 or INT8 (block_size=32) weights; it requires scale-only "
                    "quantization without zero points, bias, or g_idx, the SM80 weight layout "
                    "(weight_prepacked=1), and compute capability "
                    "7.5 or later for FP16 (8.0 or later for BF16). Got bits=",
                    nbits_, ", block_size=", block_size_, ", N=", N_, ", K=", K_,
                    ", weight_prepacked=", weight_prepacked_, ", zero_points=", has_zero_points_,
                    ", g_idx=", has_g_idx_, ", bias=", has_bias_, ", sm=", sm_);
#else
        ORT_ENFORCE(has_fpA_intB_gemm_,
                    "weight_prepacked requires the fpA_intB path, but it is unsupported for this node "
                    "(check bits, block_size, N/K alignment, g_idx, and compute capability >= 7.5)");
#endif
        ORT_ENFORCE(weight_prepacked_ == RequiredWeightPrepackedFormat(),
                    "weight_prepacked=", weight_prepacked_, " does not match the format required by the selected fpA_intB kernel: ",
                    RequiredWeightPrepackedFormat());
      }
    } else {
      ORT_ENFORCE(weight_prepacked_ == kMatMulNBitsWeightNotPrepacked,
                  "weight_prepacked requires fp16 or bf16 input A so the CUDA fpA_intB path can consume input B");
    }

#ifndef NDEBUG
    printf("n=%d, k=%d, block_size=%d, bits=%d, zp_bits=%d, g_idx=%d, bias=%d, gemv=%d, gemm=%d\n",
           int(N_), int(K_), int(block_size_), int(nbits_),
           has_zero_points_ ? (is_zero_points_scale_same_type_ ? int(sizeof(T)) * 8 : int(nbits_)) : int(0),
           int(has_g_idx_ ? 1 : 0), int(has_bias_ ? 1 : 0),
           int(has_fpA_intB_gemv_), int(has_fpA_intB_gemm_));
#endif
#else
    const int64_t weight_prepacked = info.GetAttrOrDefault<int64_t>("weight_prepacked", static_cast<int64_t>(0));
    ORT_ENFORCE(weight_prepacked == 0,
                "weight_prepacked requires an ONNX Runtime build with onnxruntime_USE_FPA_INTB_GEMM=ON");
#endif
#if USE_FPA_INTB_GEMM
    // The fused epilogue needs every GEMV tile to cover whole blocks of 4 gate + 4 up columns. The SM80 layout
    // (interleave 4 for INT4) guarantees that for every tile; the SM90 layout (weight_prepacked=2, interleave 1) does not.
    ORT_ENFORCE(!swiglu_ || (has_fpA_intB_gemm_ && nbits_ == 4 && !has_bias_ && N_ % 8 == 0 &&
                             FpAIntBPackingSmForKernel() == 80),
                "MatMulNBits activation='swiglu' needs the fpA_intB path with INT4 weights in the SM80 layout "
                "(weight_prepacked 0 or 1), no bias and N a multiple of 8; got bits=",
                nbits_, ", N=", N_, ", bias=", has_bias_, ", weight_prepacked=", weight_prepacked_);
#else
    ORT_ENFORCE(!swiglu_, "MatMulNBits activation='swiglu' needs a CUDA build with the fpA_intB GEMM");
#endif
  }

  Status ComputeInternal(OpKernelContext* context) const override;
  Status PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc,
                 bool& is_packed, PrePackedWeights* prepacked_weights) override;

#ifndef BUILD_CUDA_EP_AS_PLUGIN
  // Bounds the constructed fpA_intB or legacy route, including resolved chunking and large-M INT8 dequantization.
  // The plugin hierarchy still inherits the adapter's unbridged default declaration.
  Status DeclareWorkspaceRequirements(
      gsl::span<const WorkspaceInputShape> input_shapes,
      /*out*/ InlinedVector<WorkspaceRequirement>& requirements) const override;
#endif

#if USE_FPA_INTB_GEMM
  // TEST INSTRUMENTATION ONLY - not a runtime API. Records the workspace size requested by the most
  // recent ComputeInternal() call (zero when it requested none) so a test can verify the Level-2
  // estimate against the real runtime request. This atomic is not correlated to a specific Run() when
  // concurrent Run()s share one kernel instance; it is only meant for this pilot's single-threaded
  // tests. Do not build anything on top of it.
  //
  // Every ComputeInternal() invocation first stores zero. The CUTLASS GEMM branch and the large-M
  // dequantize branch replace it with the requested byte count; all early-return and no-workspace
  // paths therefore remain zero.
  size_t LastComputeWorkspaceBytes() const { return last_compute_workspace_bytes_.load(std::memory_order_relaxed); }
#endif

 private:
#if USE_FPA_INTB_GEMM
  int FpAIntBPackingSmForKernel() const;
  int64_t RequiredWeightPrepackedFormat() const;

  // Bytes of the dequantized [N, K] weight copy (one column slice of it for INT4) used by the large-M route.
  size_t DequantGemmScratchBytes() const {
    return static_cast<size_t>(FpAIntBDequantGemmSliceColumns(N_, K_, sizeof(T))) * static_cast<size_t>(K_) *
           sizeof(T);
  }

  // The large-M route as FP8 E4M3 GEMMs (fp8_prefill_). Sets `done` when it wrote the output; leaves it unset when the
  // arguments or cuBLASLt do not support one of its launches. The output may then be partly written, so the caller
  // computes all of it on the BF16/FP16 route.
  Status ComputeFp8Prefill(OpKernelContext* ctx, const void* a_data, void* out_data, int m, int n, int k,
                           const void* weight, int chunk_m, bool& done) const;

  // Whether nothing earlier in the stream writes the weights and scales that the fpA_intB kernels read, which are
  // ORT-owned packed buffers or constant initializers. Only then may a kernel load them before it waits for the
  // previous one.
  bool HasConstantWeights() const { return (is_prepacked_weight_ || b_is_constant_) && is_prepacked_scale_; }

  // How the GEMV kernels may overlap the previous kernel of the stream.
  void SetOverlap(onnxruntime::llm::kernels::fpA_intB_gemv::Params& params) const {
    params.programmatic_launch = programmatic_launch_;
    params.constant_weights = HasConstantWeights();
    params.prefetch_steps = prefetch_steps_;
  }

  int64_t FpAIntBRowsPerLaunch(int64_t m) const {
    return MatMulNBitsFpAIntBRowsPerLaunch(
        m, m_chunk_size_, m_chunk_min_rows_, force_chunked_);
  }

  void InitGemmProfiler(int sm);
  void RunGemmProfile(bool hasWeightOnlyCudaKernel, int min_m, int max_m);

  Status PrePack_B(const Tensor& tensor, AllocatorPtr alloc, cudaStream_t stream, bool& is_packed);
  Status PrePack_Scale(const Tensor& tensor, AllocatorPtr alloc, cudaStream_t stream);
  // Clears fp8_prefill_ if a weight column's scale could overflow the FP32 sums: cuBLASLt multiplies them by the column
  // scales before the row scales, so a finite output may pass through an infinite intermediate.
  Status CheckFp8PrefillScales(cudaStream_t stream);
  Status PrePack_ZeroPoint(const Tensor& tensor, AllocatorPtr alloc, cudaStream_t stream);
#endif

  int64_t K_;
  int64_t N_;
  int64_t block_size_;
  int64_t nbits_;
  // MatMulNBits accuracy_level: 4 permits INT8 activations without a session opt-in.
  int64_t accuracy_level_{0};
  bool fp_a_int_b_debug_{ParseEnvironmentVariableWithDefault<int>("ORT_FPA_INTB_DEBUG", 0) != 0};
  // Minimum M for the W8A8 INT8 prefill path (see ComputeMatMulNBitsW8A8MinM); 0 = not used by this node.
  int w8a8_min_m_{0};
  bool w8a8_fused_{false};  // see UseFusedW8A8
  // ep.cuda.matmul_nbits_fp8_prefill resolved with the device and type conditions (see kFp8PrefillEnvVar).
  bool fp8_prefill_{false};
  // Index of the FP8 GEMM launch of a run that is treated as declined by cuBLASLt; -1 for none.
  int fp8_prefill_declined_launch_for_test_{
      ParseEnvironmentVariableWithDefault<int>("ORT_TEST_ONLY_MATMUL_NBITS_FP8_PREFILL_DECLINED_LAUNCH", -1)};
  int sm_{0};
  bool column_wise_quant_blk_{true};

  bool has_g_idx_{false};
  bool group_index_is_initializer_{false};
  mutable std::mutex group_index_validation_mutex_;
  mutable std::atomic<bool> is_group_index_validated_{false};
  bool has_bias_{false};
  bool has_zero_points_{false};
  // activation = "swiglu": the N columns alternate blocks of 4 gate and 4 up columns and the output is [M, N / 2].
  bool swiglu_{false};
  bool is_zero_points_scale_same_type_{false};
  bool force_chunked_{false};
  int64_t chunk_target_rows_{kDefaultChunkTargetRows};
  bool unaligned4_fast_path_{
      ParseUnaligned4FastPathEnabled(ParseEnvironmentVariableWithDefault<std::string>(kUnaligned4FastPathEnvVar, ""))};
  Unaligned4DispatchLog unaligned4_log_;

#if USE_FPA_INTB_GEMM
  bool has_fpA_intB_gemv_{false};
  // 0 = off, 1 = paired-K GEMV is an extra profiler tactic, 2 = it is the only GEMV/GEMM tactic for M = 8.
  int paired_gemv_mode_{0};
  bool has_fpA_intB_gemm_{false};
  bool wave_aware_gemv_{false};
  // kOrtSessionOptionsCudaFpAIntBShortGemm resolved with the shape and device conditions it needs.
  bool short_gemm_{false};
  bool short_gemm_auto_{false};
  bool tensor_core_gemv_{true};
  bool programmatic_launch_{false};
  int prefetch_steps_{0};
  int64_t weight_prepacked_{kMatMulNBitsWeightNotPrepacked};
  // Max rows of A per fpA_intB launch; 0 disables M chunking.
  int m_chunk_size_{0};
  // M above this is large enough for chunking to pay off (see kMChunkMinBytes).
  int64_t m_chunk_min_rows_{0};
  // Minimum M for the dequantize + cuBLAS GEMM path (see kFpAIntBDequantGemmMinMEnvVar); 0 = not used by this node.
  int dequant_gemm_min_m_{0};
  // Scratch-based prefill routes must tune the capture-compatible CUTLASS buckets during warmup.
  bool graph_capture_enabled_{false};

  bool is_prepacked_weight_{false};
  // B is a constant initializer, so no kernel earlier in the stream writes it.
  bool b_is_constant_{false};
  bool is_prepacked_scale_{false};
  bool short_scales_{false};  // fpA_intB_gemv::Params::short_scales
  bool is_prepacked_zero_point_{false};

  WeightOnlyGemmRunnerPtr weightOnlyGemmRunner_{nullptr};
  mutable GemmProfilerPtr gemmProfiler_{nullptr};
  GemmIdCore gemmId_{};

  IAllocatorUniquePtr<void> fpA_intB_weight_buffer_;
  IAllocatorUniquePtr<void> fpA_intB_scale_buffer_;
  IAllocatorUniquePtr<void> fpA_intB_zero_buffer_;

  // TEST INSTRUMENTATION ONLY (see LastComputeWorkspaceBytes above).
  mutable std::atomic<size_t> last_compute_workspace_bytes_{0};
#endif
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
