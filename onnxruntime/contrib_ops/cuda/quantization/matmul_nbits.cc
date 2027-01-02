// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/quantization/matmul_nbits.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <corecrt_startup.h>
#endif

#include "core/common/status.h"
#include "core/common/float16.h"
#include "core/providers/cpu/math/matmul_helper.h"
#include "core/providers/cuda/cuda_type_conversion.h"
#include "contrib_ops/cuda/utils/dump_cuda_tensor.h"
#include "contrib_ops/cpu/utils/dump_tensor.h"
#include "contrib_ops/cuda/quantization/matmul_nbits.cuh"
#include "contrib_ops/cuda/quantization/dequantize_blockwise.cuh"
#if USE_FPA_INTB_GEMM
#include "contrib_ops/cuda/llm/fpA_intB_gemm/fpA_intB_gemm.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemm_adaptor.h"
#include "contrib_ops/cuda/math/swiglu_impl.h"
#include "contrib_ops/cuda/llm/common/tma_gemv.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemm_preprocessors.h"
#include "contrib_ops/cuda/llm/common/cuda_runtime_utils.h"
#include "contrib_ops/cuda/quantization/matmul_nbits_fp8_prefill.h"
#include "contrib_ops/cuda/quantization/matmul_nbits_sm90_validation.h"
#include "contrib_ops/cuda/quantization/matmul_nbits_tactic_cache.h"
#endif
#include "contrib_ops/cuda/llm/common/logger.h"
#include "contrib_ops/cpu/quantization/matmul_nbits_helper.h"

constexpr int MatMulNBits_Input_B = 1;
constexpr int MatMulNBits_Input_Scale = 2;
constexpr int MatMulNBits_Input_ZeroPoint = 3;

namespace onnxruntime {
namespace contrib {
namespace cuda {
using namespace onnxruntime::cuda;

#if USE_FPA_INTB_GEMM
bool HasFusedW8A8Kernel([[maybe_unused]] int device_id, [[maybe_unused]] int device_sm) {
#if defined(ORT_ENABLE_SM120_KERNELS)
  return device_sm / 10 == 12 && onnxruntime::llm::kernels::w8a8_prefill::IsAvailable(device_id);
#else
  return false;
#endif
}

bool UseFusedW8A8([[maybe_unused]] int device_id, [[maybe_unused]] int device_sm, [[maybe_unused]] int64_t n,
                  [[maybe_unused]] int64_t k, [[maybe_unused]] int64_t block_size) {
#if defined(ORT_ENABLE_SM120_KERNELS)
  return n <= std::numeric_limits<int>::max() && k <= std::numeric_limits<int>::max() &&
         onnxruntime::llm::kernels::w8a8_prefill::IsSupported(static_cast<int>(n), static_cast<int>(k),
                                                              static_cast<int>(block_size)) &&
         ParseEnvironmentVariableWithDefault<int>(kW8A8FusedEnvVar, 1) != 0 &&
         HasFusedW8A8Kernel(device_id, device_sm);
#else
  return false;
#endif
}

size_t MatMulNBitsW8A8FusedScratchBytes([[maybe_unused]] int64_t m, [[maybe_unused]] int64_t n,
                                        [[maybe_unused]] int64_t k,
                                        [[maybe_unused]] const cudaDeviceProp& device_prop) {
#if defined(ORT_ENABLE_SM120_KERNELS)
  return onnxruntime::llm::kernels::w8a8_prefill::GetWorkspaceSize(
      m, static_cast<int>(n), static_cast<int>(k), device_prop.multiProcessorCount, device_prop.integrated != 0);
#else
  return 0;
#endif
}
#endif  // USE_FPA_INTB_GEMM

namespace {

#if ORT_MATMUL_NBITS_FP8_PREFILL

// Largest power of two (at most 256) that divides the address: cuBLASLt picks algorithms for the alignments it is told.
uint32_t PointerAlignment(const void* p) {
  const auto v = reinterpret_cast<uintptr_t>(p);
  return v == 0 ? 256u : static_cast<uint32_t>(std::min<uintptr_t>(v & (~v + 1), 256));
}

struct Fp8GemmShape {
  int device, rows, cols, k, ldd;
  cudaDataType_t out_type;
  uint32_t a_align, d_align;
  bool operator==(const Fp8GemmShape& o) const {
    return device == o.device && rows == o.rows && cols == o.cols && k == o.k && ldd == o.ldd &&
           out_type == o.out_type && a_align == o.a_align && d_align == o.d_align;
  }
};

// cuBLASLt heuristic results of the FP8 prefill GEMMs, shared by all nodes (a query costs more than a small GEMM);
// nullopt records a shape without an algorithm.
std::mutex& Fp8GemmAlgoMutex() {
  static std::mutex mutex;
  return mutex;
}
std::vector<std::pair<Fp8GemmShape, std::optional<cublasLtMatmulAlgo_t>>>& Fp8GemmAlgos() {
  static std::vector<std::pair<Fp8GemmShape, std::optional<cublasLtMatmulAlgo_t>>> algos;
  return algos;
}

// d[r * ldd + c] = a_scale[r] * w_scale[c] * sum_j a8[r * k + j] * w8[c * k + j] for r < rows and c < cols: E4M3
// operands, FP32 sums, out_type output (cuBLASLt outer-vector scaling). Leaves `ran` false without launching when
// cuBLASLt rejects the scale mode or has no algorithm for the shape.
Status RunFp8OuterVecGemm(cublasLtHandle_t lt, cudaDataType_t out_type, const uint8_t* w8, const float* w_scale,
                          const uint8_t* a8, const float* a_scale, void* d, int cols, int rows, int k, int ldd,
                          void* workspace, size_t workspace_bytes, cudaStream_t stream, bool& ran) {
  ran = false;
  int device = 0;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&device));
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t w_layout = nullptr;
  cublasLtMatrixLayout_t a_layout = nullptr;
  cublasLtMatrixLayout_t d_layout = nullptr;
  cublasLtMatmulPreference_t preference = nullptr;
  auto release = gsl::finally([&]() {
    if (preference != nullptr) cublasLtMatmulPreferenceDestroy(preference);
    if (d_layout != nullptr) cublasLtMatrixLayoutDestroy(d_layout);
    if (a_layout != nullptr) cublasLtMatrixLayoutDestroy(a_layout);
    if (w_layout != nullptr) cublasLtMatrixLayoutDestroy(w_layout);
    if (op != nullptr) cublasLtMatmulDescDestroy(op);
  });
  // Column-major view: D^T [cols, rows] = op(W8) * A8^T, with W8 [cols][k] read transposed.
  const cublasOperation_t transa = CUBLAS_OP_T;
  const cublasOperation_t transb = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t outer = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
  const auto set = [&](cublasLtMatmulDescAttributes_t attr, const void* value, size_t bytes) {
    return cublasLtMatmulDescSetAttribute(op, attr, value, bytes) == CUBLAS_STATUS_SUCCESS;
  };
  const bool described =
      cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
      set(CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) &&
      set(CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)) &&
      set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &outer, sizeof(outer)) &&
      set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &outer, sizeof(outer)) &&
      set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale, sizeof(w_scale)) &&
      set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale, sizeof(a_scale)) &&
      cublasLtMatrixLayoutCreate(&w_layout, CUDA_R_8F_E4M3, k, cols, k) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_8F_E4M3, k, rows, k) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&d_layout, out_type, cols, rows, ldd) == CUBLAS_STATUS_SUCCESS;
  if (!described) {
    return Status::OK();
  }
  const Fp8GemmShape shape{device, rows, cols, k, ldd, out_type, PointerAlignment(a8), PointerAlignment(d)};
  std::optional<cublasLtMatmulAlgo_t> algo;
  {
    std::lock_guard<std::mutex> lock(Fp8GemmAlgoMutex());
    auto& algos = Fp8GemmAlgos();
    auto it = std::find_if(algos.begin(), algos.end(), [&](const auto& entry) { return entry.first == shape; });
    if (it != algos.end()) {
      algo = it->second;
    } else {
      cublasLtMatmulHeuristicResult_t result{};
      int count = 0;
      const uint32_t w_align = PointerAlignment(w8);
      const bool preferred =
          cublasLtMatmulPreferenceCreate(&preference) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
                                               sizeof(workspace_bytes)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &w_align,
                                               sizeof(w_align)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &shape.a_align,
                                               sizeof(shape.a_align)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &shape.d_align,
                                               sizeof(shape.d_align)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &shape.d_align,
                                               sizeof(shape.d_align)) == CUBLAS_STATUS_SUCCESS;
      const cublasStatus_t heuristic =
          preferred ? cublasLtMatmulAlgoGetHeuristic(lt, op, w_layout, a_layout, d_layout, d_layout, preference, 1,
                                                     &result, &count)
                    : CUBLAS_STATUS_NOT_SUPPORTED;
      if (heuristic == CUBLAS_STATUS_SUCCESS && count > 0) {
        algo = result.algo;
      }
      algos.emplace_back(shape, algo);
    }
  }
  if (!algo.has_value()) {
    return Status::OK();
  }
  const float alpha = 1.f;
  const float beta = 0.f;
  CUBLAS_RETURN_IF_ERROR(cublasLtMatmul(lt, op, &alpha, w8, w_layout, a8, a_layout, &beta, d, d_layout, d, d_layout,
                                        &*algo, workspace, workspace_bytes, stream));
  ran = true;
  return Status::OK();
}
#endif

Status ValidateGroupIndexRange(const Tensor* group_index, int64_t k_blocks, cudaStream_t stream) {
  if (group_index == nullptr) {
    return Status::OK();
  }

  const size_t g_idx_size = static_cast<size_t>(group_index->Shape().Size());
  const int32_t* g_idx_data = group_index->Data<int32_t>();
  std::vector<int32_t> g_idx_host;
  if (group_index->Location().device.Type() != OrtDevice::CPU) {
    cudaStreamCaptureStatus capture_status{};
    CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture_status));
    ORT_RETURN_IF_NOT(capture_status == cudaStreamCaptureStatusNone,
                      "MatMulNBits group_index validation cannot run during CUDA graph capture; "
                      "constant initializers require one warmup inference before capture, and runtime group_index "
                      "inputs are not supported during capture.");
    g_idx_host.resize(g_idx_size);
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(g_idx_host.data(), g_idx_data, g_idx_size * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
    g_idx_data = g_idx_host.data();
  }

  for (size_t i = 0; i < g_idx_size; ++i) {
    if (g_idx_data[i] < 0 || g_idx_data[i] >= k_blocks) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "group_index value at index ", i, " is ", g_idx_data[i],
                             ", which is out of valid range [0, ", k_blocks, ")");
    }
  }

  return Status::OK();
}

}  // namespace

template <typename T>
Status MatMulNBits<T>::PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc,
                               /*out*/ bool& is_packed,
                               /*out*/ PrePackedWeights* /*prepacked_weights*/) {
  is_packed = false;
  if (tensor.Shape().Size() == 0) {
    // Reject empty weights before fpA_intB prepacking can read their buffer.
    if (input_idx == MatMulNBits_Input_B) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "CUDA MatMulNBits does not support empty B weights yet.");
    }
    // Leave empty quantization parameters for runtime validation: B may be a runtime input.
    return Status::OK();
  }
  constexpr int kInputIndexGroupIndex = 4;
  if (input_idx == kInputIndexGroupIndex) {
    const int64_t k_blocks = K_ / block_size_ + (K_ % block_size_ != 0);
    ORT_RETURN_IF_ERROR(ValidateGroupIndexRange(&tensor, k_blocks, cudaStreamLegacy));
    is_group_index_validated_.store(true, std::memory_order_release);
    return Status::OK();
  }

#if USE_FPA_INTB_GEMM
  if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
    if (has_fpA_intB_gemm_) {
      cudaStream_t stream = cudaStreamLegacy;
      if (input_idx == MatMulNBits_Input_B) {
        ORT_RETURN_IF_ERROR(PrePack_B(tensor, alloc, stream, is_packed));
        is_prepacked_weight_ = is_packed;
      } else if (input_idx == MatMulNBits_Input_Scale) {
        ORT_RETURN_IF_ERROR(PrePack_Scale(tensor, alloc, stream));
        is_prepacked_scale_ = true;
        is_packed = true;
      } else if (input_idx == MatMulNBits_Input_ZeroPoint && has_zero_points_) {
        ORT_RETURN_IF_ERROR(PrePack_ZeroPoint(tensor, alloc, stream));
        is_prepacked_zero_point_ = true;
        is_packed = true;
      }
    }
  }
#else
  ORT_UNUSED_PARAMETER(alloc);
#endif

  return Status::OK();
}

#if USE_FPA_INTB_GEMM
using onnxruntime::llm::kernels::weight_only::GemmPluginProfilerManager;
using onnxruntime::llm::kernels::weight_only::WeightOnlyGroupwiseQuantGemmPluginProfiler;
using onnxruntime::llm::kernels::weight_only::WeightTypeId;
static GemmPluginProfilerManager<WeightOnlyGroupwiseQuantGemmPluginProfiler> s_profilerManager;

namespace {
// Process-global registry of persistent tactic caches, keyed by their resolved file location so that
// identical shapes are tuned once and reused across sessions and nodes that share a location.
struct GlobalTacticCacheRegistry {
  std::mutex mutex;
  std::unordered_map<std::string, std::shared_ptr<onnxruntime::llm::gemm_cache::MatMulNBitsTacticCache>> caches;
};

GlobalTacticCacheRegistry& GetGlobalTacticCacheRegistry() {
  // Leaked on purpose: a CUDA EP owned by another static may be destroyed after this library's statics.
  static auto* registry = new GlobalTacticCacheRegistry();
  return *registry;
}

bool IsWindowsDllShutdownInProgress() {
#if defined(_WIN32)
  using RtlDllShutdownInProgressFn = BOOLEAN(NTAPI*)();
  static const auto rtl_dll_shutdown_in_progress = reinterpret_cast<RtlDllShutdownInProgressFn>(
      ::GetProcAddress(::GetModuleHandleW(L"ntdll.dll"), "RtlDllShutdownInProgress"));
  return rtl_dll_shutdown_in_progress != nullptr && rtl_dll_shutdown_in_progress() != 0;
#else
  return false;
#endif
}

void FlushAllTacticCaches(bool log_failures, bool allow_blocking) {
  if (IsWindowsDllShutdownInProgress()) {
    return;
  }
  try {
    auto& registry = GetGlobalTacticCacheRegistry();
    std::vector<std::shared_ptr<onnxruntime::llm::gemm_cache::MatMulNBitsTacticCache>> caches;
    {
      std::unique_lock<std::mutex> lock(registry.mutex, std::defer_lock);
      if (allow_blocking) {
        lock.lock();
      } else if (!lock.try_lock()) {
        return;
      }
      caches.reserve(registry.caches.size());
      for (const auto& entry : registry.caches) {
        caches.push_back(entry.second);
      }
    }
    // Flush outside the registry lock so file I/O never blocks session creation on another thread.
    for (const auto& cache : caches) {
      if (cache == nullptr) {
        continue;
      }
      if (IsWindowsDllShutdownInProgress()) {
        return;
      }
      try {
        auto status = allow_blocking ? cache->Flush() : cache->TryFlush();
        if (!status.IsOK() && log_failures) {
          ORT_LLM_LOG_WARNING("Failed to flush MatMulNBits gemm tactic cache: " + status.ErrorMessage());
        }
      } catch (...) {
        // Swallow: cache persistence is best-effort and must not escape teardown.
      }
    }
  } catch (...) {
    // Registry snapshot allocation must not escape teardown either.
  }
}

void OnProcessExitFlushTacticCaches() {
  FlushAllTacticCaches(/*log_failures*/ false, /*allow_blocking*/ false);
}

void RegisterProcessExitTacticCacheFlusher() {
#if defined(_WIN32)
  // Static destructors in a Windows DLL run during DLL_PROCESS_DETACH, after ExitProcess has
  // already stopped worker threads (which may still hold a registry or cache mutex). Register a
  // process-wide CRT exit callback instead so live sessions save during exit() before worker
  // threads are stopped, and pin the DLL so the callback address stays valid if the provider is
  // unloaded earlier.
  static std::once_flag once;
  std::call_once(once, []() {
    HMODULE module = nullptr;
    if (::GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                             reinterpret_cast<LPCWSTR>(&OnProcessExitFlushTacticCaches), &module)) {
      _crt_atexit(&OnProcessExitFlushTacticCaches);
    }
  });
#endif
}

// Saves tactics of sessions still alive at process exit / module unload without blocking during
// Windows DLL shutdown. Does not log: the default logger may be gone.
struct ExitTacticCacheFlusher {
  ~ExitTacticCacheFlusher() { FlushAllTacticCaches(/*log_failures*/ false, /*allow_blocking*/ false); }
};
ExitTacticCacheFlusher s_exit_tactic_cache_flusher;
}  // namespace

// Returns the process-global cache for `file_path` (creating, loading, and registering it on first
// use). Returns nullptr when the location is already bound to a different GPU's signature (e.g. one
// explicit prefix shared by heterogeneous devices). When `load` is set, an existing cache is re-read
// if the file changed since it was last loaded or written, so each new session starts from the
// latest file. Tactics are only staged in memory while sessions run; the disk write happens in
// FlushMatMulNBitsTacticCaches() when a session closes.
static std::shared_ptr<onnxruntime::llm::gemm_cache::MatMulNBitsTacticCache> GetGlobalMatMulNBitsTacticCache(
    std::string file_path, onnxruntime::llm::gemm_cache::HardwareSignature signature, bool load) {
  using onnxruntime::llm::gemm_cache::MatMulNBitsTacticCache;
  auto& registry = GetGlobalTacticCacheRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  auto it = registry.caches.find(file_path);
  if (it != registry.caches.end()) {
    if (!it->second->Signature().StrictMatches(signature)) {
      ORT_LLM_LOG_WARNING("fpA_intB tactic cache " + file_path +
                          " is already used by a different GPU in this process; persistence is disabled for " +
                          signature.device_name);
      return nullptr;
    }
    if (load) {
      static_cast<void>(it->second->ReloadIfChanged());
    }
    return it->second;
  }

  RegisterProcessExitTacticCacheFlusher();
  auto cache = std::make_shared<MatMulNBitsTacticCache>(file_path, std::move(signature));
  auto status = cache->Load();
  static_cast<void>(status);  // A missing/mismatched file simply yields an empty cache.
  registry.caches.emplace(std::move(file_path), cache);
  return cache;
}

// Flushes every registered tactic cache to disk when a session closes. This is the only place tuned
// tactics reach disk, which keeps file I/O off session creation and inference. Best-effort and
// dirty-guarded (Flush() is a no-op when nothing new was staged), so calling it once per CUDA EP
// teardown is cheap even when several sessions share the process. Safe to call from a destructor:
// never throws.
void FlushMatMulNBitsTacticCaches() {
  FlushAllTacticCaches(/*log_failures*/ true, /*allow_blocking*/ true);
}

void FlushMatMulNBitsTacticCachesForShutdown() {
  FlushAllTacticCaches(/*log_failures*/ false, /*allow_blocking*/ false);
}

std::shared_ptr<onnxruntime::llm::gemm_cache::MatMulNBitsTacticCache> GetGlobalMatMulNBitsTacticCacheForTesting(
    std::string file_path, onnxruntime::llm::gemm_cache::HardwareSignature signature, bool load) {
  return GetGlobalMatMulNBitsTacticCache(std::move(file_path), std::move(signature), load);
}

std::unique_lock<std::mutex> LockMatMulNBitsTacticCacheRegistryForTesting() {
  return std::unique_lock<std::mutex>(GetGlobalTacticCacheRegistry().mutex);
}

constexpr auto kScaleAndZeros = cutlass::WeightOnlyQuantOp::FINEGRAINED_SCALE_AND_ZEROS;
constexpr auto kScaleOnly = cutlass::WeightOnlyQuantOp::FINEGRAINED_SCALE_ONLY;

// Single source of truth for the fpA_intB / CUTLASS weight-only-GEMM eligibility decision. See the
// declaration in matmul_nbits.h. Kept in lockstep with the MatMulNBits constructor's path selection.
bool CheckFpAIntBEligibility(int32_t input0_elem_type, int64_t N, int64_t K,
                             int64_t nbits, int64_t block_size,
                             int64_t weight_prepacked, bool has_zero_points, bool has_g_idx, bool has_bias,
                             int device_sm, int fpa_intb_option) {
#if USE_COMPACT_FPA_INTB_GEMM
  const bool dtype_ok = input0_elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ||
                        input0_elem_type == ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
#else
  ORT_UNUSED_PARAMETER(has_zero_points);
  ORT_UNUSED_PARAMETER(has_bias);
  // The fpA_intB path consumes FP16 or BF16 input A only. CUDA also registers an FP32 MatMulNBits
  // variant that must never be reported as fpA_intB-eligible.
  const bool dtype_ok = (input0_elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ||
                         input0_elem_type == ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
#endif
  if (!dtype_ok) {
    return false;
  }
  if (input0_elem_type == ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16 && device_sm < 80) {
    return false;
  }

  // A prepacked weight is already stored in the fpA_intB layout, so the path cannot be turned off
  // by the option; an unprepacked weight requires the option to be enabled.
  const bool prepacked = weight_prepacked != kMatMulNBitsWeightNotPrepacked;
  const bool enable_fpa_intb = prepacked || (fpa_intb_option != 0);
  if (!enable_fpa_intb) {
    return false;
  }

  // weight_prepacked must be one of the three known formats.
  if (weight_prepacked != kMatMulNBitsWeightNotPrepacked &&
      weight_prepacked != kMatMulNBitsWeightPrepackedSm80 &&
      weight_prepacked != kMatMulNBitsWeightPrepackedSm90) {
    return false;
  }

#if USE_COMPACT_FPA_INTB_GEMM
  // 2-bit needs block_size >= 64 (one B fragment spans a whole 64-element K tile), so the
  // compact set carries block_size 64 for it where 4/8-bit carry 32.
  const bool base_ok = (nbits == 2 ? block_size == 64 : block_size == 32) &&
                       (nbits == 2 || nbits == 4 || nbits == 8) &&
                       !has_zero_points && !has_g_idx && !has_bias &&
                       weight_prepacked != kMatMulNBitsWeightPrepackedSm90 &&
                       N % (nbits == 8 ? 32 : (nbits == 4 ? 64 : 128)) == 0 &&
                       K % block_size == 0 && device_sm >= 75;
#else
  // block_size in {32,64,128} already guarantees block_size != 0, so K % block_size is well-defined.
  // 2-bit shares the SM80 column-interleaved layout but has no native SM90 kernel, so the Hopper
  // prepacked layout is rejected for it below.
  const bool base_ok = (block_size == 32 || block_size == 64 || block_size == 128) &&
                       (nbits == 2 || nbits == 4 || nbits == 8) &&
                       !has_g_idx &&
                       N % (nbits == 8 ? 32 : (nbits == 4 ? 64 : 128)) == 0 &&
                       K % block_size == 0 &&
                       device_sm >= 75;
#endif
  if (!base_ok) {
    return false;
  }

  // 2-bit weights have no native SM90 (Hopper) mixed-GEMM kernel; they always use the SM80 layout.
  if (nbits == 2 && weight_prepacked == kMatMulNBitsWeightPrepackedSm90) {
    return false;
  }

  // At 2 bits one B fragment (one ldsm.x4 per warp) spans a whole 64-element K tile and the GEMV
  // applies one scale to each thread's 64-element run, so a quantization group cannot be smaller
  // than 64.
  if (nbits == 2 && block_size < 64) {
    return false;
  }

  // The native SM90 (Hopper) prepacked layout requires an SM90 device and block_size 64 or 128.
  if (weight_prepacked == kMatMulNBitsWeightPrepackedSm90 &&
      !(device_sm == 90 && (block_size == 64 || block_size == 128))) {
    return false;
  }

  return true;
}
#endif

std::optional<int64_t> ComputeMatMulNBitsLeadingDimProduct(gsl::span<const int64_t> input_a_shape) {
  if (input_a_shape.empty()) {
    return std::nullopt;
  }

  // Establish a known-empty output before rejecting unknown dimensions or doing arithmetic.
  // This also avoids reporting overflow for a huge prefix whose later leading dimension is zero.
  for (size_t i = 0; i + 1 < input_a_shape.size(); ++i) {
    if (input_a_shape[i] == 0) {
      return 0;
    }
  }

  SafeInt<int64_t> m(1);
  try {
    for (size_t i = 0; i + 1 < input_a_shape.size(); ++i) {
      if (input_a_shape[i] < 0) {
        return std::nullopt;
      }
      m *= input_a_shape[i];
    }
  } catch (const OnnxRuntimeException&) {
    return std::nullopt;
  }

  return static_cast<int64_t>(m);
}

// Product of all leading (non-K) dimensions of input A, i.e. the GEMM "m". Returns nullopt when the
// shape is missing or any non-zero leading dimension is not statically known.
static std::optional<int64_t> StaticLeadingDimProduct(const NodeArg* input_a) {
  if (input_a == nullptr) {
    return std::nullopt;
  }
  const ONNX_NAMESPACE::TensorShapeProto* shape = input_a->Shape();
  if (shape == nullptr || shape->dim_size() < 1) {
    return std::nullopt;
  }

  TensorShapeVector dimensions;
  dimensions.reserve(static_cast<size_t>(shape->dim_size()));
  for (const auto& dimension : shape->dim()) {
    if (!dimension.has_dim_value()) {
      dimensions.push_back(-1);
    } else {
      dimensions.push_back(dimension.dim_value());
    }
  }

  return ComputeMatMulNBitsLeadingDimProduct(dimensions);
}

static std::optional<Level1MemoryEstimate> EstimateMatMulNBitsMemoryImpl(
    const Node& node, [[maybe_unused]] int device_id, const cudaDeviceProp& device_prop, std::optional<int64_t> m,
    MatMulNBitsMemoryEstimateOptions options) {
  auto get_attr = [&node](const std::string& name, int64_t default_value) -> int64_t {
    // Iterate rather than use attrs.find(): in the provider-bridge (shared library) build,
    // NodeAttributes exposes bridged iterators (IteratorHolder) that do not support find()/
    // operator== or iter->second, but range iteration with attr.first/attr.second works. This
    // matches how CUDAExecutionProvider reads node attributes elsewhere.
    const auto& attrs = node.GetAttributes();
    for (const auto& attr : attrs) {
      if (attr.first == name) {
        return attr.second.i();
      }
    }
    return default_value;
  };

  const auto& input_defs = node.InputDefs();
  if (input_defs.empty() || input_defs[0] == nullptr) {
    return std::nullopt;
  }
  const NodeArg* input_a = input_defs[0];
  const auto* type_proto = input_a->TypeAsProto();
  if (type_proto == nullptr || !type_proto->has_tensor_type()) {
    return std::nullopt;
  }
  const int32_t input0_elem_type = type_proto->tensor_type().elem_type();
  const size_t element_size =
      input0_elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT
          ? sizeof(float)
      : input0_elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ||
              input0_elem_type == ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16
          ? sizeof(uint16_t)
          : 0;
  if (element_size == 0) {
    return std::nullopt;
  }

  const int64_t N = get_attr("N", 0);
  const int64_t K = get_attr("K", 0);
  const int64_t nbits = get_attr("bits", 0);
  const int64_t block_size = get_attr("block_size", 0);
  const int64_t weight_prepacked = get_attr("weight_prepacked", kMatMulNBitsWeightNotPrepacked);
  if (nbits != 2 && nbits != 4 && nbits != 8) {
    return std::nullopt;
  }
  [[maybe_unused]] bool swiglu = false;
  for (const auto& attr : node.GetAttributes()) {
    if (attr.first == "activation") {
      swiglu = !attr.second.s().empty();
    }
  }

  constexpr int kInputIndexGroupIndex = 4;
  constexpr int kInputIndexZeroPoints = 3;
  constexpr int kInputIndexBias = 5;
  const bool has_zero_points = input_defs.size() > kInputIndexZeroPoints &&
                               input_defs[kInputIndexZeroPoints] != nullptr &&
                               input_defs[kInputIndexZeroPoints]->Exists();
  const bool has_g_idx = input_defs.size() > kInputIndexGroupIndex &&
                         input_defs[kInputIndexGroupIndex] != nullptr &&
                         input_defs[kInputIndexGroupIndex]->Exists();
  const bool has_bias = input_defs.size() > kInputIndexBias &&
                        input_defs[kInputIndexBias] != nullptr &&
                        input_defs[kInputIndexBias]->Exists();

  const auto estimate_legacy_route = [&]() -> std::optional<Level1MemoryEstimate> {
    if (weight_prepacked != kMatMulNBitsWeightNotPrepacked) {
      return std::nullopt;
    }

    // The fused legacy helpers decide at launch time whether they can run.
    // Reserve the dequantize+GEMM catch-all so every reachable legacy route
    // remains covered without duplicating those kernel predicates.
    // Keep env defaults and clamping identical to the constructor's legacy
    // N-chunk policy; the fpA-only M-chunk session option does not apply here.
    int64_t chunk_target_rows =
        ParseEnvironmentVariableWithDefault<int64_t>(
            kChunkSizeEnvVar, kDefaultChunkTargetRows);
    if (chunk_target_rows < 1) {
      chunk_target_rows = kDefaultChunkTargetRows;
    }
    const bool force_chunked =
        ParseEnvironmentVariableWithDefault<int>(kForceChunkedEnvVar, 0) != 0;
    const auto legacy_plan = ComputeMatMulNBitsLegacyWorkspacePlan(
        N, K, block_size, element_size,
        /*can_chunk=*/!has_g_idx, force_chunked, chunk_target_rows);
    if (!legacy_plan.has_value()) {
      return std::nullopt;
    }

    Level1MemoryEstimate legacy_estimate;
    legacy_estimate.runtime_workspace_bytes =
        legacy_plan->workspace_bytes;
    return legacy_estimate;
  };

#if USE_FPA_INTB_GEMM
  const int device_sm = device_prop.major * 10 + device_prop.minor;

  const std::string fpa_intb_gemm =
      options.fpa_intb_gemm.has_value()
          ? std::string{*options.fpa_intb_gemm}
          : ParseEnvironmentVariableWithDefault<std::string>(kFpAIntBGemmOption, "");
  const int fpa_intb_option =
      ParseFpAIntBEnabled(fpa_intb_gemm) ? 1 : 0;

  const bool fpa_intb_eligible = CheckFpAIntBEligibility(
      input0_elem_type, N, K, nbits, block_size, weight_prepacked,
      has_zero_points, has_g_idx, has_bias, device_sm, fpa_intb_option);
  if (!fpa_intb_eligible) {
    return estimate_legacy_route();
  }

  auto estimate = ComputeMatMulNBitsPrepackMemoryEstimate(
      N, K, nbits, block_size, weight_prepacked, has_zero_points);
  if (!estimate.has_value()) {
    return std::nullopt;
  }

  try {
    const std::string profile_m_value =
        options.profile_m.has_value()
            ? std::string{*options.profile_m}
            : ParseEnvironmentVariableWithDefault<std::string>(
                  onnxruntime::llm::kernels::weight_only::kEnvProfileM, "");
    const std::vector<int> profile_m =
        WeightOnlyGroupwiseQuantGemmPluginProfiler::ParseProfileMList(
            profile_m_value);
    int requested_constructor_profile_max_m =
        profile_m.empty() ? onnxruntime::llm::kernels::weight_only::kDefaultProfileMaxM
                          : profile_m.back();
    const std::string m_chunk_size_value =
        options.m_chunk_size.has_value()
            ? std::string{*options.m_chunk_size}
            : ParseEnvironmentVariableWithDefault<std::string>(
                  kMChunkSizeEnvVar, "");
    const int m_chunk_size = static_cast<int>(
        FpAIntBProfileSafeMCap(
            ParseMatMulNBitsMChunkSize(m_chunk_size_value)));
    const bool force_chunked =
        ParseEnvironmentVariableWithDefault<int>(kForceChunkedEnvVar, 0) != 0;
    const int64_t m_chunk_min_rows =
        ComputeMatMulNBitsFpAIntBChunkMinRows(
            N, K, element_size);
    if (m_chunk_size > 0) {
      const int64_t maximum_unchunked_rows =
          force_chunked
              ? m_chunk_size
              : std::max<int64_t>(m_chunk_size, m_chunk_min_rows);
      requested_constructor_profile_max_m =
          static_cast<int>(std::min<int64_t>(
              requested_constructor_profile_max_m,
              maximum_unchunked_rows));
    }
    const int constructor_profile_max_m =
        onnxruntime::llm::kernels::weight_only::RoundUpProfileM(
            requested_constructor_profile_max_m,
            onnxruntime::llm::kernels::weight_only::kMaxProfileM);

    const int sm = EffectiveFpAIntBWorkspaceSm(device_sm, weight_prepacked);
    const int packing_ratio = onnxruntime::llm::kernels::weight_only::FP16_BITS / SafeInt<int>(nbits);
    const int packed_n = SafeInt<int>(N) / packing_ratio;
    const int original_n = packed_n * packing_ratio;
    using onnxruntime::llm::kernels::fpA_intB_gemv::KernelType;
    const KernelType gemv_type = input0_elem_type == ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16
                                     ? (nbits == 8   ? KernelType::BF16Int8Groupwise
                                        : nbits == 4 ? KernelType::BF16Int4Groupwise
                                                     : KernelType::BF16Int2Groupwise)
                                     : (nbits == 8   ? KernelType::FP16Int8Groupwise
                                        : nbits == 4 ? KernelType::FP16Int4Groupwise
                                                     : KernelType::FP16Int2Groupwise);
    // Resolved like the kernel constructor does. An invalid value fails the session, so the node gets no estimate.
    const bool tensor_core_gemv =
        ResolveCudaSessionOption(options.disable_gemv_tc.has_value()
                                     ? std::optional<std::string>{std::string{*options.disable_gemv_tc}}
                                     : std::nullopt,
                                 kOrtSessionOptionsCudaDisableFpAIntBGemvTc, kDisableFpAIntBGemvTcEnvVar, 0, 0, 1) == 0;
    const onnxruntime::llm::kernels::weight_only::WeightStreamingTraits streaming_traits{
        gemv_type, SafeInt<int>(block_size), /*sm80_layout=*/weight_prepacked != kMatMulNBitsWeightPrepackedSm90,
        has_zero_points, has_bias, device_sm, tensor_core_gemv, static_cast<size_t>(device_prop.l2CacheSize)};
    const auto compute_profiler_scratch = [&](int profile_bucket_m) -> std::optional<size_t> {
      const auto profiler_runner_workspace =
          onnxruntime::llm::kernels::cutlass_kernels::ComputeFpAIntBGemmWorkspaceSize(
              profile_bucket_m, original_n, SafeInt<int>(K), sm,
              device_prop.multiProcessorCount);
      if (!profiler_runner_workspace.has_value()) {
        return std::nullopt;
      }
      return onnxruntime::llm::kernels::weight_only::ComputeWeightOnlyGemmProfilerScratchSize(
          profile_bucket_m, SafeInt<size_t>(packed_n), SafeInt<size_t>(K), SafeInt<int>(nbits),
          SafeInt<size_t>(block_size), *profiler_runner_workspace,
          onnxruntime::llm::kernels::weight_only::GetProfilerStreamingL2Bytes(streaming_traits, profile_bucket_m),
          swiglu);
    };

    const auto constructor_profile_scratch = [&]() -> std::optional<size_t> {
      size_t peak = 0;
      for (int profile_bucket_m : WeightOnlyGroupwiseQuantGemmPluginProfiler::GetInitialProfileMBuckets(
               1, constructor_profile_max_m, profile_m)) {
        const auto scratch = compute_profiler_scratch(profile_bucket_m);
        if (!scratch.has_value()) {
          return std::nullopt;
        }
        peak = std::max(peak, *scratch);
      }
      return peak;
    }();
    if (!constructor_profile_scratch.has_value()) {
      return std::nullopt;
    }
    // Kernel construction profiling and PrePack_B conversion happen sequentially.
    estimate->initialization_scratch_bytes =
        std::max(estimate->initialization_scratch_bytes, *constructor_profile_scratch);

    std::optional<int64_t> maximum_runtime_rows;
    if (m.has_value()) {
      maximum_runtime_rows =
          options.input_shape_is_upper_bound
              ? MatMulNBitsFpAIntBMaxRowsPerLaunch(
                    *m, m_chunk_size, m_chunk_min_rows,
                    force_chunked)
              : MatMulNBitsFpAIntBRowsPerLaunch(
                    *m, m_chunk_size, m_chunk_min_rows,
                    force_chunked);
    } else if (m_chunk_size > 0) {
      maximum_runtime_rows =
          force_chunked
              ? m_chunk_size
              : std::max<int64_t>(m_chunk_size,
                                  m_chunk_min_rows);
    }
    if (maximum_runtime_rows.has_value()) {
      estimate->runtime_workspace_bytes =
          onnxruntime::llm::kernels::cutlass_kernels::ComputeFpAIntBGemmWorkspaceSize(
              SafeInt<int>(*maximum_runtime_rows), original_n,
              SafeInt<int>(K), sm,
              device_prop.multiProcessorCount);
    }

    // The M buckets that a run can still profile.
    std::vector<int> lazy_profile_m;
    const auto initial_profile_m =
        WeightOnlyGroupwiseQuantGemmPluginProfiler::GetInitialProfileMBuckets(1, constructor_profile_max_m, profile_m);
    const auto initially_profiled = [&initial_profile_m](int64_t rows) {
      return std::find(initial_profile_m.begin(), initial_profile_m.end(), rows) != initial_profile_m.end();
    };
    const auto add_missing_buckets = [&](int maximum_profile_m) {
      for (int candidate_m = 1; candidate_m <= maximum_profile_m; candidate_m *= 2) {
        if (!initially_profiled(candidate_m)) {
          lazy_profile_m.push_back(candidate_m);
        }
      }
    };
    if (!m.has_value() && !maximum_runtime_rows.has_value()) {
      // A dynamic M can request any rounded bucket at runtime.
      add_missing_buckets(onnxruntime::llm::kernels::weight_only::kMaxProfileM);
    } else if (maximum_runtime_rows.value_or(0) > 0) {
      const int runtime_profile_m =
          onnxruntime::llm::kernels::weight_only::RoundUpProfileM(
              SafeInt<int>(*maximum_runtime_rows),
              onnxruntime::llm::kernels::weight_only::kMaxProfileM);
      const bool rows_are_upper_bound =
          options.input_shape_is_upper_bound ||
          !m.has_value() ||
          *maximum_runtime_rows != *m;
      if (rows_are_upper_bound) {
        add_missing_buckets(runtime_profile_m);
      } else if (!initially_profiled(*maximum_runtime_rows) && !initially_profiled(runtime_profile_m)) {
        lazy_profile_m.push_back(runtime_profile_m);
      }
    }

    if (!lazy_profile_m.empty()) {
      // The scratch does not grow with M: small buckets time rotating copies of the weights.
      size_t lazy_profile_scratch = 0;
      for (const int profile_bucket_m : lazy_profile_m) {
        const auto scratch = compute_profiler_scratch(profile_bucket_m);
        if (!scratch.has_value()) {
          return std::nullopt;
        }
        lazy_profile_scratch = std::max(lazy_profile_scratch, *scratch);
      }
      SafeInt<size_t> runtime_preparation_peak = lazy_profile_scratch;
      const bool can_chunk =
          m_chunk_size > 0 &&
          (!m.has_value() ||
           MatMulNBitsFpAIntBRowsPerLaunch(
               *m, m_chunk_size, m_chunk_min_rows, force_chunked) < *m);
      if (can_chunk) {
        if (!estimate->runtime_workspace_bytes.has_value()) {
          return std::nullopt;
        }
        // A partial tail can profile while the preceding GEMM's workspace is still retained.
        runtime_preparation_peak += *estimate->runtime_workspace_bytes;
      }
      estimate->runtime_transient_bytes = static_cast<size_t>(runtime_preparation_peak);
    }

    // At or above the threshold, ComputeInternal replaces the CUTLASS GEMM, chunked or not, with one cuBLAS GEMM over
    // a dequantized [N, K] copy of the weights. That route profiles only to prime a CUDA-graph-enabled session, and it
    // does so before allocating the copy, so the copy only raises the ordinary workspace and the lazy-profile peak
    // above keeps the CUTLASS workspace alone. Resolving the threshold here matches the kernel constructor: an
    // invalid value leaves the node without a route-complete estimate.
    if (estimate->runtime_workspace_bytes.has_value()) {
      const int dequant_gemm_min_m = ComputeFpAIntBDequantGemmMinM(
          ResolveCudaSessionOption(
              options.dequant_gemm_min_m.has_value()
                  ? std::optional<std::string>{std::string{*options.dequant_gemm_min_m}}
                  : std::nullopt,
              kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, kFpAIntBDequantGemmMinMEnvVar,
              device_sm == 90 ? kFpAIntBDequantGemmDefaultMinM : 0, 0, std::numeric_limits<int>::max()),
          sm, N, K, nbits, block_size, has_zero_points, has_bias, element_size);
      if (dequant_gemm_min_m > 0 && (!m.has_value() || *m >= dequant_gemm_min_m)) {
        estimate->runtime_workspace_bytes = std::max<size_t>(
            *estimate->runtime_workspace_bytes,
            static_cast<size_t>(SafeInt<size_t>(FpAIntBDequantGemmSliceColumns(N, K, element_size)) * K *
                                element_size));
      }

      // The FP8 prefill route replaces that route for 4-bit nodes with 16-bit activations on SM 9.0. Resolve its opt-in
      // as the kernel constructor does; an invalid value fails the session, so the node gets no estimate.
      const std::string fp8_prefill =
          options.fp8_prefill.has_value()
              ? std::string{*options.fp8_prefill}
              : ParseEnvironmentVariableWithDefault<std::string>(kFp8PrefillEnvVar, "");
      if (!fp8_prefill.empty() && fp8_prefill != "0" && fp8_prefill != "1") {
        return std::nullopt;
      }
      if (fp8_prefill == "1" && device_sm == 90 && nbits == 4 && element_size == 2 && dequant_gemm_min_m > 0 &&
          (!m.has_value() || *m >= dequant_gemm_min_m)) {
        estimate->runtime_workspace_bytes = std::max(
            *estimate->runtime_workspace_bytes,
            MatMulNBitsFp8PrefillScratchBytes(m.value_or(std::numeric_limits<int64_t>::max()), N, K, element_size));
      }

      // The W8A8 INT8 prefill route comes first in ComputeInternal and keeps its own scratch. Resolve its opt-in as
      // the kernel constructor does; an invalid value fails the session, so the node gets no estimate.
      const std::string w8a8_prefill =
          options.w8a8_prefill.has_value()
              ? std::string{*options.w8a8_prefill}
              : ParseEnvironmentVariableWithDefault<std::string>(kW8A8PrefillEnvVar, "");
      if (!IsValidW8A8PrefillOption(w8a8_prefill)) {
        return std::nullopt;
      }
      const bool w8a8_fused = UseFusedW8A8(device_id, device_sm, N, K, block_size);
      const int w8a8_min_m = ComputeMatMulNBitsW8A8MinM(
          ParseEnvironmentVariableWithDefault<int>(kW8A8MinMEnvVar, -1), device_sm, sm, N, K, nbits,
          get_attr("accuracy_level", 0), w8a8_prefill, w8a8_fused, has_zero_points, has_bias, swiglu);
      const bool w8a8_reachable = w8a8_min_m > 0 && (!m.has_value() || *m >= w8a8_min_m);
      const int64_t m_or_max = m.value_or(std::numeric_limits<int64_t>::max());
      if (w8a8_reachable) {
        estimate->runtime_workspace_bytes = std::max(
            *estimate->runtime_workspace_bytes,
            MatMulNBitsW8A8ScratchBytes(m_or_max, N, K, nbits, w8a8_fused, swiglu, device_prop));
      }

      // activation="swiglu" stages up to [rows per launch, N] products next to the GEMM or dequantized weights.
      if (swiglu && maximum_runtime_rows.has_value()) {
        const int64_t staging_rows =
            std::max(*maximum_runtime_rows, w8a8_reachable && w8a8_fused ? MatMulNBitsW8A8SwiGluStagingRows(m_or_max) : 0);
        estimate->runtime_workspace_bytes = static_cast<size_t>(
            SafeInt<size_t>(*estimate->runtime_workspace_bytes) +
            SafeInt<size_t>(staging_rows) * N * element_size);
      } else if (swiglu) {
        estimate->runtime_workspace_bytes.reset();
      }
    }

    return estimate;
  } catch (const OnnxRuntimeException&) {
    // Treat invalid or overflowing model-derived sizes as not estimable.
    return std::nullopt;
  }
#else
  ORT_UNUSED_PARAMETER(device_prop);
  ORT_UNUSED_PARAMETER(m);
  ORT_UNUSED_PARAMETER(options);
  ORT_UNUSED_PARAMETER(nbits);
  ORT_UNUSED_PARAMETER(has_zero_points);
  ORT_UNUSED_PARAMETER(has_bias);
  return estimate_legacy_route();
#endif
}

std::optional<Level1MemoryEstimate> EstimateMatMulNBitsMemory(
    const Node& node, int device_id, const cudaDeviceProp& device_prop,
    MatMulNBitsMemoryEstimateOptions options) {
  const auto& input_defs = node.InputDefs();
  const NodeArg* input_a = input_defs.empty() ? nullptr : input_defs[0];
  return EstimateMatMulNBitsMemoryImpl(
      node, device_id, device_prop, StaticLeadingDimProduct(input_a), options);
}

std::optional<Level1MemoryEstimate> EstimateMatMulNBitsMemory(
    const Node& node, gsl::span<const int64_t> input_a_shape, int device_id, const cudaDeviceProp& device_prop,
    MatMulNBitsMemoryEstimateOptions options) {
  const auto& input_defs = node.InputDefs();
  const NodeArg* input_a = input_defs.empty() ? nullptr : input_defs[0];
  options.input_shape_is_upper_bound =
      options.input_shape_is_upper_bound && !StaticLeadingDimProduct(input_a).has_value();
  return EstimateMatMulNBitsMemoryImpl(
      node, device_id, device_prop, ComputeMatMulNBitsLeadingDimProduct(input_a_shape), options);
}

std::optional<size_t> EstimateMatMulNBitsWorkspace(
    const Node& node, int device_id, const cudaDeviceProp& device_prop) {
  const auto estimate = EstimateMatMulNBitsMemory(node, device_id, device_prop);
  return estimate.has_value() ? estimate->runtime_workspace_bytes : std::nullopt;
}

std::optional<size_t> EstimateMatMulNBitsWorkspace(
    const Node& node, gsl::span<const int64_t> input_a_shape, int device_id, const cudaDeviceProp& device_prop) {
  const auto estimate = EstimateMatMulNBitsMemory(node, input_a_shape, device_id, device_prop);
  return estimate.has_value() ? estimate->runtime_workspace_bytes : std::nullopt;
}

#if USE_FPA_INTB_GEMM
template <typename T>
int MatMulNBits<T>::FpAIntBPackingSmForKernel() const {
  // Select the native SM90 (Hopper) mixed-weight layout only when the weights were prepacked for it
  // (weight_prepacked_ == 2) AND the device is SM90. Otherwise use the SM80 layout, which is also
  // used as the SM90 compatibility path for runtime-prepacked (or SM80-prepacked) weights.
  //
  // Delegates to the shared EffectiveFpAIntBWorkspaceSm() (matmul_nbits.h) so the compiler - not a
  // comment - enforces that this (Level 2 / runtime) and the Level-1 workspace estimate resolve the
  // effective arch identically. Both must stay a single expression.
  return EffectiveFpAIntBWorkspaceSm(sm_, weight_prepacked_);
}

template <typename T>
int64_t MatMulNBits<T>::RequiredWeightPrepackedFormat() const {
  return FpAIntBPackingSmForKernel() == 90 ? kMatMulNBitsWeightPrepackedSm90 : kMatMulNBitsWeightPrepackedSm80;
}

// See matmul_nbits_sm90_validation.h for why these two functions are declared there but defined
// here (non-inline, single definition, inside the CUDA EP translation unit that observes
// COMPILE_HOPPER_TMA_GEMMS).
bool IsNativeSm90FpAIntBGemmCompiled() {
#if defined(COMPILE_HOPPER_TMA_GEMMS) && !defined(USE_COMPACT_FPA_INTB_GEMM)
  return true;
#else
  return false;
#endif
}

void ValidateSm90PrepackedWeightSupport(int sm, int64_t block_size) {
  // The native SM90 (Hopper TMA/WGMMA) mixed-GEMM kernel requires a compute-capability 9.0
  // device and a block_size that is a multiple of the Hopper K tile (128 / sizeof(half) = 64).
  // block_size=32 is only supported by the non-Hopper kernel + GEMV path.
  ORT_ENFORCE(sm == 90,
              "weight_prepacked=2 (SM90 layout) requires a compute capability 9.0 (Hopper) device, but got sm ", sm);
#if !defined(COMPILE_HOPPER_TMA_GEMMS) || defined(USE_COMPACT_FPA_INTB_GEMM)
  // The native SM90 (Hopper) fpA_intB TMA/WGMMA kernel is not compiled in this build (for
  // example Windows/MSVC, where CUDA 13 NVCC host stubs hit MSVC C2719 with over-aligned TMA
  // parameters; see docs/contrib_ops/cuda/moe_qmoe.md section 14.1). The SM90 weight layout
  // cannot be consumed by the SM80 kernel, so fail early here with a clear message instead of
  // dispatching to the throwing launcher stub during tactic profiling.
  ORT_THROW(
      "weight_prepacked=2 (SM90 layout) is not supported by this ONNX Runtime build "
      "(the native SM90 Hopper fpA_intB kernel is unavailable, e.g. on Windows/MSVC). "
      "Re-export the model with weight_prepacked=0 or 1 to use the SM80-compatible fpA_intB layout.");
#endif
  ORT_ENFORCE(block_size == 64 || block_size == 128,
              "weight_prepacked=2 (SM90 layout) supports block_size 64 or 128 only, but got ", block_size);
}

template <typename T>
void MatMulNBits<T>::InitGemmProfiler(int sm) {
  // Resolve the persistent tactic cache from session config (falls back to env vars).
  namespace gc = onnxruntime::llm::gemm_cache;
  const auto& info = this->Info();
  const std::string mode = ResolveFpAIntBConfigOrEnv(info, gc::kSessionConfigCacheMode, gc::kEnvCacheMode);
  const std::optional<gc::CacheAccess> parsed_access = gc::ParseCacheAccess(mode);
  ORT_ENFORCE(parsed_access.has_value(), "Invalid ", gc::kSessionConfigCacheMode, " value '", mode,
              "'. Expected load_save, load, or save.");
  const gc::CacheAccess cache_access = *parsed_access;
  const std::string to_model = ResolveFpAIntBConfigOrEnv(info, gc::kSessionConfigCacheToModel, gc::kEnvCacheToModel);
  const std::optional<bool> use_sidecar = gc::ParseCacheFlag(to_model);
  ORT_ENFORCE(use_sidecar.has_value(), "Invalid ", gc::kSessionConfigCacheToModel, " value '", to_model,
              "'. Expected 0 or 1.");
  std::string sidecar_prefix;
  if (*use_sidecar) {
    // Empty for models loaded from bytes, in which case the other locations still apply.
    std::filesystem::path model_path = this->GetSessionModelPath();
    if (!model_path.empty() && model_path.is_relative()) {
      std::error_code ec;
      std::filesystem::path abs_path = std::filesystem::absolute(model_path, ec);
      if (!ec && !abs_path.empty()) {
        model_path = std::move(abs_path);
      }
    }
    const auto model_path_u8 = model_path.u8string();
    sidecar_prefix.assign(model_path_u8.begin(), model_path_u8.end());
  }

  const auto& device_prop = this->GetDeviceProp();
  const gc::HardwareSignature cache_signature = gc::HardwareSignature::FromDevice(
      device_prop.name, device_prop.major * 10 + device_prop.minor, device_prop.multiProcessorCount);
  std::string cache_file_path = gc::MatMulNBitsTacticCache::ResolveFilePath(
      info.GetConfigOptions().GetConfigOrDefault(gc::kSessionConfigCacheDir, ""),
      info.GetConfigOptions().GetConfigOrDefault(gc::kSessionConfigCachePrefix, ""), cache_signature,
      sidecar_prefix);

  gemmProfiler_ = s_profilerManager.createGemmPluginProfiler(/*inference*/ false);

  using onnxruntime::llm::kernels::fpA_intB_gemv::KernelType;
  KernelType cuda_kernel_type;
#if USE_COMPACT_FPA_INTB_GEMM
  if constexpr (std::is_same_v<T, MLFloat16>) {
    ORT_ENFORCE((nbits_ == 2 || nbits_ == 4 || nbits_ == 8) &&
                block_size_ == (nbits_ == 2 ? 64 : 32) && !has_zero_points_ && !has_bias_);
    if (nbits_ == 8) {
      cuda_kernel_type = KernelType::FP16Int8Groupwise;
      weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<half, uint8_t, kScaleOnly>>();
    } else if (nbits_ == 4) {
      cuda_kernel_type = KernelType::FP16Int4Groupwise;
      weightOnlyGemmRunner_ =
          std::make_shared<CutlassFpAIntBGemmRunner<half, cutlass::uint4b_t, kScaleOnly>>();
    } else {
      cuda_kernel_type = KernelType::FP16Int2Groupwise;
      weightOnlyGemmRunner_ =
          std::make_shared<CutlassFpAIntBGemmRunner<half, cutlass::uint2b_t, kScaleOnly>>();
    }
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    ORT_ENFORCE((nbits_ == 2 || nbits_ == 4 || nbits_ == 8) &&
                block_size_ == (nbits_ == 2 ? 64 : 32) && !has_zero_points_ && !has_bias_);
    if (nbits_ == 8) {
      cuda_kernel_type = KernelType::BF16Int8Groupwise;
      weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<__nv_bfloat16, uint8_t, kScaleOnly>>();
    } else if (nbits_ == 4) {
      cuda_kernel_type = KernelType::BF16Int4Groupwise;
      weightOnlyGemmRunner_ =
          std::make_shared<CutlassFpAIntBGemmRunner<__nv_bfloat16, cutlass::uint4b_t, kScaleOnly>>();
    } else {
      cuda_kernel_type = KernelType::BF16Int2Groupwise;
      weightOnlyGemmRunner_ =
          std::make_shared<CutlassFpAIntBGemmRunner<__nv_bfloat16, cutlass::uint2b_t, kScaleOnly>>();
    }
  } else {
    ORT_THROW("Compact fpA_intB GEMM only supports FP16/BF16 activations");
  }
#else
  if constexpr (std::is_same_v<T, MLFloat16>) {
    cuda_kernel_type = nbits_ == 8   ? KernelType::FP16Int8Groupwise
                       : nbits_ == 4 ? KernelType::FP16Int4Groupwise
                                     : KernelType::FP16Int2Groupwise;
    if (has_zero_points_) {
      if (nbits_ == 8) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<half, uint8_t, kScaleAndZeros>>();
      } else if (nbits_ == 4) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<half, cutlass::uint4b_t, kScaleAndZeros>>();
      } else if (nbits_ == 2) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<half, cutlass::uint2b_t, kScaleAndZeros>>();
      }
    } else {
      if (nbits_ == 8) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<half, uint8_t, kScaleOnly>>();
      } else if (nbits_ == 4) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<half, cutlass::uint4b_t, kScaleOnly>>();
      } else if (nbits_ == 2) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<half, cutlass::uint2b_t, kScaleOnly>>();
      }
    }
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    cuda_kernel_type = nbits_ == 8   ? KernelType::BF16Int8Groupwise
                       : nbits_ == 4 ? KernelType::BF16Int4Groupwise
                                     : KernelType::BF16Int2Groupwise;
    if (has_zero_points_) {
      if (nbits_ == 8) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<__nv_bfloat16, uint8_t, kScaleAndZeros>>();
      } else if (nbits_ == 4) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<__nv_bfloat16, cutlass::uint4b_t, kScaleAndZeros>>();
      } else if (nbits_ == 2) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<__nv_bfloat16, cutlass::uint2b_t, kScaleAndZeros>>();
      }
    } else {
      if (nbits_ == 8) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<__nv_bfloat16, uint8_t, kScaleOnly>>();
      } else if (nbits_ == 4) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<__nv_bfloat16, cutlass::uint4b_t, kScaleOnly>>();
      } else if (nbits_ == 2) {
        weightOnlyGemmRunner_ = std::make_shared<CutlassFpAIntBGemmRunner<__nv_bfloat16, cutlass::uint2b_t, kScaleOnly>>();
      }
    }
  }
#endif

  // The half/bf16 weight-only path can run either the native Hopper (SM90 TMA/WGMMA) kernel or the
  // non-Hopper mixed-GEMM kernels.
  //   - Native SM90 (sm == 90): keep the runner targeting SM90 so getConfigs() enumerates Hopper
  //     tactics (tile_config_sm90) and getWorkspaceSize() reserves the stream-K workspace; opt in to
  //     the native kernel via setUseSm90Native(true).
  //   - Non-Hopper compact mode: target SM75 below Ampere, SM89 on Ada, and the SM80 compatibility
  //     kernel otherwise. Full mode retains its existing device-specific selection, except that an
  //     SM90 device using the SM80 weight layout is forced to the SM80 compatibility path.
#if USE_COMPACT_FPA_INTB_GEMM
  const int runner_sm = sm_ < 80 ? sm_ : (sm_ == 89 ? 89 : 80);
  weightOnlyGemmRunner_->setArch(runner_sm);
#else
  if (sm == 90) {
    weightOnlyGemmRunner_->setUseSm90Native(true);
  } else if (sm_ == 90) {
    weightOnlyGemmRunner_->setArch(sm);
  }
#endif

  gemmProfiler_->setCudaKernelType(cuda_kernel_type, sm);
  gemmProfiler_->setWaveAwareGemv(wave_aware_gemv_);
  gemmProfiler_->setTensorCoreGemv(tensor_core_gemv_);
  gemmProfiler_->setSwiGlu(swiglu_);
  gemmProfiler_->setProgrammaticLaunch(programmatic_launch_);
  gemmProfiler_->setL2CacheBytes(static_cast<size_t>(this->GetDeviceProp().l2CacheSize));
  gemmProfiler_->setDeviceInfo(device_prop.major * 10 + device_prop.minor, device_prop.multiProcessorCount);
  gemmProfiler_->setQuant(static_cast<int>(nbits_), has_bias_, has_zero_points_);
  gemmProfiler_->setGroupSize(static_cast<int>(block_size_));
  gemmProfiler_->setDecodeInterleave(weight_prepacked_ == kMatMulNBitsWeightPrepackedSm90 ? 1 : 4);

  if (!cache_file_path.empty()) {
    // Persisted sessions use a session-local profile map so they deduplicate identical shapes
    // within the session while loading new or retuned tactics from the persistent cache rather
    // than reusing stale entries from the process-global map.
    gemmProfiler_->setPersistentCache(
        GetGlobalMatMulNBitsTacticCache(std::move(cache_file_path), cache_signature, cache_access.load),
        cache_access,
        s_profilerManager.getSessionProfileMap(this->GetSessionKey()));
  }
  const std::string tuning_results_prefix =
      info.GetConfigOptions().GetConfigOrDefault(gc::kSessionConfigTuningResultsPrefix, "");
  if (!tuning_results_prefix.empty()) {
    gemmProfiler_->setTuningResultsCache(GetGlobalMatMulNBitsTacticCache(
        gc::MatMulNBitsTacticCache::ResolveFilePath("", tuning_results_prefix, cache_signature), cache_signature,
        /*load*/ false));
  }

  auto allocator = this->Info().GetAllocator(OrtMemType::OrtMemTypeDefault);
  gemmProfiler_->setAllocator(allocator);
}

template <typename T>
void MatMulNBits<T>::RunGemmProfile(bool hasWeightOnlyCudaKernel, int min_m, int max_m) {
  // Number of 16-bit elements after casting int2/int4/int8 to fp16.
  int n_16b = static_cast<int>(N_ / (16 / nbits_));

  // Include the packing/kernel SM in the GEMM id so the SM80-compatibility and native SM90 kernels
  // (which need different tactics) do not share profiled configs for the same (N, K, dtype).
  const int kernel_sm = FpAIntBPackingSmForKernel();
  const auto dtype = std::is_same_v<T, BFloat16> ? onnxruntime::llm::nvinfer::DataType::kBF16
                                                 : onnxruntime::llm::nvinfer::DataType::kHALF;
  // Classify the scales before profiling, which has to time the GEMV that will run.
  const Tensor* scales = nullptr;
  if (tensor_core_gemv_ && nbits_ == 4 && !has_zero_points_ &&
      this->Info().TryGetConstantInput(MatMulNBits_Input_Scale, &scales) &&
      scales->Location().device.Type() == OrtDevice::GPU) {
    using onnxruntime::llm::kernels::fpA_intB_gemv::KernelType;
    auto scratch =
        IAllocator::MakeUniquePtr<int>(this->Info().GetAllocator(OrtMemType::OrtMemTypeDefault), 1);
    CUDA_CALL_THROW(onnxruntime::llm::kernels::fpA_intB_gemv::Int4ScalesAreShort(
        scales->DataRaw(),
        std::is_same_v<T, BFloat16> ? KernelType::BF16Int4Groupwise : KernelType::FP16Int4Groupwise,
        scales->Shape().Size(), scratch.get(), cudaStreamLegacy, short_scales_));
  }
  gemmId_ = GemmIdCore(n_16b, static_cast<int>(K_), dtype, kernel_sm, static_cast<int>(nbits_),
                       static_cast<int>(block_size_), has_zero_points_, hasWeightOnlyCudaKernel, has_bias_,
                       this->GetDeviceProp().name, wave_aware_gemv_, paired_gemv_mode_, this->GetDeviceId());

  GemmDims dims = {min_m, max_m, n_16b, K_};
  gemmId_.tensor_core = tensor_core_gemv_;
  gemmId_.swiglu = swiglu_;
  gemmId_.short_scales = short_scales_;
  gemmId_.overlapped = programmatic_launch_;
  gemmProfiler_->setShortScales(short_scales_);
  gemmProfiler_->profileTactics(weightOnlyGemmRunner_, gemmId_.dtype, dims, gemmId_, hasWeightOnlyCudaKernel);
}

template <typename T>
Status MatMulNBits<T>::PrePack_B([[maybe_unused]] const Tensor& tensor,
                                 [[maybe_unused]] AllocatorPtr alloc,
                                 [[maybe_unused]] cudaStream_t stream,
                                 [[maybe_unused]] bool& is_packed) {
  if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
    size_t n = static_cast<size_t>(N_);
    size_t k = static_cast<size_t>(K_);

    size_t packed_weight_bytes = n * k / (8 / nbits_);

    const uint8_t* blob_data = tensor.Data<uint8_t>();
    if (weight_prepacked_ != kMatMulNBitsWeightNotPrepacked) {
      ORT_ENFORCE(tensor.SizeInBytes() == packed_weight_bytes,
                  "Prepacked MatMulNBits weight size mismatch. Expected ", packed_weight_bytes,
                  " bytes, got ", tensor.SizeInBytes());

      // Keep device-resident prepacked weights as the original input to avoid a second GPU copy.
      if (tensor.Location().device.Type() == OrtDevice::GPU) {
        is_packed = false;
        return Status::OK();
      }

      fpA_intB_weight_buffer_ = IAllocator::MakeUniquePtr<void>(alloc, packed_weight_bytes, true);
      int8_t* preprocessed_weight = reinterpret_cast<int8_t*>(fpA_intB_weight_buffer_.get());
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(preprocessed_weight, blob_data, packed_weight_bytes, cudaMemcpyDefault, stream));
      CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
      DUMP_TENSOR_INIT();
      DUMP_TENSOR_D("preprocessed_weight", reinterpret_cast<uint8_t*>(preprocessed_weight), k, n * nbits_ / 8);
      is_packed = true;
      return Status::OK();
    }

    // uint8 does not need to be packed so we do not need to allocate extra space.
    IAllocatorUniquePtr<void> packed_transposed_weight_space = this->GetTransientScratchBuffer<void>(packed_weight_bytes);
    int8_t* packed_transposed_weight = reinterpret_cast<int8_t*>(packed_transposed_weight_space.get());

    fpA_intB_weight_buffer_ = IAllocator::MakeUniquePtr<void>(alloc, packed_weight_bytes, true);
    int8_t* preprocessed_weight = reinterpret_cast<int8_t*>(fpA_intB_weight_buffer_.get());

    if (nbits_ == 4) {
      // Transpose the weight and add default zero point.
      onnxruntime::llm::kernels::fpA_intB_gemv::unpack_uint4_transposed_to_int8_direct_cuda(
          stream, packed_transposed_weight, blob_data, static_cast<int>(n), static_cast<int>(k));
    } else if (nbits_ == 2) {
      onnxruntime::llm::kernels::fpA_intB_gemv::unpack_uint2_transposed_to_int8_direct_cuda(
          stream, packed_transposed_weight, blob_data, static_cast<int>(n), static_cast<int>(k));
    } else {
      onnxruntime::llm::kernels::fpA_intB_gemv::transpose_uint8_matrix_and_convert_to_int8(
          stream, packed_transposed_weight, blob_data, static_cast<int>(n), static_cast<int>(k));
    }

    using onnxruntime::llm::kernels::weight_only::QuantType;
    QuantType quant_type = nbits_ == 4 ? QuantType::W4_A16 : (nbits_ == 2 ? QuantType::W2_A16 : QuantType::W8_A16);

    // The LDSM row-permutation tile is 8 * kInterleave rows: 16 for 8-bit, 32 for 4-bit, 64 for 2-bit.
    auto permutation_map_buffer = this->GetTransientScratchBuffer<int32_t>(64);
    onnxruntime::llm::kernels::weight_only::preprocess_weights_for_mixed_gemm_cuda(
        stream,
        FpAIntBPackingSmForKernel(),
        preprocessed_weight,
        packed_transposed_weight,
        permutation_map_buffer.get(),
        {static_cast<size_t>(k), static_cast<size_t>(n)},
        quant_type);

    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
    DUMP_TENSOR_INIT();
    DUMP_TENSOR_D("packed transposed_weight in GPU", packed_transposed_weight, k, n * nbits_ / 8);
    DUMP_TENSOR_D("preprocessed_weight", reinterpret_cast<uint8_t*>(preprocessed_weight), k, n * nbits_ / 8);
    is_packed = true;
  }

  return Status::OK();
}

template <typename T>
Status MatMulNBits<T>::PrePack_Scale([[maybe_unused]] const Tensor& tensor,
                                     [[maybe_unused]] AllocatorPtr alloc,
                                     [[maybe_unused]] cudaStream_t stream) {
  if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
    size_t n = static_cast<size_t>(N_);
    size_t k = static_cast<size_t>(K_);

    const size_t k_blocks = (k + block_size_ - 1) / block_size_;
    const size_t scale_bytes = SafeInt<size_t>(n) * k_blocks * sizeof(T);

    fpA_intB_scale_buffer_ = IAllocator::MakeUniquePtr<void>(alloc, scale_bytes, true);  // Transient buffer.

    typedef typename onnxruntime::cuda::OrtToCudaType<T>::type CudaT;
    CudaT* transposed_scales = reinterpret_cast<CudaT*>(fpA_intB_scale_buffer_.get());

    onnxruntime::llm::kernels::fpA_intB_gemv::launch_transpose_scale_kernel<CudaT>(
        stream, reinterpret_cast<const CudaT*>(tensor.Data<T>()), transposed_scales, static_cast<int>(n), static_cast<int>(k_blocks));
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

    DUMP_TENSOR_INIT();
    DUMP_TENSOR_D("transposed_scales", transposed_scales, static_cast<int>(k_blocks), static_cast<int>(n));

    if (fp8_prefill_ && dequant_gemm_min_m_ > 0) {
      ORT_RETURN_IF_ERROR(CheckFp8PrefillScales(stream));
    }
  }
  return Status::OK();
}

template <typename T>
Status MatMulNBits<T>::CheckFp8PrefillScales([[maybe_unused]] cudaStream_t stream) {
#if ORT_MATMUL_NBITS_FP8_PREFILL
  namespace wo = onnxruntime::llm::kernels::fpA_intB_gemv;
  const size_t n = static_cast<size_t>(N_);
  auto col_scales = this->template GetTransientScratchBuffer<float>(2 * n);
  fp8_prefill_ = wo::int4_column_scales_to_fp8(
      std::is_same_v<T, BFloat16> ? wo::KernelType::BF16Int4Groupwise : wo::KernelType::FP16Int4Groupwise,
      fpA_intB_scale_buffer_.get(), col_scales.get(), col_scales.get() + n, static_cast<int>(N_),
      static_cast<int>(K_), static_cast<int>(block_size_), static_cast<int>(N_), stream);
  if (fp8_prefill_) {
    std::vector<float> host_scales(n);
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(host_scales.data(), col_scales.get(), n * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
    constexpr double kE4M3Max = 448.0;
    const double max_sum = kE4M3Max * kE4M3Max * static_cast<double>(K_);
    const double max_scale = *std::max_element(host_scales.begin(), host_scales.end());
    fp8_prefill_ = max_sum * max_scale <= std::numeric_limits<float>::max();
  }
#endif
  return Status::OK();
}

template <typename T>
Status MatMulNBits<T>::PrePack_ZeroPoint([[maybe_unused]] const Tensor& tensor,
                                         [[maybe_unused]] AllocatorPtr alloc,
                                         [[maybe_unused]] cudaStream_t stream) {
  if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
    size_t n = static_cast<size_t>(N_);
    size_t k = static_cast<size_t>(K_);

    size_t k_blocks = (k + block_size_ - 1) / block_size_;
    size_t scale_bytes = n * k_blocks * sizeof(T);

    typedef typename onnxruntime::cuda::OrtToCudaType<T>::type CudaT;
    const CudaT* transposed_scales = reinterpret_cast<const CudaT*>(fpA_intB_scale_buffer_.get());

    fpA_intB_zero_buffer_ = IAllocator::MakeUniquePtr<void>(alloc, scale_bytes, true);  // Transient buffer.
    CudaT* scaled_zero_points = reinterpret_cast<CudaT*>(fpA_intB_zero_buffer_.get());

    constexpr float kDefaultZeroPoint2Bit = 2.0f;
    constexpr float kDefaultZeroPoint4Bit = 8.0f;
    constexpr float kDefaultZeroPoint8Bit = 128.0f;
    const float default_zero_point = nbits_ == 4 ? kDefaultZeroPoint4Bit
                                                 : (nbits_ == 2 ? kDefaultZeroPoint2Bit : kDefaultZeroPoint8Bit);
    const auto* zero_points_data = tensor.DataRaw();

    // The scaled zero point will be zero for the default zero point, so there is no need to scale when it is nullptr.
    if (!tensor.IsDataType<T>()) {  // zero point is uint8_t type
      if (nbits_ == 4) {
        onnxruntime::llm::kernels::fpA_intB_gemv::launch_scaled_zero_point_kernel<4, CudaT, uint8_t>(
            stream, reinterpret_cast<const uint8_t*>(zero_points_data),
            transposed_scales, scaled_zero_points, static_cast<int>(n), static_cast<int>(k_blocks), default_zero_point);
      } else if (nbits_ == 2) {
        onnxruntime::llm::kernels::fpA_intB_gemv::launch_scaled_zero_point_kernel<2, CudaT, uint8_t>(
            stream, reinterpret_cast<const uint8_t*>(zero_points_data),
            transposed_scales, scaled_zero_points, static_cast<int>(n), static_cast<int>(k_blocks), default_zero_point);
      } else {
        onnxruntime::llm::kernels::fpA_intB_gemv::launch_scaled_zero_point_kernel<0, CudaT, uint8_t>(
            stream, reinterpret_cast<const uint8_t*>(zero_points_data),
            transposed_scales, scaled_zero_points, static_cast<int>(n), static_cast<int>(k_blocks), default_zero_point);
      }
    } else {  // zero point is not uint8_t type
      onnxruntime::llm::kernels::fpA_intB_gemv::launch_scaled_zero_point_kernel<0, CudaT, CudaT>(
          stream, reinterpret_cast<const CudaT*>(zero_points_data),
          transposed_scales, scaled_zero_points, static_cast<int>(n), static_cast<int>(k_blocks), default_zero_point);
    }
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));

    DUMP_TENSOR_INIT();
    DUMP_TENSOR_D("scaled_zero_points", scaled_zero_points, static_cast<int>(k_blocks), static_cast<int>(n));
  }
  return Status::OK();
}
#endif

#if !defined(BUILD_CUDA_EP_AS_PLUGIN)
template <typename T>
Status MatMulNBits<T>::DeclareWorkspaceRequirements(
    gsl::span<const WorkspaceInputShape> input_shapes,
    /*out*/ InlinedVector<WorkspaceRequirement>& requirements) const {
  requirements.clear();
  const auto& input_a = GetWorkspaceInputShape(input_shapes, 0);
  if (input_a.GetState() == WorkspaceInputShapeState::Missing) {
    return Status::OK();
  }

#if USE_FPA_INTB_GEMM
  if (has_fpA_intB_gemm_) {
    if (weightOnlyGemmRunner_ == nullptr) {
      return Status::OK();
    }

    const TensorShape* a_shape = input_a.GetShape();
    // Plain values instead of std::optional<int64_t> keep GCC's -Wmaybe-uninitialized from tracking the payload.
    bool has_m = false;
    int64_t m_or_max = std::numeric_limits<int64_t>::max();
    if (a_shape != nullptr) {
      if (const auto m = ComputeMatMulNBitsLeadingDimProduct(a_shape->GetDims()); m.has_value()) {
        has_m = true;
        m_or_max = *m;
      }
    }
    const auto& input_defs = this->Node().InputDefs();
    const auto static_m = StaticLeadingDimProduct(input_defs.empty() ? nullptr : input_defs[0]);
    // Shape hints alone cannot prove an empty runtime output.
    if (has_m && m_or_max == 0 && static_m != std::optional<int64_t>{0}) {
      return Status::OK();
    }
    if (!has_m && m_chunk_size_ <= 0) {
      return Status::OK();
    }
    // A maximum M may be chunked while smaller admitted M values remain unchunked.
    const int64_t workspace_m =
        has_m && static_m.has_value() && m_or_max == *static_m
            ? FpAIntBRowsPerLaunch(m_or_max)
            : MatMulNBitsFpAIntBMaxRowsPerLaunch(m_or_max, m_chunk_size_, m_chunk_min_rows_, force_chunked_);
    std::optional<size_t> ws;
    try {
      ws = onnxruntime::llm::kernels::cutlass_kernels::ComputeFpAIntBGemmWorkspaceSize(
          SafeInt<int>(workspace_m), SafeInt<int>(N_), SafeInt<int>(K_),
          FpAIntBPackingSmForKernel(), this->GetDeviceProp().multiProcessorCount);
    } catch (const OnnxRuntimeException&) {
      return Status::OK();
    }
    if (ws.has_value()) {
      size_t declared_bytes = *ws;
      // The INT8 threshold applies to total M, even when GEMM launch rows are capped.
      if (dequant_gemm_min_m_ > 0 && (!has_m || m_or_max >= dequant_gemm_min_m_)) {
        declared_bytes = std::max(declared_bytes, DequantGemmScratchBytes());
      }
      // The W8A8 route also applies to total M; its scratch grows with M up to the rows of one launch.
      const bool w8a8_reachable = w8a8_min_m_ > 0 && (!has_m || m_or_max >= w8a8_min_m_);
      if (w8a8_reachable) {
        declared_bytes = std::max(declared_bytes, MatMulNBitsW8A8ScratchBytes(m_or_max, N_, K_, nbits_, w8a8_fused_,
                                                                              swiglu_, this->GetDeviceProp()));
      }
      // The FP8 prefill route replaces the dequantize + cuBLAS route at the same M; its scratch grows with M up to one
      // chunk of FP8 activation rows.
      if (fp8_prefill_ && dequant_gemm_min_m_ > 0 && (!has_m || m_or_max >= dequant_gemm_min_m_)) {
        declared_bytes = std::max(declared_bytes, MatMulNBitsFp8PrefillScratchBytes(m_or_max, N_, K_, sizeof(T)));
      }
      requirements.push_back(WorkspaceRequirement{declared_bytes, /*slot_id=*/0, /*alignment_bytes=*/0});
      if (swiglu_) {
        // The activation="swiglu" staging buffer is live together with the GEMM workspace.
        const int64_t staging_rows =
            std::max(workspace_m, w8a8_reachable && w8a8_fused_ ? MatMulNBitsW8A8SwiGluStagingRows(m_or_max) : 0);
        requirements.push_back(WorkspaceRequirement{
            static_cast<size_t>(SafeInt<size_t>(staging_rows) * N_ * sizeof(T)), /*slot_id=*/1, /*alignment_bytes=*/0});
      }
    }
    return Status::OK();
  }
#endif

  const auto legacy_plan = ComputeMatMulNBitsLegacyWorkspacePlan(
      N_, K_, block_size_, sizeof(T), /*can_chunk=*/!has_g_idx_, force_chunked_, chunk_target_rows_);
  if (legacy_plan.has_value()) {
    requirements.push_back(
        WorkspaceRequirement{legacy_plan->workspace_bytes, /*slot_id=*/0, /*alignment_bytes=*/0});
  }
  return Status::OK();
}
#endif

#if USE_FPA_INTB_GEMM
template <typename T>
Status MatMulNBits<T>::ComputeFp8Prefill(OpKernelContext* ctx, const void* a_data, void* out_data, int m, int n,
                                         int k, const void* weight, int chunk_m, bool& done) const {
  done = false;
#if ORT_MATMUL_NBITS_FP8_PREFILL
  namespace wo = onnxruntime::llm::kernels::fpA_intB_gemv;
  using CudaT = typename onnxruntime::cuda::OrtToCudaType<T>::type;
  const auto aligned16 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  if (n % wo::dequantize_int4_slice_columns() != 0 || k % 16 != 0 || !aligned16(a_data) || !aligned16(out_data)) {
    return Status::OK();
  }
  cublasLtHandle_t lt = GetCublasLtHandle(ctx);
  if (lt == nullptr) {
    return Status::OK();
  }
  cudaStream_t stream = this->Stream(ctx);
  const auto type = std::is_same_v<T, BFloat16> ? wo::KernelType::BF16Int4Groupwise : wo::KernelType::FP16Int4Groupwise;
  const cudaDataType_t out_type = std::is_same_v<T, BFloat16> ? CUDA_R_16BF : CUDA_R_16F;
  const int slice = static_cast<int>(FpAIntBDequantGemmSliceColumns(n, k, sizeof(T)));
  const int row_chunk = static_cast<int>(std::min<int64_t>(m, kFp8PrefillRowChunk));
  const auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t{255u}; };
  const size_t scratch_bytes = MatMulNBitsFp8PrefillScratchBytes(m, n, k, sizeof(T));
  auto scratch = this->template GetScratchBuffer<uint8_t>(scratch_bytes, this->GetComputeStream(ctx));
  uint8_t* cursor = scratch.get();
  const auto carve = [&cursor, &align256](size_t bytes) {
    uint8_t* p = cursor;
    cursor += align256(bytes);
    return p;
  };
  uint8_t* w8 = carve(static_cast<size_t>(slice) * k);
  auto* w_scale = reinterpret_cast<float*>(carve(static_cast<size_t>(slice) * sizeof(float)));
  auto* w_inv = reinterpret_cast<float*>(carve(static_cast<size_t>(slice) * sizeof(float)));
  uint8_t* a8 = carve(static_cast<size_t>(row_chunk) * k);
  auto* a_scale = reinterpret_cast<float*>(carve(static_cast<size_t>(row_chunk) * sizeof(float)));
  void* lt_workspace = carve(kFp8PrefillLtWorkspaceBytes);
  // activation="swiglu" stages each slice's product for at most chunk_m rows (as the BF16/FP16 route does).
  IAllocatorUniquePtr<void> swiglu_staging;
  size_t swiglu_staging_bytes = 0;
  if (swiglu_) {
    swiglu_staging_bytes = static_cast<size_t>(std::min(chunk_m, row_chunk)) * std::min(slice, n) * sizeof(T);
    swiglu_staging = this->template GetScratchBuffer<void>(swiglu_staging_bytes, this->GetComputeStream(ctx));
  }
  const auto* scales = reinterpret_cast<const CudaT*>(fpA_intB_scale_buffer_.get());
  // Any launch may be declined: cuBLASLt picks an algorithm for each shape and output alignment, and the last chunk or
  // slice differs from the others. `done` then stays false and the caller computes the whole output on the BF16/FP16
  // route, over whatever earlier launches wrote.
  int launch = 0;
  for (int r0 = 0; r0 < m; r0 += row_chunk) {
    const int rows = std::min(row_chunk, m - r0);
    if (!wo::quantize_rows_to_fp8(type, static_cast<const CudaT*>(a_data) + static_cast<int64_t>(r0) * k, a8,
                                  a_scale, rows, k, stream)) {
      return Status::OK();
    }
    for (int c0 = 0; c0 < n; c0 += slice) {
      const int cols = std::min(slice, n - c0);
      const auto* slice_weight = static_cast<const uint8_t*>(weight) + static_cast<size_t>(c0) * k / 2;
      if (!wo::dequantize_int4_interleaved_to_fp8(type, slice_weight, scales + c0, w8, w_scale, w_inv, cols, k,
                                                  static_cast<int>(block_size_), n, stream)) {
        return Status::OK();
      }
      for (int s0 = 0; s0 < rows; s0 += (swiglu_ ? chunk_m : rows)) {
        const int sub_rows = swiglu_ ? std::min(chunk_m, rows - s0) : rows;
        void* d = swiglu_ ? swiglu_staging.get()
                          : static_cast<void*>(static_cast<CudaT*>(out_data) + static_cast<int64_t>(r0) * n + c0);
        bool ran = false;
        if (launch++ != fp8_prefill_declined_launch_for_test_) {
          ORT_RETURN_IF_ERROR(RunFp8OuterVecGemm(lt, out_type, w8, w_scale, a8 + static_cast<size_t>(s0) * k,
                                                 a_scale + s0, d, cols, sub_rows, k, swiglu_ ? cols : n, lt_workspace,
                                                 kFp8PrefillLtWorkspaceBytes, stream, ran));
        }
        if (!ran) {
          return Status::OK();
        }
        if (swiglu_) {
          ORT_RETURN_IF_ERROR(LaunchSwiGLUBlock4<T>(
              stream, sub_rows, cols, static_cast<const T*>(swiglu_staging.get()), cols,
              reinterpret_cast<T*>(static_cast<CudaT*>(out_data) + static_cast<int64_t>(r0 + s0) * (n / 2) + c0 / 2),
              n / 2));
        }
      }
    }
  }
  done = true;
  last_compute_workspace_bytes_.store(scratch_bytes + swiglu_staging_bytes, std::memory_order_relaxed);
  if (fp_a_int_b_debug_) {
    std::cout << "[fpA_intB_debug] M=" << m << " N=" << n << " K=" << k << " nbits=" << nbits_
              << " block_size=" << block_size_ << " kernel=fp8 cuBLASLt" << std::endl;
  }
#else
  ORT_UNUSED_PARAMETER(ctx);
  ORT_UNUSED_PARAMETER(a_data);
  ORT_UNUSED_PARAMETER(out_data);
  ORT_UNUSED_PARAMETER(m);
  ORT_UNUSED_PARAMETER(n);
  ORT_UNUSED_PARAMETER(k);
  ORT_UNUSED_PARAMETER(weight);
  ORT_UNUSED_PARAMETER(chunk_m);
#endif
  return Status::OK();
}
#endif

template <typename T>
Status MatMulNBits<T>::ComputeInternal(OpKernelContext* ctx) const {
#if USE_FPA_INTB_GEMM
  // TEST verification hook only. Record every invocation, including validation failures, empty
  // outputs, and GEMV/non-fpA_intB paths, so the value always describes the latest call.
  last_compute_workspace_bytes_.store(0, std::memory_order_relaxed);
#endif

  if constexpr (std::is_same_v<T, BFloat16>) {
    if (sm_ < 80) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "BFloat16 MatMulNBits is not supported on cuda device with compute capability < 8.0");
    }
  }

  const Tensor* a = ctx->Input<Tensor>(0);
  const Tensor* reorder_idx = ctx->Input<Tensor>(4);
  const Tensor* bias = ctx->Input<Tensor>(5);

#if USE_FPA_INTB_GEMM
  const Tensor* b = is_prepacked_weight_ ? nullptr : ctx->Input<Tensor>(1);
  const Tensor* scales = is_prepacked_scale_ ? nullptr : ctx->Input<Tensor>(2);
  const Tensor* zero_points = is_prepacked_zero_point_ ? nullptr : ctx->Input<Tensor>(3);
  const uint8_t* blob_data = is_prepacked_weight_ ? nullptr : b->Data<uint8_t>();
  const auto* scales_data = is_prepacked_scale_ ? nullptr : scales->Data<T>();
  const auto* zero_points_data = (is_prepacked_zero_point_ || zero_points == nullptr) ? nullptr : zero_points->DataRaw();
#else
  const Tensor* b = ctx->Input<Tensor>(1);
  const Tensor* scales = ctx->Input<Tensor>(2);
  const Tensor* zero_points = ctx->Input<Tensor>(3);
  const uint8_t* blob_data = b->Data<uint8_t>();
  const auto* scales_data = scales->Data<T>();
  const auto* zero_points_data = zero_points == nullptr ? nullptr : zero_points->DataRaw();
#endif
  if (b != nullptr && b->Shape().Size() == 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                           "CUDA MatMulNBits does not support empty B weights yet.");
  }
  const auto* bias_data = bias == nullptr ? nullptr : bias->Data<T>();

  ORT_RETURN_IF_ERROR(matmul_nbits_helper::CheckInputs<Tensor>(
      a, b, scales, zero_points, reorder_idx, bias, N_, K_, block_size_, nbits_));
  ORT_RETURN_IF(nbits_ == 2 && reorder_idx != nullptr,
                "CUDA MatMulNBits does not support g_idx (reorder_idx) for 2-bit weights.");

  const auto* a_data = a->Data<T>();
  const auto* reorder_idx_data = reorder_idx == nullptr ? nullptr : reorder_idx->Data<int32_t>();

  constexpr bool transa = false;
  constexpr bool transb = true;
  MatMulComputeHelper helper;
  TensorShape b_shape({N_, K_});
  ORT_RETURN_IF_ERROR(helper.Compute(a->Shape(), b_shape, transa, transb));

  TensorShape y_shape = helper.OutputShape();
  if (swiglu_) {
    y_shape[y_shape.NumDimensions() - 1] = N_ / 2;
  }
  Tensor* Y = ctx->Output(0, y_shape);

  // Empty input (M == 0) produces an empty output; nothing reads the weights or g_idx.
  if (Y->Shape().Size() == 0) {
    return Status::OK();
  }

  cudaStream_t stream = this->Stream(ctx);
  if (reorder_idx != nullptr) {
    const int64_t k_blocks = K_ / block_size_ + (K_ % block_size_ != 0);
    if (!group_index_is_initializer_) {
      ORT_RETURN_IF_ERROR(ValidateGroupIndexRange(reorder_idx, k_blocks, stream));
    } else if (!is_group_index_validated_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lock(group_index_validation_mutex_);
      if (!is_group_index_validated_.load(std::memory_order_relaxed)) {
        ORT_RETURN_IF_ERROR(ValidateGroupIndexRange(reorder_idx, k_blocks, stream));
        is_group_index_validated_.store(true, std::memory_order_release);
      }
    }
  }

  typedef typename onnxruntime::cuda::OrtToCudaType<T>::type CudaT;

  int m = SafeInt<int>(helper.M());
  int n = SafeInt<int>(helper.N());
  int k = SafeInt<int>(helper.K());
  DUMP_TENSOR_INIT();

#if USE_FPA_INTB_GEMM
  CudaT* out_data = reinterpret_cast<CudaT*>(Y->MutableData<T>());

  if constexpr (std::is_same<T, MLFloat16>::value || std::is_same<T, BFloat16>::value) {
    if (has_fpA_intB_gemm_) {
      // We expect weight/scale/zero_point(optional) inputs are initializers and have been prepacked.
      // A non-prepacked node can opt out by setting session config ep.cuda.fpa_intb_gemm=0 (or env
      // ORT_FPA_INTB_GEMM=0) if those tensors cannot be prepacked (it is rare).
      const bool has_fpA_intB_weight = is_prepacked_weight_ || weight_prepacked_ != kMatMulNBitsWeightNotPrepacked;
      ORT_ENFORCE(has_fpA_intB_weight && is_prepacked_scale_ && (is_prepacked_zero_point_ || !has_zero_points_),
                  "To use fpA_intB_gemm, prepacking must be done on weight, scale and zero point.");

      const void* fpA_intB_weight = is_prepacked_weight_ ? fpA_intB_weight_buffer_.get() : static_cast<const void*>(blob_data);

      // During CUDA graph capture we must not lazily profile: profiling launches kernels, records
      // and synchronizes events, and allocates/frees scratch, all of which are illegal while the
      // compute stream is being captured. Fall back to a lookup of an already-profiled bucket
      // (warmup runs before capture populate these); only outside capture do we allow lazy
      // single-bucket profiling. Note: a null cudaStream_t is the default stream (a valid capture
      // target under per-thread default streams), so query the capture status unconditionally.
      const bool stream_is_capturing = onnxruntime::llm::common::isCapturing(stream);

      // Env-gated diagnostics (ORT_FPA_INTB_DEBUG=1): dump the selected tactic, the kernel path
      // (GEMV CUDA kernel vs CUTLASS GEMM), the weight format, and the device/packing SM so that
      // SM90 layout-selection issues can be traced.
      const bool fpA_intB_debug = fp_a_int_b_debug_;

      using onnxruntime::llm::kernels::fpA_intB_gemv::KernelType;
      KernelType cuda_kernel_type;
      if constexpr (std::is_same<T, MLFloat16>::value) {
        cuda_kernel_type = nbits_ == 8   ? KernelType::FP16Int8Groupwise
                           : nbits_ == 4 ? KernelType::FP16Int4Groupwise
                                         : KernelType::FP16Int2Groupwise;
      } else if constexpr (std::is_same<T, BFloat16>::value) {
        cuda_kernel_type = nbits_ == 8   ? KernelType::BF16Int8Groupwise
                           : nbits_ == 4 ? KernelType::BF16Int4Groupwise
                                         : KernelType::BF16Int2Groupwise;
      }

      if constexpr (std::is_same_v<T, BFloat16>) {
        // 17..32 rows of a narrow projection: the tensor-core GEMV's three- and four-row-tile kernels beat every CUTLASS
        // tactic there, and the tactic profiler only weighs the GEMV up to 16 rows.
        if (sm_ == 90 && nbits_ == 4 && m > 16 && m <= 32 && tensor_core_gemv_ && !bias_data && !swiglu_ &&
            !has_zero_points_ && FpAIntBPackingSmForKernel() == 80 && !ctx->GetUseDeterministicCompute()) {
          onnxruntime::llm::kernels::fpA_intB_gemv::Params params(
              a_data, nullptr, fpA_intB_weight, fpA_intB_scale_buffer_.get(), nullptr, nullptr, out_data, 1.f, m, n, k,
              static_cast<int>(block_size_), cuda_kernel_type);
          SetOverlap(params);
          params.short_scales = short_scales_;
          params.device_sm = sm_;
          params.device_sm_count = GetDeviceProp().multiProcessorCount;
          if (onnxruntime::llm::kernels::fpA_intB_gemv::LaunchBf16Int4TcGemvWide(params, stream)) {
            last_compute_workspace_bytes_.store(0, std::memory_order_relaxed);
            if (fpA_intB_debug) {
              std::cout << "[fpA_intB_debug] M=" << m << " N=" << n << " K=" << k << " nbits=" << nbits_
                        << " block_size=" << block_size_ << " kernel=int4 tc GEMV (wide)"
                        << " overlap=" << params.overlapped << std::endl;
            }
            return Status::OK();
          }
        }
      }

#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
      if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
        namespace tma = onnxruntime::llm::kernels::tma_gemv;
        if (m <= tma::kMaxRows && sm_ == 120 && nbits_ == 4 && block_size_ == 32 && programmatic_launch_ &&
            HasConstantWeights() && tensor_core_gemv_ && short_scales_ && !bias_data && !has_zero_points_ &&
            FpAIntBPackingSmForKernel() == 80) {
          tma::Params params{};
          params.format = tma::WeightFormat::kInt4;
          params.act = a_data;
          params.weights = fpA_intB_weight;
          params.weight_scales = fpA_intB_scale_buffer_.get();
          params.out = out_data;
          params.m = static_cast<int>(m);
          params.n = static_cast<int>(n);
          params.k = static_cast<int>(k);
          params.is_bf16 = std::is_same_v<T, BFloat16>;
          params.swiglu = swiglu_;
          static const bool enabled = ParseEnvironmentVariableWithDefault<int>("ORT_TMA_GEMV", 1) != 0;
          if (enabled && tma::IsSupported(params, sm_) && tma::Launch(params, stream)) {
            last_compute_workspace_bytes_.store(0, std::memory_order_relaxed);
            if (fpA_intB_debug) {
              std::cout << "[fpA_intB_debug] M=" << m << " N=" << n << " K=" << k << " nbits=" << nbits_
                        << " block_size=" << block_size_ << " kernel=tma GEMV" << std::endl;
            }
            return CUDA_CALL(cudaGetLastError());
          }
        }
      }
#endif

      if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
        static const int int4_tc_short_gemm_env =
            ParseEnvironmentVariableWithDefault<int>("ORT_INT4_TC_SHORT_GEMM", -1);
        const bool want_explicit_short = short_gemm_ && m <= 16;
        // When ORT_INT4_TC_SHORT_GEMM is unset (-1), use the Tensor Core short-M kernel on SM 12.x
        // whenever wave_aware_gemv_ does not cover the shape: BFloat16 (8 < M <= 32, e.g. UBTree
        // drafter) and MLFloat16 above wave_aware_gemv_'s M=16 ceiling (16 < M <= 32), or 8 < M <= 32
        // when wave_aware_gemv_ is off. Explicit 0/1 overrides disable or enable 8 < M <= 32.
        const int auto_min_m =
            int4_tc_short_gemm_env > 0
                ? 8
                : (int4_tc_short_gemm_env == 0
                       ? 33
                       : ((std::is_same_v<T, MLFloat16> && wave_aware_gemv_) ? 16 : 8));
        const bool want_auto_short = short_gemm_auto_ && m > auto_min_m && m <= 32;
        if ((want_explicit_short || want_auto_short) && tensor_core_gemv_ && !bias_data && !swiglu_ &&
            !ctx->GetUseDeterministicCompute()) {
          onnxruntime::llm::kernels::fpA_intB_gemv::Params params(
              a_data, nullptr, fpA_intB_weight, fpA_intB_scale_buffer_.get(), nullptr, nullptr, out_data,
              1.f, m, n, k, static_cast<int>(block_size_), cuda_kernel_type);
          params.device_sm = sm_;
          params.device_sm_count = GetDeviceProp().multiProcessorCount;
          SetOverlap(params);
          const int max_short_m = want_explicit_short ? 16 : 32;
          const bool launched = std::is_same_v<T, BFloat16>
                                    ? onnxruntime::llm::kernels::fpA_intB_gemv::LaunchBf16Int4ShortGemm(
                                          params, stream, max_short_m)
                                    : onnxruntime::llm::kernels::fpA_intB_gemv::LaunchFp16Int4ShortGemm(
                                          params, stream, max_short_m);
          if (launched) {
            last_compute_workspace_bytes_.store(0, std::memory_order_relaxed);
            if (fpA_intB_debug) {
              std::cout << "[fpA_intB_debug] M=" << m << " N=" << n << " K=" << k << " nbits=" << nbits_
                        << " block_size=" << block_size_
                        << (want_explicit_short ? " kernel=short GEMM" : " kernel=int4 tc short GEMM")
                        << " overlap=" << params.overlapped << std::endl;
            }
            return CUDA_CALL(cudaGetLastError());
          }
        }
      }

      if constexpr (std::is_same_v<T, BFloat16>) {
        // The tactic profiler times a kernel alone, so it cannot see that this one overlaps its neighbors. Launches that
        // cannot overlap them, or have activations bound at an element offset, use the tuned tactic below.
        if (programmatic_launch_ && tensor_core_gemv_ && nbits_ == 8 && m <= 8 && k >= 2048 && !has_zero_points_ &&
            !bias_data && FpAIntBPackingSmForKernel() == 80 && !ctx->GetUseDeterministicCompute()) {
          onnxruntime::llm::kernels::fpA_intB_gemv::Params params(
              a_data, nullptr, fpA_intB_weight, fpA_intB_scale_buffer_.get(), nullptr, nullptr, out_data,
              1.f, m, n, k, static_cast<int>(block_size_), cuda_kernel_type);
          params.device_sm = sm_;
          params.device_sm_count = GetDeviceProp().multiProcessorCount;
          params.tensor_core = true;
          params.debug = fpA_intB_debug;
          SetOverlap(params);
          if (onnxruntime::llm::kernels::fpA_intB_gemv::LaunchBf16Int8TcGemvOverlapping(params, stream)) {
            last_compute_workspace_bytes_.store(0, std::memory_order_relaxed);
            if (fpA_intB_debug) {
              std::cout << "[fpA_intB_debug] M=" << m << " N=" << n << " K=" << k << " nbits=" << nbits_
                        << " block_size=" << block_size_ << " kernel=int8 tc GEMV" << std::endl;
            }
            return Status::OK();
          }
        }
        static const bool int8_short_gemm =
            ParseEnvironmentVariableWithDefault<int>("ORT_INT8_TC_SHORT_GEMM", 1) != 0;
        if (int8_short_gemm && tensor_core_gemv_ && nbits_ == 8 && m > 8 && m <= 32 &&
            !has_zero_points_ && !bias_data && FpAIntBPackingSmForKernel() == 80 &&
            !ctx->GetUseDeterministicCompute()) {
          onnxruntime::llm::kernels::fpA_intB_gemv::Params params(
              a_data, nullptr, fpA_intB_weight, fpA_intB_scale_buffer_.get(), nullptr, nullptr, out_data,
              1.f, m, n, k, static_cast<int>(block_size_), cuda_kernel_type);
          params.device_sm = sm_;
          params.device_sm_count = GetDeviceProp().multiProcessorCount;
          if (onnxruntime::llm::kernels::fpA_intB_gemv::LaunchBf16Int8ShortGemm(params, stream)) {
            last_compute_workspace_bytes_.store(0, std::memory_order_relaxed);
            if (fpA_intB_debug) {
              std::cout << "[fpA_intB_debug] M=" << m << " N=" << n << " K=" << k << " nbits=" << nbits_
                        << " block_size=" << block_size_ << " kernel=int8 short GEMM" << std::endl;
            }
            return CUDA_CALL(cudaGetLastError());
          }
        }
      }

      // Rows of A are independent, so a large M runs as row chunks. The workspace and any lazily
      // profiled M bucket are then bounded by the chunk instead of the full M.
      const int chunk_m = static_cast<int>(FpAIntBRowsPerLaunch(m));
      const auto profile_capture_fallback = [&]() {
        if (graph_capture_enabled_) {
          // Warmup takes a scratch-based route, but capture needs CUTLASS tactics and cannot profile them.
          gemmProfiler_->getBestConfigOrProfile(chunk_m, gemmId_);
          if (m % chunk_m != 0) {
            gemmProfiler_->getBestConfigOrProfile(m % chunk_m, gemmId_);
          }
        }
      };

      // W8A8 INT8 Tensor Core fast path for large-M (prefill) MatMulNBits:
      // Consumer Blackwell delivers 4x higher INT8 TOPS than BF16 FP32-acc TFLOPS.
      // Unpack SM80 groupwise weights once into INT8 with one scale per output column, quantize activation rows to
      // INT8, multiply with INT32 sums and apply the row and column scales. SM 12.x keeps the sums in registers; other
      // devices, and less aligned tensors, run chunked cublasGemmEx(CUDA_R_8I -> CUDA_R_32I) with an epilogue kernel.
      {
        // Tensors bound at an offset that no W8A8 kernel can take fall back to the paths below.
        const W8A8Kernel w8a8_kernel = SelectW8A8Kernel(w8a8_fused_, nbits_, n, k, swiglu_, a_data, out_data);
        // Rounding activations to INT8 is allowed when the node asks for INT8 compute (accuracy_level 4)
        // or when explicitly opted in via ep.cuda.matmul_nbits_w8a8_prefill on default accuracy_level 0;
        // w8a8_min_m_ is 0 otherwise.
        if (w8a8_min_m_ > 0 && m >= w8a8_min_m_ && w8a8_kernel != W8A8Kernel::kNone && !stream_is_capturing &&
            !ctx->GetUseDeterministicCompute()) {
          profile_capture_fallback();
#if defined(ORT_ENABLE_SM120_KERNELS)
          if (w8a8_kernel == W8A8Kernel::kFused) {
            namespace fused = onnxruntime::llm::kernels::w8a8_prefill;
            const cudaDeviceProp& device_prop = this->GetDeviceProp();
            const size_t scratch_bytes = MatMulNBitsW8A8FusedScratchBytes(m, n, k, device_prop);
            auto scratch = this->template GetScratchBuffer<uint8_t>(scratch_bytes, this->GetComputeStream(ctx));
            fused::Params params{};
            params.input = a_data;
            params.weights = static_cast<const uint8_t*>(fpA_intB_weight);
            params.weight_scales = fpA_intB_scale_buffer_.get();
            params.output = out_data;
            params.num_rows = static_cast<int>(m);
            params.n = static_cast<int>(n);
            params.k = static_cast<int>(k);
            params.block_size = static_cast<int>(block_size_);
            params.weight_bits = static_cast<int>(nbits_);
            params.is_bf16 = std::is_same_v<T, BFloat16>;
            IAllocatorUniquePtr<T> staging;
            size_t staging_bytes = 0;
            Status swiglu_status = Status::OK();
            if (swiglu_) {
              const int64_t staged_rows = MatMulNBitsW8A8SwiGluStagingRows(m);
              staging_bytes = static_cast<size_t>(staged_rows) * n * sizeof(T);
              staging = this->template GetScratchBuffer<T>(static_cast<size_t>(staged_rows) * n,
                                                           this->GetComputeStream(ctx));
              params.output = staging.get();
              params.max_rows_per_launch = kW8A8SwiGluRows;
              params.consume = [&](int first_row, int num_rows) {
                if (!swiglu_status.IsOK()) return;
                swiglu_status = LaunchSwiGLUBlock4<T>(stream, num_rows, n, staging.get(), n,
                                                      reinterpret_cast<T*>(out_data) + static_cast<int64_t>(first_row) * (n / 2),
                                                      n / 2);
              };
            }
            fused::Launch(params, scratch.get(), device_prop.multiProcessorCount, device_prop.integrated != 0, stream);
            ORT_RETURN_IF_ERROR(swiglu_status);
            last_compute_workspace_bytes_.store(scratch_bytes + staging_bytes, std::memory_order_relaxed);
            if (fpA_intB_debug) {
              std::cout << "[fpA_intB_debug] M=" << m << " N=" << n << " K=" << k << " nbits=" << nbits_
                        << " block_size=" << block_size_ << " kernel=w8a8_int8_tc fused" << std::endl;
            }
            return Status::OK();
          }
#endif
          auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t{255u}; };
          const int w8a8_chunk_m = static_cast<int>(MatMulNBitsW8A8ChunkRows(m, n));
          const size_t w_i8_bytes = align256(static_cast<size_t>(n) * k);
          const size_t w_sc_bytes = align256(static_cast<size_t>(n) * sizeof(float));
          const size_t a_i8_bytes = align256(static_cast<size_t>(w8a8_chunk_m) * k);
          const size_t a_sc_bytes = align256(static_cast<size_t>(w8a8_chunk_m) * sizeof(float));
          const size_t total_scratch = MatMulNBitsW8A8CublasScratchBytes(m, n, k);
          auto scratch = this->template GetScratchBuffer<uint8_t>(total_scratch, this->GetComputeStream(ctx));
          uint8_t* base = scratch.get();
          int8_t* w_i8 = reinterpret_cast<int8_t*>(base);
          float* w_scales = reinterpret_cast<float*>(base + w_i8_bytes);
          int8_t* a_i8 = reinterpret_cast<int8_t*>(base + w_i8_bytes + w_sc_bytes);
          float* a_scales = reinterpret_cast<float*>(base + w_i8_bytes + w_sc_bytes + a_i8_bytes);
          int32_t* c_i32 = reinterpret_cast<int32_t*>(base + w_i8_bytes + w_sc_bytes + a_i8_bytes + a_sc_bytes);
          if (onnxruntime::llm::kernels::fpA_intB_gemv::dequantize_int8_interleaved_to_row_int8(
                  cuda_kernel_type, fpA_intB_weight, fpA_intB_scale_buffer_.get(), w_i8, w_scales, n, k,
                  static_cast<int>(block_size_), stream)) {
            last_compute_workspace_bytes_.store(total_scratch, std::memory_order_relaxed);
            if (fpA_intB_debug) {
              std::cout << "[fpA_intB_debug] M=" << m << " N=" << n << " K=" << k << " nbits=" << nbits_
                        << " block_size=" << block_size_ << " kernel=w8a8_int8_tc"
                        << (sm_ / 10 == 12 && !HasFusedW8A8Kernel(this->GetDeviceId(), sm_)
                                ? " (no fused kernel in this build)"
                                : "")
                        << std::endl;
            }
            const int32_t i1 = 1;
            const int32_t i0 = 0;
            cublasHandle_t handle = GetCublasHandle(ctx);
            for (int row0 = 0; row0 < m; row0 += w8a8_chunk_m) {
              const int cur_m = std::min(w8a8_chunk_m, m - row0);
              const CudaT* a_chunk = reinterpret_cast<const CudaT*>(a_data) + static_cast<int64_t>(row0) * k;
              CudaT* out_chunk = out_data + static_cast<int64_t>(row0) * n;
              ORT_ENFORCE(onnxruntime::llm::kernels::fpA_intB_gemv::quantize_rows_to_int8(
                  cuda_kernel_type, a_chunk, a_i8, a_scales, cur_m, k, stream));
              CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
                  handle, CUBLAS_OP_T, CUBLAS_OP_N, n, cur_m, k, &i1,
                  w_i8, CUDA_R_8I, k, a_i8, CUDA_R_8I, k, &i0,
                  c_i32, CUDA_R_32I, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
              ORT_ENFORCE(onnxruntime::llm::kernels::fpA_intB_gemv::dequantize_int32_gemm_output(
                  cuda_kernel_type, c_i32, a_scales, w_scales, a_chunk, fpA_intB_weight,
                  fpA_intB_scale_buffer_.get(), out_chunk, cur_m, n, k, static_cast<int>(block_size_), stream));
            }
            return CUDA_CALL(cudaGetLastError());
          }
        }
      }

      // Large M: dequantize the weights once into a scratch matrix and run a single cuBLAS GEMM. The row-chunked
      // CUTLASS path below converts every weight element again for each chunk. Skipped under deterministic compute
      // and CUDA graph capture (scratch allocation), which keep the CUTLASS path.
      if (dequant_gemm_min_m_ > 0 && m >= dequant_gemm_min_m_ && bias_data == nullptr && !stream_is_capturing &&
          !ctx->GetUseDeterministicCompute()) {
        profile_capture_fallback();
        if (fp8_prefill_ && nbits_ == 4) {
          bool fp8_done = false;
          ORT_RETURN_IF_ERROR(
              ComputeFp8Prefill(ctx, a_data, out_data, m, n, k, fpA_intB_weight, chunk_m, fp8_done));
          if (fp8_done) {
            return Status::OK();
          }
        }
        const size_t scratch_bytes = DequantGemmScratchBytes();
        auto dequant_buffer = this->template GetScratchBuffer<void>(scratch_bytes, this->GetComputeStream(ctx));
        const CudaT alpha = onnxruntime::cuda::OrtToCudaType<T>::FromFloat(1.f);
        const CudaT zero = onnxruntime::cuda::OrtToCudaType<T>::FromFloat(0.f);
        size_t swiglu_staging_bytes = 0;
        bool dequantized = false;
        if (nbits_ == 8) {
          dequantized = onnxruntime::llm::kernels::fpA_intB_gemv::dequantize_int8_interleaved(
              cuda_kernel_type, fpA_intB_weight, fpA_intB_scale_buffer_.get(), dequant_buffer.get(), n, k,
              static_cast<int>(block_size_), stream);
          if (dequantized) {
            CUBLAS_RETURN_IF_ERROR(cublasGemmHelper(
                GetCublasHandle(ctx), CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
                reinterpret_cast<const CudaT*>(dequant_buffer.get()), k, reinterpret_cast<const CudaT*>(a_data), k,
                &zero, out_data, n, GetDeviceProp(), UseTF32()));
          }
        } else if (nbits_ == 4 &&
                   n % onnxruntime::llm::kernels::fpA_intB_gemv::dequantize_int4_slice_columns() == 0) {
          // Column slices: dequantize one into the scratch matrix, then write its output columns with one GEMM. The
          // next slice reuses the scratch in stream order. The prepacked rows of a slice are contiguous.
          const int slice = static_cast<int>(FpAIntBDequantGemmSliceColumns(n, k, sizeof(T)));
          // activation="swiglu" stages each slice's product for at most chunk_m rows, then activates it into its
          // half-width columns of Y. Slices are multiples of 64 columns, so they hold whole blocks of 4 gate + 4 up.
          IAllocatorUniquePtr<void> swiglu_staging;
          if (swiglu_) {
            swiglu_staging_bytes = static_cast<size_t>(std::min(chunk_m, m)) * std::min(slice, n) * sizeof(T);
            swiglu_staging = this->template GetScratchBuffer<void>(swiglu_staging_bytes, this->GetComputeStream(ctx));
          }
          dequantized = true;
          for (int c0 = 0; c0 < n && dequantized; c0 += slice) {
            const int cols = std::min(slice, n - c0);
            const auto* w = static_cast<const uint8_t*>(fpA_intB_weight) + static_cast<size_t>(c0) * k / 2;
            const auto* sc = reinterpret_cast<const CudaT*>(fpA_intB_scale_buffer_.get()) + c0;
            dequantized = onnxruntime::llm::kernels::fpA_intB_gemv::dequantize_int4_interleaved(
                cuda_kernel_type, w, sc, dequant_buffer.get(), cols, k, static_cast<int>(block_size_), n, stream);
            if (dequantized && !swiglu_) {
              CUBLAS_RETURN_IF_ERROR(cublasGemmHelper(
                  GetCublasHandle(ctx), CUBLAS_OP_T, CUBLAS_OP_N, cols, m, k, &alpha,
                  reinterpret_cast<const CudaT*>(dequant_buffer.get()), k, reinterpret_cast<const CudaT*>(a_data),
                  k, &zero, out_data + c0, n, GetDeviceProp(), UseTF32()));
            } else if (dequantized) {
              auto* staged = static_cast<CudaT*>(swiglu_staging.get());
              for (int r0 = 0; r0 < m; r0 += chunk_m) {
                const int rows = std::min(chunk_m, m - r0);
                CUBLAS_RETURN_IF_ERROR(cublasGemmHelper(
                    GetCublasHandle(ctx), CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, k, &alpha,
                    reinterpret_cast<const CudaT*>(dequant_buffer.get()), k,
                    reinterpret_cast<const CudaT*>(a_data) + static_cast<int64_t>(r0) * k, k, &zero, staged, cols,
                    GetDeviceProp(), UseTF32()));
                ORT_RETURN_IF_ERROR(LaunchSwiGLUBlock4<T>(
                    stream, rows, cols, reinterpret_cast<const T*>(staged), cols,
                    reinterpret_cast<T*>(out_data + static_cast<int64_t>(r0) * (n / 2) + c0 / 2), n / 2));
              }
            }
          }
          // Only the first slice can be rejected (all slices share the arguments that are checked), so a failure
          // leaves no partial output behind.
        }
        if (dequantized) {
          last_compute_workspace_bytes_.store(scratch_bytes + swiglu_staging_bytes, std::memory_order_relaxed);
          if (fpA_intB_debug) {
            std::cout << "[fpA_intB_debug] M=" << m << " N=" << n << " K=" << k << " nbits=" << nbits_
                      << " block_size=" << block_size_ << " kernel=dequant+cuBLAS" << std::endl;
          }
          return Status::OK();
        }
      }

      // The fpA_intB CUTLASS GEMM needs 16-byte aligned A and Y rows. A tensor bound at an element offset is staged
      // through an aligned scratch copy instead of failing CUTLASS's alignment check.
      const T* gemm_a_data = a_data;
      CudaT* gemm_out_data = out_data;
      IAllocatorUniquePtr<void> aligned_a;
      IAllocatorUniquePtr<void> aligned_y;
      const size_t a_bytes = static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(T);
      const size_t y_bytes = static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(T);
      if (reinterpret_cast<uintptr_t>(a_data) % 16 != 0) {
        aligned_a = this->template GetScratchBuffer<void>(a_bytes, this->GetComputeStream(ctx));
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(aligned_a.get(), a_data, a_bytes, cudaMemcpyDeviceToDevice, stream));
        gemm_a_data = static_cast<const T*>(aligned_a.get());
      }
      // With activation="swiglu" the GEMM writes an aligned staging buffer instead (below).
      if (!swiglu_ && reinterpret_cast<uintptr_t>(out_data) % 16 != 0) {
        aligned_y = this->template GetScratchBuffer<void>(y_bytes, this->GetComputeStream(ctx));
        gemm_out_data = static_cast<CudaT*>(aligned_y.get());
      }
      // activation="swiglu": the GEMV epilogue writes the activated half-width rows directly. A CUTLASS tactic writes
      // the [rows, n] product into this staging buffer for LaunchSwiGLUBlock4.
      IAllocatorUniquePtr<void> swiglu_staging;

      decltype(gemmProfiler_->getBestConfig(m, gemmId_)) bestTactic;
      int tactic_m = 0;
      IAllocatorUniquePtr<void> workspace_buffer;
      size_t workspace_size = 0;
      bool workspace_allocated = false;

      for (int row_start = 0; row_start < m; row_start += chunk_m) {
        const int rows = std::min(chunk_m, m - row_start);
        // Only a trailing partial chunk can change rows, so this looks up at most two tactics.
        if (rows != tactic_m) {
          bestTactic = ctx->GetUseDeterministicCompute()
                           ? gemmProfiler_->getDeterministicConfig(rows)
                           : (stream_is_capturing ? gemmProfiler_->getBestConfig(rows, gemmId_)
                                                  : gemmProfiler_->getBestConfigOrProfile(rows, gemmId_));
          if (!bestTactic.has_value()) {
            return ORT_MAKE_STATUS(
                ONNXRUNTIME, FAIL,
                "No valid fpA_intB MatMulNBits tactic for M=", rows, ", N=", n, ", K=", k,
                stream_is_capturing
                    ? ". The M bucket was not profiled before CUDA graph capture; run a warmup inference outside capture first."
                    : "");
          }
          tactic_m = rows;

          if (fpA_intB_debug) {
            const char* weight_fmt = is_prepacked_weight_ ? "runtime-prepacked(SM80 layout)"
                                                          : (weight_prepacked_ == kMatMulNBitsWeightPrepackedSm80 ? "offline-prepacked-SM80"
                                                                                                                  : (weight_prepacked_ == kMatMulNBitsWeightPrepackedSm90 ? "offline-prepacked-SM90"
                                                                                                                                                                          : "raw"));
            std::cout << "[fpA_intB_debug] M=" << m << " chunk_M=" << rows << " N=" << n << " K=" << k
                      << " nbits=" << nbits_ << " block_size=" << block_size_
                      << " device_sm=" << sm_
                      << " packing_sm=" << FpAIntBPackingSmForKernel()
                      << " has_bias=" << (bias_data != nullptr ? 1 : 0)
                      << " has_zero_points=" << (has_zero_points_ ? 1 : 0)
                      << " weight_format=" << weight_fmt
                      << " kernel=" << (bestTactic->enableCudaKernel ? "GEMV(cuda)" : (FpAIntBPackingSmForKernel() == 90 ? "CUTLASS(hopper gemm)" : "CUTLASS(non-hopper gemm)"))
                      << " tactic=" << bestTactic->toString()
                      << std::endl;
          }

#if ORT_LLM_VERBOSE > 1
          std::cout << "Best tactic for m=" << rows << ", n=" << n << ", k=" << k << "group_size=" << block_size_
                    << " is: " << bestTactic->toString() << std::endl;
#endif
        }

        const T* chunk_a_data = gemm_a_data + static_cast<size_t>(row_start) * static_cast<size_t>(k);
        CudaT* chunk_out_data = gemm_out_data + static_cast<size_t>(row_start) * static_cast<size_t>(n);
        const bool stage_swiglu = swiglu_ && !bestTactic->enableCudaKernel;
        if (swiglu_) {
          CudaT* chunk_y = out_data + static_cast<size_t>(row_start) * static_cast<size_t>(n / 2);
          if (stage_swiglu) {
            if (!swiglu_staging) {
              swiglu_staging = this->template GetScratchBuffer<void>(
                  static_cast<size_t>(chunk_m) * static_cast<size_t>(n) * sizeof(T), this->GetComputeStream(ctx));
            }
            chunk_out_data = static_cast<CudaT*>(swiglu_staging.get());
          } else {
            chunk_out_data = chunk_y;
          }
        }

        if (bestTactic->enableCudaKernel) {
          void const* pre_quant_scale_ptr = nullptr;
          bool apply_alpha_in_advance = false;
          float alpha = 1.0f;
          onnxruntime::llm::kernels::fpA_intB_gemv::Params params(
              chunk_a_data, pre_quant_scale_ptr, fpA_intB_weight,
              fpA_intB_scale_buffer_.get(), has_zero_points_ ? fpA_intB_zero_buffer_.get() : nullptr,
              bias_data, chunk_out_data,
              alpha, rows, n, k, static_cast<int>(block_size_), cuda_kernel_type, apply_alpha_in_advance);
          params.decode_variant = bestTactic->cudaKernelVariant >= 2 ? bestTactic->cudaKernelVariant : 0;
          params.paired_k = bestTactic->cudaKernelVariant == 1;
          params.swiglu = swiglu_;
          params.wave_aware = wave_aware_gemv_;
          params.tensor_core = tensor_core_gemv_;
          SetOverlap(params);
          params.short_scales = short_scales_;
          const auto& device_prop = GetDeviceProp();
          params.device_sm = device_prop.major * 10 + device_prop.minor;
          params.device_sm_count = device_prop.multiProcessorCount;
          params.debug = fpA_intB_debug;

          // Launch the GEMV with the arch the weights were PACKED for (FpAIntBPackingSmForKernel),
          // not the raw device SM. The GEMV interleave layout is arch-dependent: arch in [90,100)
          // uses ColumnMajorInterleavedForHopper while the SM80 packing uses ColumnMajorInterleaved.
          // PrePack_B packs the SM80 layout, and the tactic profiler also profiles with the packing
          // arch, so passing the device SM (e.g. 90) here would read the SM80-packed weights with the
          // Hopper interleave and produce wrong results.
          onnxruntime::llm::kernels::fpA_intB_gemv::kernel_launcher(FpAIntBPackingSmForKernel(), params, stream);
        } else {
          if (!workspace_allocated) {
            // Sized for a full chunk; the workspace size is non-decreasing in M, so it also covers
            // a smaller trailing chunk.
            workspace_size = weightOnlyGemmRunner_->getWorkspaceSize(chunk_m, n, k);
            workspace_buffer = this->template GetScratchBuffer<void>(workspace_size, this->GetComputeStream(ctx));
            workspace_allocated = true;
            // TEST verification hook only. Relaxed ordering is sufficient: the pilot's single-threaded
            // tests only read this after the compute call has returned, so no cross-thread happens-before
            // relationship needs to be established here.
            last_compute_workspace_bytes_.store(
                workspace_size + (swiglu_staging ? static_cast<size_t>(chunk_m) * n * sizeof(T) : 0),
                std::memory_order_relaxed);
          }

          weightOnlyGemmRunner_->gemm(
              chunk_a_data,
              fpA_intB_weight,
              fpA_intB_scale_buffer_.get(),
              has_zero_points_ ? fpA_intB_zero_buffer_.get() : nullptr,
              bias_data,
              1.f,
              chunk_out_data,
              rows, n, k,
              static_cast<int>(block_size_),
              *bestTactic,
              reinterpret_cast<char*>(workspace_buffer.get()),
              workspace_size,
              stream);
        }
        if (stage_swiglu) {
          ORT_RETURN_IF_ERROR(LaunchSwiGLUBlock4<T>(
              stream, rows, n, reinterpret_cast<const T*>(chunk_out_data), n,
              reinterpret_cast<T*>(out_data + static_cast<size_t>(row_start) * static_cast<size_t>(n / 2)), n / 2));
        }
      }

      if (gemm_out_data != out_data) {
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(out_data, gemm_out_data, y_bytes, cudaMemcpyDeviceToDevice, stream));
      }
      return Status::OK();
    }
  }
#endif

#if USE_FPA_INTB_GEMM
  const bool unaligned4_has_fpA_intB = has_fpA_intB_gemm_;
#else
  constexpr bool unaligned4_has_fpA_intB = false;
#endif
  if constexpr (std::is_same_v<T, MLFloat16>) {
    if (IsUnaligned4FastPathEligible(
            unaligned4_fast_path_, true, m, n, k, static_cast<int>(nbits_), static_cast<int>(block_size_),
            column_wise_quant_blk_, zero_points != nullptr, bias != nullptr, reorder_idx != nullptr,
            unaligned4_has_fpA_intB, force_chunked_) &&
        TryMatMulUnaligned4Bits<CudaT>(
            reinterpret_cast<CudaT*>(Y->MutableData<T>()), reinterpret_cast<const CudaT*>(a_data),
            blob_data, reinterpret_cast<const CudaT*>(scales_data), m, n, k,
            GetDeviceProp().sharedMemPerBlock, stream)) {
      if (unaligned4_log_.ShouldLog(m == 1)) {
        CUDA_RETURN_IF_ERROR(cudaPeekAtLastError());
        unaligned4_log_.Log(m == 1, this->Node().Name(), m, k, n);
      }
      return Status::OK();
    }
  }

  if ((reorder_idx_data == nullptr) && (!zero_points || !zero_points->IsDataType<T>())) {
    // First, try the fused fast path. It handles bias only for the GPT-OSS router GEMV
    // specialization; for other shapes it fails when bias is present.
    if (TryMatMulNBits(
            static_cast<int>(nbits_),
            reinterpret_cast<CudaT*>(Y->MutableData<T>()),
            reinterpret_cast<const CudaT*>(a_data),
            blob_data,
            reinterpret_cast<const CudaT*>(scales_data),
            static_cast<const uint8_t*>(zero_points_data),
            reinterpret_cast<const CudaT*>(bias_data),
            m,
            n,
            k,
            SafeInt<int>(block_size_),
            GetDeviceProp().sharedMemPerBlock,
            stream,
            sm_)) {
      return Status::OK();
    }

    // If bias prevented the fused path from running, retry the fast path without bias and
    // add the bias with a separate kernel. This keeps the lightweight GEMV path for cases
    // (e.g. 8-bit, or 4-bit non-router shapes) where only the bias was unsupported.
    if (bias_data != nullptr &&
        TryMatMulNBits(
            static_cast<int>(nbits_),
            reinterpret_cast<CudaT*>(Y->MutableData<T>()),
            reinterpret_cast<const CudaT*>(a_data),
            blob_data,
            reinterpret_cast<const CudaT*>(scales_data),
            static_cast<const uint8_t*>(zero_points_data),
            /*bias_data*/ static_cast<const CudaT*>(nullptr),
            m,
            n,
            k,
            SafeInt<int>(block_size_),
            GetDeviceProp().sharedMemPerBlock,
            stream,
            sm_)) {
      LaunchMatMulNBitsBiasAdd<CudaT>(
          reinterpret_cast<CudaT*>(Y->MutableData<T>()),
          reinterpret_cast<const CudaT*>(bias_data),
          m,
          n,
          stream);
      return Status::OK();
    }
  }

  // When bias is present but the fused router GEMV specialization above did not apply,
  // fall back to the generic dequantize + GEMM path (which ignores bias) and add the
  // bias with a separate kernel after the GEMM completes.

  const auto legacy_workspace = ComputeMatMulNBitsLegacyWorkspacePlan(
      N_, K_, block_size_, sizeof(T),
      column_wise_quant_blk_ && reorder_idx_data == nullptr,
      force_chunked_, chunk_target_rows_);
  ORT_RETURN_IF_NOT(legacy_workspace.has_value(),
                    "MatMulNBits legacy workspace size overflow.");
  int64_t K_padded = legacy_workspace->k_padded;
  const bool will_use_chunked = legacy_workspace->use_chunked;
  const int64_t chunk_target_rows = chunk_target_rows_;
  IAllocatorUniquePtr<T> b_data_ptr =
      this->template GetScratchBuffer<T>(
          legacy_workspace->workspace_bytes / sizeof(T),
          this->GetComputeStream(ctx));
  auto* b_data = b_data_ptr.get();

  // Column-wise dequant helper: dispatches 8/4/2-bit x typed / uint8 zero-points.
  // Used by both the full-N and chunked paths so the offset math stays in one place.
  const int64_t blocks_per_col = K_padded / block_size_;
  auto dequant_column_wise = [&](const uint8_t* chunk_blob,
                                 const CudaT* chunk_scales,
                                 const void* chunk_zp,
                                 const int32_t* chunk_reorder_idx,
                                 int n_rows) -> Status {
    const bool typed_zero_points = zero_points && zero_points->IsDataType<T>();
    if (typed_zero_points) {
      return DequantizeNBits(
          SafeInt<int>(nbits_), reinterpret_cast<CudaT*>(b_data), chunk_blob, chunk_scales,
          static_cast<const CudaT*>(chunk_zp), chunk_reorder_idx,
          SafeInt<int>(K_padded), n_rows, SafeInt<int>(block_size_), stream);
    }

    return DequantizeNBits(
        SafeInt<int>(nbits_), reinterpret_cast<CudaT*>(b_data), chunk_blob, chunk_scales,
        static_cast<const uint8_t*>(chunk_zp), chunk_reorder_idx,
        SafeInt<int>(K_padded), n_rows, SafeInt<int>(block_size_), stream);
  };

  // Skip full dequant when chunked path will handle it in the GEMM loop
  if (!will_use_chunked) {
    if (column_wise_quant_blk_) {
      if (reorder_idx) {
        ORT_ENFORCE(K_padded == reorder_idx->Shape()[0], "K_padded != g_idx->Shape()[0]");
      }
      ORT_RETURN_IF_ERROR(dequant_column_wise(
          blob_data,
          reinterpret_cast<const CudaT*>(scales_data),
          zero_points_data,
          reorder_idx_data,
          SafeInt<int>(N_)));
    } else if (nbits_ == 8) {
      // row-wise block (8-bit)
      ORT_RETURN_IF_ERROR(DequantizeBlockwise8b(
          reinterpret_cast<CudaT*>(b_data),
          blob_data,
          reinterpret_cast<const CudaT*>(scales_data),
          (const uint8_t*)zero_points_data,
          SafeInt<int>(block_size_),
          column_wise_quant_blk_,
          SafeInt<int>(K_),
          SafeInt<int>(N_),
          stream));
    } else {
      // row-wise block (4-bit)
      ORT_RETURN_IF_NOT(nbits_ == 4,
                        "CUDA MatMulNBits row-wise quantization blocks are only implemented for bits = 4 or 8, but got bits = ",
                        nbits_);
      K_padded = K_;
      ORT_RETURN_IF_ERROR(DequantizeBlockwise4b(
          reinterpret_cast<CudaT*>(b_data),
          blob_data,
          reinterpret_cast<const CudaT*>(scales_data),
          (const uint8_t*)zero_points_data,
          SafeInt<int>(block_size_),
          column_wise_quant_blk_,
          SafeInt<int>(K_),
          SafeInt<int>(N_),
          stream));
    }

  }  // end if (!will_use_chunked)

  if (!will_use_chunked) {
    DUMP_TENSOR_D("DeQuantized", b_data, static_cast<int>(N_), static_cast<int>(K_padded));
  }

  const CudaT alpha = onnxruntime::cuda::OrtToCudaType<T>::FromFloat(1.f);
  const CudaT zero = onnxruntime::cuda::OrtToCudaType<T>::FromFloat(0.f);

  if (helper.OutputOffsets().size() == 1) {
    if (will_use_chunked) {
      // Chunked dequant+GEMM: scratch buffer is already sized for one chunk.
      const int64_t chunk_n = chunk_target_rows;

      auto* chunk_out_data = reinterpret_cast<CudaT*>(Y->MutableData<T>());

      for (int64_t n_start = 0; n_start < N_; n_start += chunk_n) {
        const int64_t n_end = std::min(n_start + chunk_n, N_);
        const int this_chunk = static_cast<int>(n_end - n_start);

        // Dequantize this chunk of N rows
        // column_wise_quant_blk_ is guaranteed by will_use_chunked; assert to prevent
        // silent use of uninitialized b_data if the outer guard is ever relaxed.
        ORT_ENFORCE(column_wise_quant_blk_, "Chunked path requires column-wise quantization blocks");

        // Compute per-chunk pointers into the column-wise-packed weight, scale, and ZP arrays.
        const int64_t elements_per_byte = 8 / nbits_;
        const uint8_t* chunk_blob = blob_data + n_start * (K_padded / elements_per_byte);
        const auto* chunk_scales = reinterpret_cast<const CudaT*>(scales_data) + n_start * blocks_per_col;
        const void* chunk_zp = nullptr;
        if (zero_points_data) {
          if (zero_points && zero_points->IsDataType<T>()) {
            chunk_zp = reinterpret_cast<const CudaT*>(zero_points_data) + n_start * blocks_per_col;
          } else {
            // uint8 ZP rows are bit-packed: ceil(blocks_per_col / elements_per_byte) bytes per output channel.
            chunk_zp = static_cast<const uint8_t*>(zero_points_data) +
                       n_start * ((blocks_per_col + elements_per_byte - 1) / elements_per_byte);
          }
        }
        ORT_RETURN_IF_ERROR(dequant_column_wise(
            chunk_blob, chunk_scales, chunk_zp,
            nullptr,  // no reorder_idx for chunked path
            this_chunk));

        DUMP_TENSOR_D("DeQuantized_chunk", b_data, this_chunk, static_cast<int>(K_padded));

        // GEMM for this chunk: C[:, n_start:n_end] = A[M,K] @ B_chunk[chunk_n, K]^T
        CUBLAS_RETURN_IF_ERROR(cublasGemmHelper(
            GetCublasHandle(ctx),
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            this_chunk,                // n (output columns for this chunk)
            SafeInt<int>(helper.M()),  // m
            SafeInt<int>(helper.K()),  // k
            &alpha,
            reinterpret_cast<const CudaT*>(b_data),  // B_chunk [chunk_n, K_padded]
            SafeInt<int>(K_padded),
            reinterpret_cast<const CudaT*>(a_data),  // A [M, K]
            helper.Lda(transa),
            &zero,
            chunk_out_data + n_start,    // C[:, n_start] — strided output
            SafeInt<int>(helper.Ldc()),  // ldc = N (full output stride)
            GetDeviceProp(),
            UseTF32()));
      }
    } else {
      // Original non-chunked path for small N
      CUBLAS_RETURN_IF_ERROR(cublasGemmHelper(
          GetCublasHandle(ctx),
          CUBLAS_OP_T,
          CUBLAS_OP_N,
          SafeInt<int>(helper.N()),
          SafeInt<int>(helper.M()),
          SafeInt<int>(helper.K()),
          &alpha,
          reinterpret_cast<const CudaT*>(b_data),
          SafeInt<int>(K_padded),
          reinterpret_cast<const CudaT*>(a_data),
          helper.Lda(transa),
          &zero,
          reinterpret_cast<CudaT*>(Y->MutableData<T>()),
          helper.Ldc(),
          GetDeviceProp(),
          UseTF32()));
    }

    // Fallback bias handling: the generic dequant + GEMM path above ignores bias, so add it here.
    if (bias_data != nullptr) {
      LaunchMatMulNBitsBiasAdd<CudaT>(
          reinterpret_cast<CudaT*>(Y->MutableData<T>()),
          reinterpret_cast<const CudaT*>(bias_data),
          m,
          n,
          stream);
    }
  }

  return Status::OK();
}

ONNX_OPERATOR_TYPED_KERNEL_EX(
    MatMulNBits,
    kMSDomain,
    1,
    float,
    kCudaExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", DataTypeImpl::GetTensorType<float>())
        .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>())
        .TypeConstraint("T3", {DataTypeImpl::GetTensorType<uint8_t>(), DataTypeImpl::GetTensorType<float>()}),
    MatMulNBits<float>);

ONNX_OPERATOR_TYPED_KERNEL_EX(
    MatMulNBits,
    kMSDomain,
    1,
    MLFloat16,
    kCudaExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", DataTypeImpl::GetTensorType<MLFloat16>())
        .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>())
        .TypeConstraint("T3", {DataTypeImpl::GetTensorType<uint8_t>(), DataTypeImpl::GetTensorType<MLFloat16>()}),
    MatMulNBits<MLFloat16>);

ONNX_OPERATOR_TYPED_KERNEL_EX(
    MatMulNBits,
    kMSDomain,
    1,
    BFloat16,
    kCudaExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", DataTypeImpl::GetTensorType<BFloat16>())
        .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>())
        .TypeConstraint("T3", {DataTypeImpl::GetTensorType<uint8_t>(), DataTypeImpl::GetTensorType<BFloat16>()}),
    MatMulNBits<BFloat16>);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
