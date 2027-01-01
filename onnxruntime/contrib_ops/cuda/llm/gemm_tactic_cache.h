// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

//
// Persistent, hardware-keyed tactic cache for weight-only GEMM autotuning.
//
// This is the shared foundation described in
// docs/contrib_ops/cuda/gemm_profiler_cache.md (Phase 1). It provides:
//   * HardwareSignature: GPU model / SM / toolkit / build guard used to name and
//     validate cache files so tactics are never reused across incompatible setups.
//   * (De)serialization of CutlassGemmConfig to/from a fixed set of integer columns.
//   * TSV read/write helpers with percent-encoding for free-text fields.
//   * MatMulNBitsTacticCache: a typed, disk-backed cache keyed by the fpA_intB
//     packed problem shape and quantization mode, with file locking, atomic write,
//     and in-memory merge.
//
// Persistence is opt-in. When no cache directory or explicit prefix is configured,
// the cache stays in memory only and never touches disk.
//
// The declarations below are always available in CUDA builds; the implementation in
// gemm_tactic_cache.cc is compiled only when USE_FPA_INTB_GEMM is defined and is only
// referenced from the fpA_intB profiling paths that are themselves so guarded.
//
#pragma once

#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <istream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/status.h"
#include "contrib_ops/cuda/llm/cutlass_extensions/gemm_configs.h"

namespace onnxruntime::llm::gemm_cache {

using onnxruntime::llm::cutlass_extensions::CutlassGemmConfig;

// Cache file format version. Bump when the on-disk schema changes incompatibly.
constexpr const char* kCacheMagic = "ort_cuda_gemm_tactic_cache";
constexpr const char* kCacheFormatVersion = "v1";

// Bump whenever profiling or tactic selection changes which tactic wins, so stale caches are rejected, and whenever the
// key gets a column: an older reader would ignore it and merge entries that differ only in it.
constexpr const char* kTacticSelectionVersion = "10";

constexpr const char* kTableMatMulNBits = "matmulnbits_fpa_intb";

// Environment variables (see docs section 9).
constexpr const char* kEnvCacheDir = "ORT_CUDA_GEMM_TACTIC_CACHE_DIR";
constexpr const char* kEnvCachePrefix = "ORT_CUDA_GEMM_TACTIC_CACHE_PREFIX";
constexpr const char* kEnvCacheMode = "ORT_CUDA_GEMM_TACTIC_CACHE_MODE";
constexpr const char* kEnvCacheToModel = "ORT_CUDA_GEMM_TACTIC_CACHE_TO_MODEL";

// Session-option config keys (equivalents of the env vars). These can be set via
// SessionOptions::AddConfigEntry, or through onnxruntime-genai's session_options in
// genai_config.json (any unrecognized session_options key is forwarded to AddConfigEntry).
constexpr const char* kSessionConfigCacheDir = "ep.cuda.gemm_tactic_cache_dir";
constexpr const char* kSessionConfigCachePrefix = "ep.cuda.gemm_tactic_cache_prefix";
constexpr const char* kSessionConfigCacheMode = "ep.cuda.gemm_tactic_cache_mode";
constexpr const char* kSessionConfigCacheToModel = "ep.cuda.gemm_tactic_cache_to_model";

// Persistence directions used by a session. Parsed from the cache mode:
//   "load_save" (default): load at session creation, save newly tuned tactics at session close.
//   "load": read-only; never writes (e.g. a pre-tuned cache shipped with an application).
//   "save": ignore existing rows, re-tune, and write the results at session close.
struct CacheAccess {
  bool load = true;
  bool save = true;
};

// Returns std::nullopt for an unrecognized mode. An empty mode means "load_save".
std::optional<CacheAccess> ParseCacheAccess(const std::string& mode);

// Returns true for "1"/"true"/"on" (case-insensitive), false for empty/"0"/"false"/"off",
// and std::nullopt otherwise.
std::optional<bool> ParseCacheFlag(const std::string& value);

// Optional separate output containing only tactics selected by the tuning session.
constexpr const char* kSessionConfigTuningResultsPrefix = "ep.cuda.gemm_tactic_cache_tuning_results_prefix";

// Hardware / build signature used both to name cache files and as a stored guard.
// Reuse is rejected on mismatch of any strict field (see StrictMatches).
struct HardwareSignature {
  std::string device_name;       // cudaDeviceProp.name, e.g. "NVIDIA A100-SXM4-80GB"
  int sm = 0;                    // major*10 + minor, e.g. 80, 89, 90
  int multiprocessor_count = 0;  // diagnostic only
  int cuda_runtime = 0;          // CUDART_VERSION
  int cuda_driver = 0;           // cudaDriverGetVersion(), diagnostic only
  std::string ort_version;       // ORT_VERSION (strict-match field)
  std::string ort_git_commit;    // parsed from ORT_BUILD_INFO or "unknown" (diagnostic only)
  std::string ort_build_config;  // "Release" / "Debug" (diagnostic only)

  // Computes the signature for the current CUDA device and build.
  static HardwareSignature Compute();

  // Computes the signature for an already-queried device (avoids a cudaGetDeviceProperties call).
  static HardwareSignature FromDevice(std::string device_name, int sm, int multiprocessor_count);

  // Strict reuse guard: device_name, sm, cuda_runtime, and ort_version must all match.
  // multiprocessor_count, cuda_driver, ort_git_commit, and ort_build_config are recorded for
  // diagnostics only and are NOT part of the guard: a tactic is just a config selected among
  // getConfigs(), so a cross-commit/cross-build reuse can at worst pick a slightly suboptimal
  // (never incorrect) tactic, and loadPersistentCache re-validates every CUTLASS tactic against
  // the current runner and drops any that no longer applies.
  bool StrictMatches(const HardwareSignature& other) const;

  // A filesystem-safe token derived from device_name + sm used as a default cache prefix.
  std::string FilePrefixToken() const;
};

// TSV free-text encoding: percent-encodes '%', '\t', '\n', '\r' so a field never
// breaks the tab/newline structure. Decode reverses it.
std::string TsvEncode(const std::string& s);
std::string TsvDecode(const std::string& s);

// Fixed integer column layout for a (possibly-absent) tactic, mirroring the doc:
//   valid_config sm_version tile80 tile90 tile100 tile120
//   split_k_style split_k stages cluster mainloop epilogue tma enable_cuda_kernel cuda_kernel_variant
constexpr int kNumConfigColumns = 15;

// Appends the config columns (as decimal strings) for `config` to `row`.
// A missing tactic (std::nullopt) is written with valid_config=0 and defaults elsewhere.
void AppendConfigColumns(std::vector<std::string>& row, const std::optional<CutlassGemmConfig>& config);

// Parses the config columns starting at `columns[begin]`. Returns std::nullopt
// (outer) if the columns are malformed; the inner optional is std::nullopt when
// valid_config==0 (a profiled bucket with no valid tactic).
std::optional<std::optional<CutlassGemmConfig>> ParseConfigColumns(
    const std::vector<std::string>& columns, size_t begin);

// Problem key for MatMulNBits fpA_intB. Many nodes with the same shape collapse to
// one entry. n_16b is the value used by GemmIdCore (N after casting int weight to fp16).
struct MatMulNBitsKey {
  int n_16b = 0;
  int k = 0;
  std::string activation_dtype;  // "half" / "bfloat16"
  std::string weight_type;       // "uint2b_t" / "uint4b_t" / "uint8_t"
  int bits = 0;
  int block_size = 0;
  bool has_zero_points = false;
  std::string zero_point_dtype;  // e.g. "uint4b_t" / activation dtype / "none"
  bool gemv_enabled = false;
  bool has_bias = false;
  int packing_sm = 0;
  int paired_gemv_mode = 0;
  bool wave_aware_gemv = false;
  bool tensor_core_gemv = false;
  bool swiglu = false;        // MatMulNBits activation="swiglu"
  bool short_scales = false;  // fpA_intB_gemv::Params::short_scales
  // Whether the GEMV launches overlapped each other when they were timed.
  bool overlapped_gemv = false;

  bool operator==(const MatMulNBitsKey& o) const;
};

struct MatMulNBitsKeyHash {
  std::size_t operator()(const MatMulNBitsKey& k) const;
};

// Disk-backed tactic cache for MatMulNBits fpA_intB. Thread-safe.
//
// Lookup/merge semantics:
//   * Get(key, m) -> outer nullopt means "not cached, must profile".
//     Only successful tactics are returned; legacy negative rows are ignored.
//   * Put(key, m, config) records a successful tactic in memory; nullopt is ignored.
//   * Flush() atomically merges locally changed rows into the on-disk file under a
//     file lock so concurrent sessions tuning different shapes do not lose updates.
class MatMulNBitsTacticCache {
 public:
  // Resolves the cache file path, or returns an empty string when persistence is disabled.
  // Resolution order: session-config prefix, session-config dir, `sidecar_prefix` (the model path
  // when the model sidecar is enabled), env prefix, env dir.
  static std::string ResolveFilePath(const std::string& config_dir, const std::string& config_prefix,
                                     const HardwareSignature& signature, const std::string& sidecar_prefix = "");

  // Returns a configured cache if persistence is enabled, otherwise nullptr (callers keep the
  // in-process-only behavior). The file location follows ResolveFilePath. The returned cache has
  // already attempted to load matching rows from disk.
  static std::shared_ptr<MatMulNBitsTacticCache> MaybeCreate(const std::string& config_dir = "",
                                                             const std::string& config_prefix = "");

  // Test/tooling entry point: build a cache bound to an explicit file path.
  MatMulNBitsTacticCache(std::string file_path, HardwareSignature signature);

  // Ordered map from M-bucket to its (possibly-absent) tactic for one problem key.
  using BucketMap = std::map<int, std::optional<CutlassGemmConfig>>;

  const std::string& FilePath() const { return file_path_; }
  const HardwareSignature& Signature() const { return signature_; }

  std::optional<std::optional<CutlassGemmConfig>> Get(const MatMulNBitsKey& key, int m_bucket) const;

  // Returns all cached M-buckets for `key` (empty if the key is not cached).
  BucketMap GetAll(const MatMulNBitsKey& key) const;

  void Put(const MatMulNBitsKey& key, int m_bucket, const std::optional<CutlassGemmConfig>& config);

  // Loads rows from file_path_ whose header signature strictly matches signature_.
  // A missing file or mismatched signature leaves the in-memory table untouched and
  // returns OK (treated as an empty/rejected cache).
  onnxruntime::common::Status Load();

  // Parses a complete snapshot. No rows are accepted if the stream reports a read error.
  onnxruntime::common::Status Load(std::istream& in);

  // Loads again if the file changed on disk since the last Load() or Flush(), refreshing clean
  // rows from disk while preserving locally pending updates.
  onnxruntime::common::Status ReloadIfChanged();

  // Atomically merges locally changed rows with the current on-disk file and writes
  // it back. No-op (OK) if there is nothing to persist.
  onnxruntime::common::Status Flush();

  // Non-blocking variant of Flush() for shutdown/unload paths where waiting on a mutex or file
  // lock held by a stopped worker thread could hang the process.
  onnxruntime::common::Status TryFlush();

  // Test hook used to simulate a worker thread stopped while holding the cache mutex.
  std::unique_lock<std::mutex> LockMutexForTesting() const {
    return std::unique_lock<std::mutex>(mutex_);
  }

 private:
  struct DirtyRow {
    std::optional<CutlassGemmConfig> config;
    uint64_t generation = 0;
  };
  using DirtyBucketMap = std::map<int, DirtyRow>;

  bool IsDirtyLocked(const MatMulNBitsKey& key, int m_bucket) const;

  onnxruntime::common::Status FlushImpl(bool allow_blocking);

  // Last write time and size of the file, or std::nullopt if it does not exist.
  using FileStamp = std::pair<std::filesystem::file_time_type, uintmax_t>;
  std::optional<FileStamp> CurrentFileStamp() const;

  onnxruntime::common::Status WriteAllLocked(
      const std::unordered_map<MatMulNBitsKey, BucketMap, MatMulNBitsKeyHash>& table) const;

  std::string file_path_;
  HardwareSignature signature_;

  mutable std::mutex mutex_;
  std::unordered_map<MatMulNBitsKey, BucketMap, MatMulNBitsKeyHash> table_;
  // Only locally changed rows participate in a flush; loaded rows must not undo another writer's update.
  uint64_t next_dirty_generation_ = 0;
  std::unordered_map<MatMulNBitsKey, DirtyBucketMap, MatMulNBitsKeyHash> dirty_rows_;
  std::optional<FileStamp> known_stamp_;
};

}  // namespace onnxruntime::llm::gemm_cache
