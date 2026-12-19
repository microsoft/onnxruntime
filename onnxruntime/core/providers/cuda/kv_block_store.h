// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Session-scoped CUDA KV block store (Design §4.7), owned per CUDA EP instance. Built-in and plugin EPs share this
// header. It holds the host-tiered streaming settings, parsed once so they do not depend on which kernel configures
// the store first, forwards the declared pinned host KV bytes to QMoESessionController, and keeps streaming telemetry.
// Kernel-facing buffers (dense staging, DSA hot caches) stay with their kernels.

#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "core/providers/cuda/qmoe_session_controller.h"

namespace onnxruntime {
namespace cuda {

// CUDA EP session configuration keys for host-tiered KV streaming. They are EP tuning settings, not public session
// options; the KV cache format itself is part of the model (the k_cache_format / v_cache_format node attributes).
inline constexpr const char* kKvStreamHostPinnedBytesKey = "ep.cuda.dsa_streamed_host_kv_bytes";
inline constexpr const char* kKvStreamHotCacheTokensKey = "ep.cuda.dsa_kv_hot_cache_tokens";
inline constexpr const char* kKvStreamHotCacheTokensEnv = "ORT_DSA_KV_HOT_CACHE_TOKENS";
// Dense streaming decode mode: "staged" (default) or "zero_copy".
inline constexpr const char* kKvStreamDenseModeKey = "ep.cuda.kv_stream_dense_mode";
// Max query tokens eligible for zero-copy dense decode (default 8).
inline constexpr const char* kKvStreamZeroCopyMaxQueryTokensKey = "ep.cuda.kv_stream_zero_copy_max_query_tokens";
// Per-call device staging budget in bytes for dense staged streaming (0 = default, 256 MiB).
inline constexpr const char* kKvStreamStageBytesKey = "ep.cuda.kv_stream_stage_bytes";
// Debug-only: "1" logs streaming telemetry on session teardown.
inline constexpr const char* kKvStoreLogEnv = "ORT_KV_STORE_LOG";

struct KvBlockStoreConfig {
  int64_t hot_cache_tokens = 0;            // DSA per-layer device hot-cache window (0 = disabled)
  uint64_t host_pinned_bytes = 0;          // declared pinned host KV bytes -> QMoESessionController
  std::string dense_mode = "staged";       // "staged" (default) or "zero_copy"
  int32_t zero_copy_max_query_tokens = 8;  // zero_copy mode decode threshold
  uint64_t stage_bytes = 0;                // per-call device stage budget (0 = default cap)
  bool log = false;
};

namespace detail {
inline bool ParseKvStreamU64(const char* key, const std::string& value, uint64_t& out, std::string& err) {
  if (value.empty()) return true;
  uint64_t r = 0;
  for (char c : value) {
    if (c < '0' || c > '9' || r > (UINT64_MAX - static_cast<uint64_t>(c - '0')) / 10) {
      err = std::string("invalid non-negative integer for '") + key + "': '" + value + "'";
      return false;
    }
    r = r * 10 + static_cast<uint64_t>(c - '0');
  }
  out = r;
  return true;
}
}  // namespace detail

// The declared pinned host KV bytes, the only setting QMoE needs. `get(key)` returns the session config value or ""
// when unset. Returns false and sets `err` on a malformed value.
inline bool ParseKvStreamHostPinnedBytes(const std::function<std::string(const char*)>& get, uint64_t& out,
                                         std::string& err) {
  out = 0;
  return detail::ParseKvStreamU64(kKvStreamHostPinnedBytesKey, get(kKvStreamHostPinnedBytesKey), out, err);
}

// All settings. `env_log` and `env_hot_cache_tokens` are the caller's reads of kKvStoreLogEnv and
// kKvStreamHotCacheTokensEnv; the latter applies when kKvStreamHotCacheTokensKey is unset. Returns false and sets
// `err` on a malformed value.
inline bool ParseKvBlockStoreConfig(const std::function<std::string(const char*)>& get,
                                    KvBlockStoreConfig& out, std::string& err, bool env_log,
                                    const std::string& env_hot_cache_tokens) {
  out = KvBlockStoreConfig{};
  const auto parse_u64 = [&](const char* key, uint64_t& dst) { return detail::ParseKvStreamU64(key, get(key), dst, err); };

  if (!ParseKvStreamHostPinnedBytes(get, out.host_pinned_bytes, err)) {
    return false;
  }
  if (!parse_u64(kKvStreamStageBytesKey, out.stage_bytes)) return false;

  const char* hot_key = kKvStreamHotCacheTokensKey;
  std::string hot_value = get(hot_key);
  if (hot_value.empty()) {
    hot_key = kKvStreamHotCacheTokensEnv;
    hot_value = env_hot_cache_tokens;
  }
  uint64_t u = 0;
  if (!detail::ParseKvStreamU64(hot_key, hot_value, u, err)) return false;
  if (u > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
    err = std::string(hot_key) + " is out of range";
    return false;
  }
  out.hot_cache_tokens = static_cast<int64_t>(u);

  u = static_cast<uint64_t>(out.zero_copy_max_query_tokens);
  if (!parse_u64(kKvStreamZeroCopyMaxQueryTokensKey, u)) return false;
  if (u > 1u << 20) {
    err = std::string(kKvStreamZeroCopyMaxQueryTokensKey) + " is out of range";
    return false;
  }
  out.zero_copy_max_query_tokens = static_cast<int32_t>(u);

  const std::string mode = get(kKvStreamDenseModeKey);
  if (!mode.empty()) {
    if (mode != "staged" && mode != "zero_copy") {
      err = std::string(kKvStreamDenseModeKey) + " must be 'staged' or 'zero_copy', got '" + mode + "'";
      return false;
    }
    out.dense_mode = mode;
  }
  out.log = env_log;
  return true;
}

class KvBlockStore {
 public:
  explicit KvBlockStore(int device_id = 0, std::shared_ptr<QMoESessionController> qmoe = nullptr)
      : device_id_(device_id), qmoe_(std::move(qmoe)) {}

  ~KvBlockStore() { Shutdown(); }

  KvBlockStore(const KvBlockStore&) = delete;
  KvBlockStore& operator=(const KvBlockStore&) = delete;

  // Records the settings once. The pinned bytes keep an earlier ConfigureHostPinnedBytes value.
  void Configure(const KvBlockStoreConfig& cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    if (configured_) return;
    const uint64_t pinned_bytes = cfg_.host_pinned_bytes;
    cfg_ = cfg;
    cfg_.host_pinned_bytes = pinned_bytes;
    configured_ = true;
    SetHostPinnedBytesLocked(cfg.host_pinned_bytes);
  }

  // Records only the declared pinned host KV bytes, once, and forwards them to QMoESessionController.
  void ConfigureHostPinnedBytes(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    SetHostPinnedBytesLocked(bytes);
  }

  // Whether Configure has recorded the settings.
  bool IsConfigured() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return configured_;
  }

  KvBlockStoreConfig Config() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_;
  }

  int DeviceId() const noexcept { return device_id_; }

  void RecordDenseStaged(uint64_t host_bytes) noexcept {
    dense_staged_calls_.fetch_add(1, std::memory_order_relaxed);
    dense_host_bytes_moved_.fetch_add(host_bytes, std::memory_order_relaxed);
  }

  void RecordDenseZeroCopy(uint64_t host_bytes) noexcept {
    dense_zero_copy_calls_.fetch_add(1, std::memory_order_relaxed);
    dense_host_bytes_moved_.fetch_add(host_bytes, std::memory_order_relaxed);
  }

  void RecordSelectiveCall() noexcept { selective_calls_.fetch_add(1, std::memory_order_relaxed); }

  // Logs telemetry once (when enabled); called by the owning EP on teardown.
  void Shutdown() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (shut_down_) return;
    shut_down_ = true;
    const uint64_t staged = dense_staged_calls_.load();
    const uint64_t zero_copy = dense_zero_copy_calls_.load();
    const uint64_t selective = selective_calls_.load();
    if (!cfg_.log || (staged == 0 && zero_copy == 0 && selective == 0)) return;
    std::fprintf(stderr,
                 "[KvBlockStore dev=%d] dense_staged=%llu dense_zc=%llu host_bytes_moved=%llu "
                 "selective_calls=%llu host_pinned_bytes=%llu\n",
                 device_id_, static_cast<unsigned long long>(staged), static_cast<unsigned long long>(zero_copy),
                 static_cast<unsigned long long>(dense_host_bytes_moved_.load()),
                 static_cast<unsigned long long>(selective), static_cast<unsigned long long>(cfg_.host_pinned_bytes));
  }

 private:
  void SetHostPinnedBytesLocked(uint64_t bytes) {
    if (pinned_bytes_configured_) return;
    cfg_.host_pinned_bytes = bytes;
    pinned_bytes_configured_ = true;
    if (qmoe_) {
      qmoe_->SetStreamedHostKvBytes(bytes);
    }
  }

  int device_id_ = 0;
  mutable std::mutex mu_;
  KvBlockStoreConfig cfg_;
  bool configured_ = false;
  bool pinned_bytes_configured_ = false;
  bool shut_down_ = false;
  std::shared_ptr<QMoESessionController> qmoe_;
  std::atomic<uint64_t> dense_staged_calls_{0};
  std::atomic<uint64_t> dense_zero_copy_calls_{0};
  std::atomic<uint64_t> dense_host_bytes_moved_{0};
  std::atomic<uint64_t> selective_calls_{0};
};

}  // namespace cuda
}  // namespace onnxruntime
