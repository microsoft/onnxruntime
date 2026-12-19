// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Session-scoped CUDA KV block store (Design §4.7), owned per CUDA EP instance. Built-in and plugin EPs share this
// header. It holds the DSA host KV streaming settings, parsed once so they do not depend on which kernel configures
// the store first, and forwards the declared pinned host KV bytes to QMoESessionController. Kernel-facing buffers
// (DSA hot caches) stay with their kernels.

#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "core/providers/cuda/qmoe_session_controller.h"

namespace onnxruntime {
namespace cuda {

// CUDA EP session configuration keys for DSA host KV streaming. They are EP tuning settings, not public session
// options; graph-level KV settings live under session.kv_cache.* in onnxruntime_session_options_config_keys.h.
inline constexpr const char* kKvStreamHostPinnedBytesKey = "ep.cuda.dsa_streamed_host_kv_bytes";
inline constexpr const char* kKvStreamHotCacheTokensKey = "ep.cuda.dsa_kv_hot_cache_tokens";
inline constexpr const char* kKvStreamHotCacheTokensEnv = "ORT_DSA_KV_HOT_CACHE_TOKENS";

struct KvBlockStoreConfig {
  int64_t hot_cache_tokens = 0;    // DSA per-layer device hot-cache window (0 = disabled)
  uint64_t host_pinned_bytes = 0;  // declared pinned host KV bytes -> QMoESessionController
};

// `get(key)` returns the session config value or "" when unset. `env_hot_cache_tokens` is the caller's read of
// kKvStreamHotCacheTokensEnv. Returns false and sets `err` on a malformed value.
inline bool ParseKvBlockStoreConfig(const std::function<std::string(const char*)>& get,
                                    KvBlockStoreConfig& out, std::string& err,
                                    const std::string& env_hot_cache_tokens) {
  out = KvBlockStoreConfig{};
  auto parse_u64_value = [&](const char* key, const std::string& v, uint64_t& dst) {
    if (v.empty()) return true;
    uint64_t r = 0;
    for (char c : v) {
      if (c < '0' || c > '9' || r > (UINT64_MAX - static_cast<uint64_t>(c - '0')) / 10) {
        err = std::string("invalid non-negative integer for '") + key + "': '" + v + "'";
        return false;
      }
      r = r * 10 + static_cast<uint64_t>(c - '0');
    }
    dst = r;
    return true;
  };

  if (!parse_u64_value(kKvStreamHostPinnedBytesKey, get(kKvStreamHostPinnedBytesKey), out.host_pinned_bytes)) {
    return false;
  }

  const char* hot_key = kKvStreamHotCacheTokensKey;
  std::string hot_value = get(hot_key);
  if (hot_value.empty()) {
    hot_key = kKvStreamHotCacheTokensEnv;
    hot_value = env_hot_cache_tokens;
  }
  uint64_t u = 0;
  if (!parse_u64_value(hot_key, hot_value, u)) return false;
  if (u > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
    err = std::string(hot_key) + " is out of range";
    return false;
  }
  out.hot_cache_tokens = static_cast<int64_t>(u);
  return true;
}

class KvBlockStore {
 public:
  explicit KvBlockStore(int device_id = 0, std::shared_ptr<QMoESessionController> qmoe = nullptr)
      : device_id_(device_id), qmoe_(std::move(qmoe)) {}

  KvBlockStore(const KvBlockStore&) = delete;
  KvBlockStore& operator=(const KvBlockStore&) = delete;

  void Configure(const KvBlockStoreConfig& cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    if (configured_) return;
    cfg_ = cfg;
    configured_ = true;
    if (qmoe_) {
      qmoe_->SetStreamedHostKvBytes(cfg_.host_pinned_bytes);
    }
  }

  bool IsConfigured() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return configured_;
  }

  KvBlockStoreConfig Config() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cfg_;
  }

  int DeviceId() const noexcept { return device_id_; }

 private:
  int device_id_ = 0;
  mutable std::mutex mu_;
  KvBlockStoreConfig cfg_;
  bool configured_ = false;
  std::shared_ptr<QMoESessionController> qmoe_;
};

}  // namespace cuda
}  // namespace onnxruntime
