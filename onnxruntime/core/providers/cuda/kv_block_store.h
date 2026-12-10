// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Session-scoped CUDA KV Block Store (Design §4.7).
// Owned per CUDA EP / session instance (built-in and plugin EPs share this exact header)
// to hold transient kernel-facing resources for host-tiered streaming:
//   - per-layer fixed-address device hot caches for selective streaming (DSA / SPA),
//   - fixed-address device staging buffers + copy stream for dense staged streaming (PA),
//   - QMoESessionController pinned-host byte accounting,
//   - per-layer and session-level telemetry.

#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/providers/cuda/qmoe_session_controller.h"

namespace onnxruntime {
namespace cuda {

struct KvBlockStoreConfig {
  int64_t hot_cache_tokens = 0;            // session.kv_cache.hot_cache_tokens | ep.cuda.dsa_kv_hot_cache_tokens
  int32_t hot_page_tokens = 4;             // selective granularity (kv-stream kDsaKvHotPageTokens)
  uint64_t host_pinned_bytes = 0;          // session.kv_cache.host_pinned_bytes -> QMoESessionController
  std::string dense_mode = "staged";       // "staged" (default) or "zero_copy"
  int32_t zero_copy_max_query_tokens = 8;  // zero_copy mode decode threshold
  uint64_t stage_bytes = 0;                // fixed device stage budget
  bool log = false;                        // session.kv_cache.log | ORT_DSA_KV_STREAM_LOG | ORT_KV_STORE_LOG
};

// Parses every KvBlockStore setting from session config in one place, so the result does not depend
// on which kernel (PagedAttention, DynamicSparseAttention, ...) happens to configure the store first.
// `get(key)` returns the config value or "" when unset. Returns false and sets `err` on a malformed value.
inline bool ParseKvBlockStoreConfig(const std::function<std::string(const char*)>& get,
                                    KvBlockStoreConfig& out, std::string& err, bool env_log = false) {
  out = KvBlockStoreConfig{};
  auto parse_u64 = [&](const char* key, uint64_t& dst) {
    const std::string v = get(key);
    if (v.empty()) return true;
    uint64_t r = 0;
    for (char c : v) {
      if (c < '0' || c > '9' || r > (UINT64_MAX - 9) / 10) {
        err = std::string("invalid non-negative integer for '") + key + "': '" + v + "'";
        return false;
      }
      r = r * 10 + static_cast<uint64_t>(c - '0');
    }
    dst = r;
    return true;
  };
  uint64_t u = 0;
  if (!parse_u64("session.kv_cache.host_pinned_bytes", out.host_pinned_bytes)) return false;
  if (!parse_u64("session.kv_cache.stage_bytes", out.stage_bytes)) return false;
  u = 0;
  if (!parse_u64("session.kv_cache.hot_cache_tokens", u)) return false;
  if (u == 0 && !parse_u64("ep.cuda.dsa_kv_hot_cache_tokens", u)) return false;
  out.hot_cache_tokens = static_cast<int64_t>(u);
  u = static_cast<uint64_t>(out.zero_copy_max_query_tokens);
  if (!parse_u64("session.kv_cache.zero_copy_max_query_tokens", u)) return false;
  if (u > 1u << 20) {
    err = "session.kv_cache.zero_copy_max_query_tokens is out of range";
    return false;
  }
  out.zero_copy_max_query_tokens = static_cast<int32_t>(u);
  const std::string mode = get("session.kv_cache.dense_mode");
  if (!mode.empty()) {
    if (mode != "staged" && mode != "zero_copy") {
      err = "session.kv_cache.dense_mode must be 'staged' or 'zero_copy', got '" + mode + "'";
      return false;
    }
    out.dense_mode = mode;
  }
  const std::string log = get("session.kv_cache.log");
  if (!log.empty() && log != "0" && log != "1") {
    err = "session.kv_cache.log must be '0' or '1', got '" + log + "'";
    return false;
  }
  if (log == "1") {
    out.log = true;
  } else if (log.empty()) {
    out.log = env_log;  // ORT_KV_STORE_LOG, read by the caller
  }
  return true;
}

// Sticky error codes reported by the experimental KvFormat / tiered kernels through KvBlockStore.
enum KvStoreErrorCode : int32_t {
  kKvStoreErrorNone = 0,
  kKvStoreErrorHostAppendDestination = 1,  // an appended token resolved to a host-tier block
  kKvStoreErrorStageOverflow = 2,          // the dense staging buffer could not hold every host block
};

enum class KvHotLayoutKind : uint8_t {
  kContiguous = 0,  // DynamicSparseAttention BNSH contiguous cache
  kPaged = 1,       // SparsePagedAttention paged cache
};

struct KvHotCacheGeometry {
  int32_t kv_heads = 0;
  int32_t head_bytes_k = 0;
  int32_t head_bytes_v = 0;
  int32_t side_bytes_k = 0;
  int32_t side_bytes_v = 0;
  int32_t page_tokens = 4;
  int64_t n_logical_pages = 0;
  int32_t n_slots = 0;
  KvHotLayoutKind layout = KvHotLayoutKind::kPaged;
};

struct KvHotCache {
  static constexpr int kCtlInts = 16;

  KvHotCacheGeometry geom;
  void* hot_key = nullptr;          // [n_slots, page_tokens, kv_heads, head_bytes_k]
  void* hot_value = nullptr;        // [n_slots, page_tokens, kv_heads, head_bytes_v]
  void* hot_k_side = nullptr;       // [n_slots, page_tokens, kv_heads, side_bytes_k] (optional)
  void* hot_v_side = nullptr;       // [n_slots, page_tokens, kv_heads, side_bytes_v] (optional)
  int32_t* page_table = nullptr;    // [n_logical_pages] -> slot in [0, n_slots) or -1
  int32_t* slot_page = nullptr;     // [n_slots] -> logical page or -1
  int32_t* slot_stamp = nullptr;    // [n_slots] resolve epoch
  int32_t* slot_ref = nullptr;      // [n_slots] CLOCK reference bit
  int32_t* slot_version = nullptr;  // [n_slots] host block version at insertion
  int32_t* miss_page = nullptr;     // [n_slots] scratch for missed pages
  int32_t* miss_slot = nullptr;     // [n_slots] scratch for target slots
  int32_t* ctl = nullptr;           // [kCtlInts] device control & 64-bit counters; ctl[15] = cached_generation
  size_t total_device_bytes = 0;
  const void* bound_host_k = nullptr;
  const void* bound_host_v = nullptr;

  ~KvHotCache() { Release(); }

  void Release() noexcept {
    auto free_ptr = [](auto*& p) {
      if (p != nullptr) {
        cudaFree(p);
        p = nullptr;
      }
    };
    free_ptr(hot_key);
    free_ptr(hot_value);
    free_ptr(hot_k_side);
    free_ptr(hot_v_side);
    free_ptr(page_table);
    free_ptr(slot_page);
    free_ptr(slot_stamp);
    free_ptr(slot_ref);
    free_ptr(slot_version);
    free_ptr(miss_page);
    free_ptr(miss_slot);
    free_ptr(ctl);
    total_device_bytes = 0;
  }

  cudaError_t Allocate(const KvHotCacheGeometry& g, cudaStream_t stream) {
    Release();
    geom = g;
    const size_t slot_tokens = static_cast<size_t>(g.n_slots) * static_cast<size_t>(g.page_tokens);
    const size_t k_bytes = slot_tokens * static_cast<size_t>(g.kv_heads) * static_cast<size_t>(g.head_bytes_k);
    const size_t v_bytes = slot_tokens * static_cast<size_t>(g.kv_heads) * static_cast<size_t>(g.head_bytes_v);
    const size_t ks_bytes = slot_tokens * static_cast<size_t>(g.kv_heads) * static_cast<size_t>(g.side_bytes_k);
    const size_t vs_bytes = slot_tokens * static_cast<size_t>(g.kv_heads) * static_cast<size_t>(g.side_bytes_v);

    auto alloc = [&](auto** ptr, size_t bytes) -> cudaError_t {
      if (bytes == 0) {
        *ptr = nullptr;
        return cudaSuccess;
      }
      cudaError_t err = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
      if (err == cudaSuccess) total_device_bytes += bytes;
      return err;
    };

    cudaError_t err = cudaSuccess;
    if ((err = alloc(&hot_key, k_bytes)) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&hot_value, v_bytes)) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&hot_k_side, ks_bytes)) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&hot_v_side, vs_bytes)) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&page_table, static_cast<size_t>(g.n_logical_pages) * sizeof(int32_t))) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&slot_page, static_cast<size_t>(g.n_slots) * sizeof(int32_t))) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&slot_stamp, static_cast<size_t>(g.n_slots) * sizeof(int32_t))) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&slot_ref, static_cast<size_t>(g.n_slots) * sizeof(int32_t))) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&slot_version, static_cast<size_t>(g.n_slots) * sizeof(int32_t))) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&miss_page, static_cast<size_t>(g.n_slots) * sizeof(int32_t))) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&miss_slot, static_cast<size_t>(g.n_slots) * sizeof(int32_t))) != cudaSuccess) {
      Release();
      return err;
    }
    if ((err = alloc(&ctl, static_cast<size_t>(kCtlInts) * sizeof(int32_t))) != cudaSuccess) {
      Release();
      return err;
    }

    // Initialize maps to empty (-1) and control/counters to 0.
    cudaMemsetAsync(page_table, 0xff, static_cast<size_t>(g.n_logical_pages) * sizeof(int32_t), stream);
    cudaMemsetAsync(slot_page, 0xff, static_cast<size_t>(g.n_slots) * sizeof(int32_t), stream);
    cudaMemsetAsync(slot_stamp, 0, static_cast<size_t>(g.n_slots) * sizeof(int32_t), stream);
    cudaMemsetAsync(slot_ref, 0, static_cast<size_t>(g.n_slots) * sizeof(int32_t), stream);
    cudaMemsetAsync(slot_version, 0, static_cast<size_t>(g.n_slots) * sizeof(int32_t), stream);
    cudaMemsetAsync(ctl, 0, static_cast<size_t>(kCtlInts) * sizeof(int32_t), stream);
    return cudaGetLastError();
  }
};

struct KvStageBuffer {
  uint8_t* data = nullptr;
  size_t capacity_bytes = 0;
  int32_t* rewritten_block_table = nullptr;
  size_t bt_capacity_elems = 0;
  int32_t* host_id_list = nullptr;
  size_t host_list_capacity = 0;
  int32_t* ctl = nullptr;  // [4]: [0]=staged_count, [1]=overflow_flag
  cudaEvent_t ready_event = nullptr;
  cudaEvent_t consumed_event = nullptr;

  ~KvStageBuffer() { Release(); }

  void Release() noexcept {
    if (data) {
      cudaFree(data);
      data = nullptr;
      capacity_bytes = 0;
    }
    if (rewritten_block_table) {
      cudaFree(rewritten_block_table);
      rewritten_block_table = nullptr;
      bt_capacity_elems = 0;
    }
    if (host_id_list) {
      cudaFree(host_id_list);
      host_id_list = nullptr;
      host_list_capacity = 0;
    }
    if (ctl) {
      cudaFree(ctl);
      ctl = nullptr;
    }
    if (ready_event) {
      cudaEventDestroy(ready_event);
      ready_event = nullptr;
    }
    if (consumed_event) {
      cudaEventDestroy(consumed_event);
      consumed_event = nullptr;
    }
  }

  cudaError_t Ensure(size_t data_bytes, size_t bt_elems, size_t max_host_blocks) {
    if (data_bytes > capacity_bytes) {
      if (data) {
        cudaFree(data);
        data = nullptr;
        capacity_bytes = 0;
      }
      cudaError_t err = cudaMalloc(&data, data_bytes);
      if (err != cudaSuccess) return err;
      capacity_bytes = data_bytes;
    }
    if (bt_elems > bt_capacity_elems) {
      if (rewritten_block_table) {
        cudaFree(rewritten_block_table);
        rewritten_block_table = nullptr;
        bt_capacity_elems = 0;
      }
      cudaError_t err = cudaMalloc(&rewritten_block_table, bt_elems * sizeof(int32_t));
      if (err != cudaSuccess) return err;
      bt_capacity_elems = bt_elems;
    }
    if (max_host_blocks > host_list_capacity) {
      if (host_id_list) {
        cudaFree(host_id_list);
        host_id_list = nullptr;
        host_list_capacity = 0;
      }
      cudaError_t err = cudaMalloc(&host_id_list, max_host_blocks * sizeof(int32_t));
      if (err != cudaSuccess) return err;
      host_list_capacity = max_host_blocks;
    }
    if (ctl == nullptr) {
      cudaError_t err = cudaMalloc(&ctl, 4 * sizeof(int32_t));
      if (err != cudaSuccess) return err;
      cudaMemset(ctl, 0, 4 * sizeof(int32_t));
    }
    if (ready_event == nullptr) {
      cudaError_t err = cudaEventCreateWithFlags(&ready_event, cudaEventDisableTiming);
      if (err != cudaSuccess) return err;
    }
    if (consumed_event == nullptr) {
      cudaError_t err = cudaEventCreateWithFlags(&consumed_event, cudaEventDisableTiming);
      if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
  }
};

struct KvStoreStats {
  uint64_t dense_staged_calls = 0;
  uint64_t dense_zero_copy_calls = 0;
  uint64_t dense_host_bytes_moved = 0;
  uint64_t selective_calls = 0;
  uint64_t selective_overflows = 0;
  uint64_t host_pinned_bytes = 0;
  uint64_t hot_cache_device_bytes = 0;
  uint64_t stage_device_bytes = 0;
};

class KvBlockStore {
 public:
  explicit KvBlockStore(int device_id = 0, std::shared_ptr<QMoESessionController> qmoe = nullptr)
      : device_id_(device_id), qmoe_(std::move(qmoe)) {}

  ~KvBlockStore() { Shutdown(); }

  KvBlockStore(const KvBlockStore&) = delete;
  KvBlockStore& operator=(const KvBlockStore&) = delete;

  void Configure(const KvBlockStoreConfig& cfg) {
    std::lock_guard<std::mutex> lock(mu_);
    cfg_ = cfg;
    configured_ = true;
    if (error_flag_host_ == nullptr) {
      // Mapped pinned flag: kernels store a sticky error code; the host reads it on the next call.
      void* h = nullptr;
      if (cudaHostAlloc(&h, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
          error_flag_host_ = static_cast<volatile int32_t*>(h);
          error_flag_dev_ = static_cast<int32_t*>(d);
          *error_flag_host_ = 0;
        } else {
          cudaFreeHost(h);
        }
      }
      cudaGetLastError();
    }
    if (qmoe_ && cfg_.host_pinned_bytes > 0) {
      qmoe_->SetStreamedHostKvBytes(cfg_.host_pinned_bytes);
      // The WDDM reserve relaxation is tuned for the selective (hot-cache) path only.
      if (cfg_.hot_cache_tokens > 0) {
        qmoe_->SetKvHotCacheStreaming(true);
      }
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

  // Device alias of the sticky error flag (nullptr if unavailable).
  int32_t* ErrorFlagDevice() const noexcept { return error_flag_dev_; }

  // Returns and clears the sticky error code written by kernels of earlier steps.
  int32_t ConsumeError() noexcept {
    if (error_flag_host_ == nullptr) return kKvStoreErrorNone;
    const int32_t code = *error_flag_host_;
    if (code != kKvStoreErrorNone) *error_flag_host_ = kKvStoreErrorNone;
    return code;
  }

  cudaError_t GetOrCreateHotCache(const void* node_key, const KvHotCacheGeometry& geom,
                                  cudaStream_t stream, KvHotCache** out) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& ptr = hot_caches_[node_key];
    if (!ptr || ptr->geom.n_logical_pages != geom.n_logical_pages ||
        ptr->geom.n_slots != geom.n_slots || ptr->geom.head_bytes_k != geom.head_bytes_k ||
        ptr->geom.head_bytes_v != geom.head_bytes_v || ptr->geom.side_bytes_k != geom.side_bytes_k ||
        ptr->geom.side_bytes_v != geom.side_bytes_v || ptr->geom.kv_heads != geom.kv_heads) {
      if (!ptr) ptr = std::make_unique<KvHotCache>();
      cudaError_t err = ptr->Allocate(geom, stream);
      if (err != cudaSuccess) return err;
    }
    *out = ptr.get();
    return cudaSuccess;
  }

  // Returns a stage buffer of at least the requested sizes. Growing it allocates, which is not allowed while
  // `stream` is being captured; in that case cudaErrorStreamCaptureUnsupported is returned so the caller can
  // fail instead of corrupting the capture. Run a warm-up step with the largest shapes before capturing.
  cudaError_t EnsureStage(int buf_idx, size_t data_bytes, size_t bt_elems, size_t max_host_blocks,
                          cudaStream_t stream, KvStageBuffer** out) {
    std::lock_guard<std::mutex> lock(mu_);
    const int idx = buf_idx & 1;
    KvStageBuffer& sb = stage_[idx];
    const bool needs_alloc = data_bytes > sb.capacity_bytes || bt_elems > sb.bt_capacity_elems ||
                             max_host_blocks > sb.host_list_capacity || sb.ctl == nullptr;
    if (needs_alloc) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      if (stream != nullptr && cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
          cap != cudaStreamCaptureStatusNone) {
        return cudaErrorStreamCaptureUnsupported;
      }
      // Outstanding work may still read the old buffers.
      if (stream != nullptr) {
        cudaError_t serr = cudaStreamSynchronize(stream);
        if (serr != cudaSuccess) return serr;
      }
    }
    cudaError_t err = sb.Ensure(data_bytes, bt_elems, max_host_blocks);
    if (err != cudaSuccess) return err;
    *out = &sb;
    return cudaSuccess;
  }

  cudaStream_t CopyStream() {
    std::lock_guard<std::mutex> lock(mu_);
    if (copy_stream_ == nullptr) {
      cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking);
    }
    return copy_stream_;
  }

  void RecordDenseStaged(uint64_t host_bytes) noexcept {
    dense_staged_calls_.fetch_add(1, std::memory_order_relaxed);
    dense_host_bytes_moved_.fetch_add(host_bytes, std::memory_order_relaxed);
  }

  void RecordDenseZeroCopy(uint64_t host_bytes) noexcept {
    dense_zero_copy_calls_.fetch_add(1, std::memory_order_relaxed);
    dense_host_bytes_moved_.fetch_add(host_bytes, std::memory_order_relaxed);
  }

  void RecordSelectiveCall() noexcept {
    selective_calls_.fetch_add(1, std::memory_order_relaxed);
  }

  KvStoreStats Stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    KvStoreStats s;
    s.dense_staged_calls = dense_staged_calls_.load(std::memory_order_relaxed);
    s.dense_zero_copy_calls = dense_zero_copy_calls_.load(std::memory_order_relaxed);
    s.dense_host_bytes_moved = dense_host_bytes_moved_.load(std::memory_order_relaxed);
    s.selective_calls = selective_calls_.load(std::memory_order_relaxed);
    s.selective_overflows = selective_overflows_.load(std::memory_order_relaxed);
    s.host_pinned_bytes = cfg_.host_pinned_bytes;
    for (const auto& [k, v] : hot_caches_) {
      if (v) s.hot_cache_device_bytes += v->total_device_bytes;
    }
    s.stage_device_bytes = stage_[0].capacity_bytes + stage_[1].capacity_bytes;
    return s;
  }

  void Shutdown() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (cfg_.log && (dense_staged_calls_.load() > 0 || dense_zero_copy_calls_.load() > 0 ||
                     selective_calls_.load() > 0 || !hot_caches_.empty())) {
      size_t hot_bytes = 0;
      for (const auto& [k, v] : hot_caches_) {
        if (v) hot_bytes += v->total_device_bytes;
      }
      std::fprintf(stderr,
                   "[KvBlockStore dev=%d] dense_staged=%llu dense_zc=%llu host_bytes_moved=%llu "
                   "selective_calls=%llu hot_bytes=%zu stage_bytes=%zu host_pinned_bytes=%llu\n",
                   device_id_,
                   static_cast<unsigned long long>(dense_staged_calls_.load()),
                   static_cast<unsigned long long>(dense_zero_copy_calls_.load()),
                   static_cast<unsigned long long>(dense_host_bytes_moved_.load()),
                   static_cast<unsigned long long>(selective_calls_.load()),
                   hot_bytes,
                   stage_[0].capacity_bytes + stage_[1].capacity_bytes,
                   static_cast<unsigned long long>(cfg_.host_pinned_bytes));
    }
    hot_caches_.clear();
    stage_[0].Release();
    stage_[1].Release();
    if (copy_stream_ != nullptr) {
      cudaStreamDestroy(copy_stream_);
      copy_stream_ = nullptr;
    }
    if (error_flag_host_ != nullptr) {
      cudaFreeHost(const_cast<int32_t*>(error_flag_host_));
      error_flag_host_ = nullptr;
      error_flag_dev_ = nullptr;
    }
  }

 private:
  int device_id_ = 0;
  mutable std::mutex mu_;
  KvBlockStoreConfig cfg_;
  bool configured_ = false;
  volatile int32_t* error_flag_host_ = nullptr;
  int32_t* error_flag_dev_ = nullptr;
  std::shared_ptr<QMoESessionController> qmoe_;
  std::unordered_map<const void*, std::unique_ptr<KvHotCache>> hot_caches_;
  KvStageBuffer stage_[2];
  cudaStream_t copy_stream_ = nullptr;
  std::atomic<uint64_t> dense_staged_calls_{0};
  std::atomic<uint64_t> dense_zero_copy_calls_{0};
  std::atomic<uint64_t> dense_host_bytes_moved_{0};
  std::atomic<uint64_t> selective_calls_{0};
  std::atomic<uint64_t> selective_overflows_{0};
};

}  // namespace cuda
}  // namespace onnxruntime
