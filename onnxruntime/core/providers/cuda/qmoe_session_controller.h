// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Session-scoped QMoE Offload Controller (v3 Design Sections 5.1, 7.1, 7.6, 7.7, 8, 9).
// Owned per CUDA EP / session instance so plugin and built-in EPs share the exact same
// lifecycle, completion, landing-ring, CPU service, and observation commit contracts without
// crossing the C ABI with core-internal types.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#pragma comment(lib, "dxgi.lib")
#ifdef interface
#undef interface
#endif
#ifdef small
#undef small
#endif
#ifdef ERROR
#undef ERROR
#endif
#ifdef GetMessage
#undef GetMessage
#endif
#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#endif
#endif

#include <cuda_runtime.h>

#ifndef SHARED_PROVIDER
#include "core/common/status.h"
#ifndef BUILD_CUDA_EP_AS_PLUGIN
#include "core/common/logging/logging.h"
#endif
#endif
#include "core/framework/moe_offload_plan.h"
#include "core/providers/cuda/bounded_pinned_pool.h"
#include "core/providers/cuda/cuda_device_memory_budget.h"
#include "core/providers/cuda/moe_shared_expert_bridge.h"
#include "core/providers/cuda/qmoe_run_controls.h"

namespace onnxruntime::cuda {

// `session_scope` identifies the session whose arenas were shrunk (the address of its QMoESessionController), or is
// null when the session has no offload nodes.
using QMoEDeviceArenasShrunkHook = void (*)(int device_id, const void* session_scope) noexcept;

inline std::atomic<QMoEDeviceArenasShrunkHook>& GetQMoEDeviceArenasShrunkHook() noexcept {
  static std::atomic<QMoEDeviceArenasShrunkHook> hook{nullptr};
  return hook;
}

inline void SetQMoEDeviceArenasShrunkHook(QMoEDeviceArenasShrunkHook fn) noexcept {
  GetQMoEDeviceArenasShrunkHook().store(fn, std::memory_order_release);
}

inline void NotifyQMoEDeviceArenasShrunk(int device_id, const void* session_scope) noexcept {
  if (auto fn = GetQMoEDeviceArenasShrunkHook().load(std::memory_order_acquire)) {
    fn(device_id, session_scope);
  }
}

// Per-invocation completion & observation record (v3 Section 7.1).
struct QMoEInvocationRecord {
  uint64_t run_id = 0;
  uint64_t invocation_id = 0;
  int64_t layer_index = -1;
  std::string node_name;

  std::mutex mutex;
  std::condition_variable cv;
  bool cpu_done = false;
  bool completed = false;
  bool failed = false;
  std::string error_message;

  // Optional callback invoked when the run commits its observations upon successful completion.
  std::function<void()> commit_observation;
  // Optional drain callback invoked during OnRunEnd if the invocation is still in flight.
  std::function<common::Status()> drain_device;
  cudaStream_t main_stream = nullptr;
  bool has_main_stream = false;

  void MarkFailed(std::string msg) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!failed) {
      failed = true;
      error_message = std::move(msg);
    }
    cpu_done = true;
    cv.notify_all();
  }

  void MarkCpuDone() {
    std::lock_guard<std::mutex> lock(mutex);
    cpu_done = true;
    cv.notify_all();
  }

  void MarkCompleted() {
    std::lock_guard<std::mutex> lock(mutex);
    cpu_done = true;
    completed = true;
    cv.notify_all();
  }
};

// Session-scoped landing ring with per-bank, per-generation event ordering (v3 Section 7.6 / F5 & F4).
struct QMoESessionLandingRing {
  std::mutex mutex;
  int device_id = -1;
  std::shared_ptr<SessionBudgetAccount> budget_account;
  std::shared_ptr<CudaDeviceMemoryBudget> session_pinned_budget;
  uint8_t* landing = nullptr;
  size_t landing_bytes = 0;
  uint8_t* pinned = nullptr;
  size_t pinned_bytes = 0;
  cudaStream_t copy_stream = nullptr;
  std::vector<cudaEvent_t> copy_done;
  std::vector<cudaEvent_t> gemm_done;

  // Per-bank (0, 1) cross-layer handoff events (F5):
  //   landing_ready[b]       recorded on copy_stream after H2D wave into bank b
  //   last_gemm_done[b]      recorded on compute stream after wave GEMM reads bank b
  //   promotion_read_done[b] recorded on promotion/compute stream after D2D promotion reads bank b
  cudaEvent_t landing_ready[2]{nullptr, nullptr};
  cudaEvent_t last_gemm_done[2]{nullptr, nullptr};
  cudaEvent_t promotion_read_done[2]{nullptr, nullptr};
  bool bank_has_gemm[2]{false, false};
  bool bank_has_promotion[2]{false, false};
  uint64_t bank_generation[2]{0, 0};

  ~QMoESessionLandingRing() {
    Shutdown();
  }

  void Shutdown() noexcept {
    std::lock_guard<std::mutex> lock(mutex);
    int prev_dev = -1;
    const bool restore_dev = (device_id >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id);
    if (restore_dev) {
      static_cast<void>(cudaSetDevice(device_id));
    }
    if (copy_stream) {
      static_cast<void>(cudaStreamSynchronize(copy_stream));
    }
    for (int b = 0; b < 2; ++b) {
      if (landing_ready[b]) {
        static_cast<void>(cudaEventDestroy(landing_ready[b]));
        landing_ready[b] = nullptr;
      }
      if (last_gemm_done[b]) {
        static_cast<void>(cudaEventDestroy(last_gemm_done[b]));
        last_gemm_done[b] = nullptr;
      }
      if (promotion_read_done[b]) {
        static_cast<void>(cudaEventDestroy(promotion_read_done[b]));
        promotion_read_done[b] = nullptr;
      }
      bank_has_gemm[b] = false;
      bank_has_promotion[b] = false;
    }
    for (auto ev : copy_done) {
      if (ev) static_cast<void>(cudaEventDestroy(ev));
    }
    copy_done.clear();
    for (auto ev : gemm_done) {
      if (ev) static_cast<void>(cudaEventDestroy(ev));
    }
    gemm_done.clear();
    if (copy_stream) {
      static_cast<void>(cudaStreamDestroy(copy_stream));
      copy_stream = nullptr;
    }
    if (pinned) {
      auto pinned_budget = GetCudaHostPinnedMemoryBudget();
      if (session_pinned_budget && pinned_bytes > 0) session_pinned_budget->BeginFree(pinned_bytes);
      if (pinned_budget && pinned_bytes > 0) pinned_budget->BeginFreeAllocated(pinned_bytes);
      const bool ok = (cudaFreeHost(pinned) == cudaSuccess);
      if (pinned_budget && pinned_bytes > 0) pinned_budget->FinishFreeAllocated(pinned_bytes, ok);
      if (session_pinned_budget && pinned_bytes > 0) session_pinned_budget->FinishFree(pinned_bytes, ok);
      pinned = nullptr;
      pinned_bytes = 0;
    }
    if (landing) {
      if (budget_account && landing_bytes > 0) {
        budget_account->BeginFree(landing_bytes);
        const bool ok = (cudaFree(landing) == cudaSuccess);
        budget_account->FinishFree(landing_bytes, ok);
      } else {
        auto dev_budget = (device_id >= 0) ? GetCudaDeviceMemoryBudgetByOrdinal(device_id) : nullptr;
        if (dev_budget && landing_bytes > 0) dev_budget->BeginFree(landing_bytes);
        const bool ok = (cudaFree(landing) == cudaSuccess);
        if (dev_budget && landing_bytes > 0) dev_budget->FinishFree(landing_bytes, ok);
      }
      landing = nullptr;
      landing_bytes = 0;
    }
    if (restore_dev) {
      static_cast<void>(cudaSetDevice(prev_dev));
    }
  }

  common::Status Ensure(int dev_id, size_t landing_needed, size_t pinned_needed, size_t waves) {
    device_id = dev_id;
    int prev_dev = -1;
    const bool restore_dev = (dev_id >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev_id);
    if (restore_dev) {
      cudaError_t set_err = cudaSetDevice(dev_id);
      if (set_err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload landing cudaSetDevice failed: ",
                               cudaGetErrorString(set_err));
      }
    }
    struct RestoreGuard {
      int prev{-1};
      bool active{false};
      ~RestoreGuard() {
        if (active) static_cast<void>(cudaSetDevice(prev));
      }
    } restore_guard{prev_dev, restore_dev};
    if (!copy_stream) {
      cudaError_t err = cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking);
      if (err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload failed to create copy_stream: ", cudaGetErrorString(err));
      }
    }
    for (int b = 0; b < 2; ++b) {
      if (!landing_ready[b]) {
        cudaError_t err = cudaEventCreateWithFlags(&landing_ready[b], cudaEventDisableTiming);
        if (err != cudaSuccess) return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, cudaGetErrorString(err));
      }
      if (!last_gemm_done[b]) {
        cudaError_t err = cudaEventCreateWithFlags(&last_gemm_done[b], cudaEventDisableTiming);
        if (err != cudaSuccess) return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, cudaGetErrorString(err));
      }
      if (!promotion_read_done[b]) {
        cudaError_t err = cudaEventCreateWithFlags(&promotion_read_done[b], cudaEventDisableTiming);
        if (err != cudaSuccess) return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, cudaGetErrorString(err));
      }
    }
    if (landing_needed > landing_bytes) {
      if (copy_stream) static_cast<void>(cudaStreamSynchronize(copy_stream));
      for (int b = 0; b < 2; ++b) {
        if (bank_has_gemm[b]) static_cast<void>(cudaEventSynchronize(last_gemm_done[b]));
        if (bank_has_promotion[b]) static_cast<void>(cudaEventSynchronize(promotion_read_done[b]));
        bank_has_gemm[b] = false;
        bank_has_promotion[b] = false;
      }
      auto dev_budget = GetCudaDeviceMemoryBudgetByOrdinal(dev_id);
      SessionBudgetAccount::CombinedReservation acct_res;
      CudaDeviceMemoryBudget::Reservation res;
      try {
        if (budget_account) {
          acct_res = budget_account->Reserve(landing_needed);
        } else if (dev_budget) {
          res = dev_budget->Reserve(landing_needed);
        }
      } catch (const std::exception& ex) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload landing budget reservation failed: ", ex.what());
      }
      uint8_t* new_landing = nullptr;
      cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&new_landing), landing_needed);
      if (err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload landing cudaMalloc failed: ", cudaGetErrorString(err));
      }
      if (budget_account) {
        acct_res.Commit();
      } else if (res.Active()) {
        res.Commit();
      }
      if (landing) {
        if (budget_account && landing_bytes > 0) {
          budget_account->BeginFree(landing_bytes);
          const bool ok = (cudaFree(landing) == cudaSuccess);
          budget_account->FinishFree(landing_bytes, ok);
        } else {
          if (dev_budget && landing_bytes > 0) dev_budget->BeginFree(landing_bytes);
          const bool ok = (cudaFree(landing) == cudaSuccess);
          if (dev_budget && landing_bytes > 0) dev_budget->FinishFree(landing_bytes, ok);
        }
      }
      landing = new_landing;
      landing_bytes = landing_needed;
    }
    if (pinned_needed > pinned_bytes) {
      if (copy_stream) static_cast<void>(cudaStreamSynchronize(copy_stream));
      auto pinned_budget = GetCudaHostPinnedMemoryBudget();
      if (pinned) {
        if (session_pinned_budget && pinned_bytes > 0) session_pinned_budget->BeginFree(pinned_bytes);
        if (pinned_budget && pinned_bytes > 0) pinned_budget->BeginFreeAllocated(pinned_bytes);
        const bool ok = (cudaFreeHost(pinned) == cudaSuccess);
        if (pinned_budget && pinned_bytes > 0) pinned_budget->FinishFreeAllocated(pinned_bytes, ok);
        if (session_pinned_budget && pinned_bytes > 0) session_pinned_budget->FinishFree(pinned_bytes, ok);
        pinned = nullptr;
        pinned_bytes = 0;
      }
      CudaDeviceMemoryBudget::Reservation sess_res;
      CudaDeviceMemoryBudget::Reservation res;
      try {
        if (session_pinned_budget) sess_res = session_pinned_budget->Reserve(pinned_needed);
        if (pinned_budget) res = pinned_budget->ReserveAllocated(pinned_needed);
      } catch (const std::exception& ex) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload landing pinned budget reservation failed: ", ex.what());
      }
      uint8_t* new_pinned = nullptr;
      cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&new_pinned), pinned_needed, cudaHostAllocPortable);
      if (err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload landing cudaHostAlloc failed: ", cudaGetErrorString(err));
      }
      if (sess_res.Active()) sess_res.Commit();
      if (res.Active()) res.Commit();
      pinned = new_pinned;
      pinned_bytes = pinned_needed;
    }
    while (copy_done.size() < waves) {
      cudaEvent_t copy_ev = nullptr;
      cudaEvent_t gemm_ev = nullptr;
      cudaError_t err1 = cudaEventCreateWithFlags(&copy_ev, cudaEventDisableTiming);
      if (err1 != cudaSuccess) return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, cudaGetErrorString(err1));
      cudaError_t err2 = cudaEventCreateWithFlags(&gemm_ev, cudaEventDisableTiming);
      if (err2 != cudaSuccess) {
        static_cast<void>(cudaEventDestroy(copy_ev));
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, cudaGetErrorString(err2));
      }
      copy_done.push_back(copy_ev);
      gemm_done.push_back(gemm_ev);
    }
    return common::Status::OK();
  }
};

class QMoESessionController {
 public:
  struct GraphReplayNodeHook {
    const void* owner = nullptr;
    std::function<common::Status(cudaStream_t)> before_replay;
    std::function<common::Status(cudaStream_t, bool)> after_replay;
  };

  // What PlanAndAdmitSession wants logged. This header is compiled into the built-in EP, the plugin EP and the test
  // modules against different logging back ends, and inline code of a test module must not read the host's default
  // logger, which is host data. The caller therefore logs these with its own logger.
  struct SessionPlanReport {
    std::string paging_warning;  // Windows only: GPU memory was paged out to WDDM shared memory while materializing.
    std::string host_budget_warning;
    std::string summary;  // The plan this call committed. Empty when there was nothing to plan.
  };

  explicit QMoESessionController(int device_id = 0)
      : device_id_(device_id),
        landing_ring_(std::make_shared<QMoESessionLandingRing>()),
        pinned_budget_(std::make_shared<CudaDeviceMemoryBudget>()) {
    if (landing_ring_) {
      landing_ring_->session_pinned_budget = pinned_budget_;
    }
    RegisterActiveController(this);
  }

  ~QMoESessionController() {
    Shutdown();
  }

  void RegisterOffloadNode() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++registered_nodes_;
  }

  void RegisterGraphReplayHook(const void* owner,
                               std::function<common::Status(cudaStream_t)> before_replay,
                               std::function<common::Status(cudaStream_t, bool)> after_replay = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& h : graph_replay_hooks_) {
      if (h.owner == owner) {
        h.before_replay = std::move(before_replay);
        h.after_replay = std::move(after_replay);
        return;
      }
    }
    graph_replay_hooks_.push_back({owner, std::move(before_replay), std::move(after_replay)});
  }

  void UnregisterOffloadNode(const void* owner) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = graph_replay_hooks_.begin(); it != graph_replay_hooks_.end();) {
      if (it->owner == owner) {
        it = graph_replay_hooks_.erase(it);
      } else {
        ++it;
      }
    }
    if (registered_nodes_ > 0) --registered_nodes_;
  }

  void BumpGraphGeneration() noexcept {
    graph_generation_.fetch_add(1, std::memory_order_acq_rel);
  }

  uint64_t GraphGeneration() const noexcept {
    return graph_generation_.load(std::memory_order_acquire);
  }

  // A warm-up run of this session loaded cold-expert host pages that the next live run should not inherit.
  void MarkWarmupTouchedHostPages() noexcept {
    warmup_touched_host_pages_.store(true, std::memory_order_release);
  }

  bool ConsumeWarmupTouchedHostPages() noexcept {
    return warmup_touched_host_pages_.exchange(false, std::memory_order_acq_rel);
  }

  struct PeerDeviceProbeInfo {
    int device_id{-1};
    int compute_major{8};
    uint64_t usable_free_bytes{0};
    uint64_t total_vram_bytes{0};
    int sm_count{1};
    int clock_khz{1000000};
    bool mock_only{false};
  };

  void SetPeerTopologyForTesting(std::vector<PeerDeviceProbeInfo> peers) {
    std::lock_guard<std::mutex> lock(mutex_);
    mock_peer_topology_ = std::move(peers);
    has_mock_peer_topology_ = true;
  }

  int NumPeerDevices() const noexcept { return static_cast<int>(peer_runtimes_.size()); }
  int PeerDeviceId(int peer_idx = 0) const noexcept {
    return (peer_idx >= 0 && static_cast<size_t>(peer_idx) < peer_runtimes_.size())
               ? peer_runtimes_[static_cast<size_t>(peer_idx)].device_id
               : -1;
  }
  cudaStream_t PeerDecodeStream(int peer_idx = 0) const noexcept {
    return (peer_idx >= 0 && static_cast<size_t>(peer_idx) < peer_runtimes_.size())
               ? peer_runtimes_[static_cast<size_t>(peer_idx)].decode_stream
               : nullptr;
  }

  void RecordCapturedPeerDecodeNode(onnxruntime::moe_offload::IMoeOffloadNode* node, int num_rows) {
    if (!node || num_rows <= 0 || !node->HasPeerDecode()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    pending_captured_peer_nodes_.emplace_back(node, num_rows);
  }

  common::Status LaunchEagerPeerDecodeNode(onnxruntime::moe_offload::IMoeOffloadNode* node, int num_rows) {
    if (!node || num_rows <= 0 || !node->HasPeerDecode() || peer_runtimes_.empty()) {
      return common::Status::OK();
    }
    int orig_dev = -1;
    const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
    struct RestoreGuard {
      int prev{-1};
      bool active{false};
      ~RestoreGuard() {
        if (active) static_cast<void>(cudaSetDevice(prev));
      }
    } guard{orig_dev, have_orig};

    for (const auto& pr : peer_runtimes_) {
      if (pr.device_id < 0 || pr.decode_stream == nullptr) continue;
      const int local_peer = NodePeerIndexForDevice(node, pr.device_id);
      if (local_peer < 0) continue;
      cudaError_t set_err = cudaSetDevice(pr.device_id);
      if (set_err != cudaSuccess) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer decode cudaSetDevice(", pr.device_id,
                               ") failed: ", cudaGetErrorString(set_err));
      }
      common::Status st = node->RecordPeerDecodeStep(local_peer, pr.decode_stream, num_rows, peer_cancel_flag_);
      if (!st.IsOK()) return st;
      cudaError_t q_err = cudaStreamQuery(pr.decode_stream);
      if (q_err != cudaSuccess && q_err != cudaErrorNotReady) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer decode eager flush failed: ", cudaGetErrorString(q_err));
      }
      peer_decode_active_this_run_.store(true, std::memory_order_release);
    }
    return common::Status::OK();
  }

  class ScopedGraphReplay {
   public:
    ScopedGraphReplay() = default;
    ScopedGraphReplay(QMoESessionController* ctrl, cudaStream_t stream) noexcept
        : ctrl_(ctrl), stream_(stream) {}
    ScopedGraphReplay(const ScopedGraphReplay&) = delete;
    ScopedGraphReplay& operator=(const ScopedGraphReplay&) = delete;
    ScopedGraphReplay(ScopedGraphReplay&& other) noexcept
        : ctrl_(other.ctrl_), stream_(other.stream_), active_(other.active_) {
      other.active_ = false;
    }
    ~ScopedGraphReplay() { Cancel(); }

    void Arm() noexcept { active_ = (ctrl_ != nullptr); }

    common::Status Finish(bool sync_stream) {
      if (!active_ || ctrl_ == nullptr) return common::Status::OK();
      active_ = false;
      return ctrl_->OnAfterGraphReplay(stream_, sync_stream);
    }

    void Cancel() noexcept {
      if (!active_ || ctrl_ == nullptr) return;
      active_ = false;
      ctrl_->CancelPeerDecodeAndDrain();
      static_cast<void>(ctrl_->OnAfterGraphReplay(/*stream=*/nullptr, /*sync_stream=*/false));
    }

   private:
    QMoESessionController* ctrl_{nullptr};
    cudaStream_t stream_{nullptr};
    bool active_{false};
  };

  void CancelPeerDecodeAndDrain() noexcept {
    if (!peer_decode_active_this_run_.exchange(false, std::memory_order_acq_rel) || peer_runtimes_.empty()) {
      return;
    }
    SetPeerCancel(true);
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (const auto& pr : peer_runtimes_) {
      if (pr.device_id < 0 || pr.decode_stream == nullptr) continue;
      static_cast<void>(cudaSetDevice(pr.device_id));
      static_cast<void>(cudaStreamSynchronize(pr.decode_stream));
    }
    if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
    SetPeerCancel(false);
  }

  common::Status OnBeforeGraphReplay(cudaStream_t stream, int graph_annotation_id = 0, bool just_captured = false) {
    std::vector<GraphReplayNodeHook> hooks;
    std::vector<std::pair<onnxruntime::moe_offload::IMoeOffloadNode*, int>> captured_seq;
    bool have_captured_seq = false;
    const auto seq_key = std::make_pair(std::this_thread::get_id(), graph_annotation_id);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!run_in_flight_) {
        state_cv_.wait(lock, [this]() {
          return !reclaim_in_progress_ || shutting_down_.load(std::memory_order_acquire);
        });
      }
      if (shutting_down_.load(std::memory_order_acquire)) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload session controller is shutting down.");
      }
      hooks = graph_replay_hooks_;
      if (just_captured || !pending_captured_peer_nodes_.empty()) {
        peer_seq_by_annotation_id_[seq_key] = pending_captured_peer_nodes_;
        pending_captured_peer_nodes_.clear();
      }
      auto it = peer_seq_by_annotation_id_.find(seq_key);
      if (it != peer_seq_by_annotation_id_.end() && !it->second.empty()) {
        captured_seq = it->second;
        have_captured_seq = true;
      }
      ++graph_replays_in_flight_;
    }
    // OnAfterGraphReplay releases the replay count only when this returns OK; every failure path rolls back
    // already-executed hooks and drains any submitted peer decode work before dropping the replay count.
    bool replay_started = false;
    size_t ran_hooks = 0;
    auto release_on_failure = [this, stream, &hooks, &ran_hooks, &replay_started](bool* active) noexcept {
      if (*active && !replay_started) {
        CancelPeerDecodeAndDrain();
        for (size_t i = ran_hooks; i > 0; --i) {
          if (hooks[i - 1].after_replay) {
            try {
              static_cast<void>(hooks[i - 1].after_replay(stream, /*sync_stream=*/false));
            } catch (...) {
            }
          }
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (graph_replays_in_flight_ > 0) --graph_replays_in_flight_;
        state_cv_.notify_all();
      }
    };
    bool hold_replay = true;
    std::unique_ptr<bool, decltype(release_on_failure)> replay_guard(&hold_replay, release_on_failure);
    for (size_t i = 0; i < hooks.size(); ++i) {
      if (hooks[i].before_replay) {
        common::Status st = hooks[i].before_replay(stream);
        if (!st.IsOK()) return st;
        ran_hooks = i + 1;
      }
    }
    if (have_captured_seq && !peer_runtimes_.empty()) {
      int orig_dev = -1;
      const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
      struct RestoreGuard {
        int prev{-1};
        bool active{false};
        ~RestoreGuard() {
          if (active) static_cast<void>(cudaSetDevice(prev));
        }
      } guard{orig_dev, have_orig};

      const uint64_t cur_gen = GraphGeneration();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (peer_graphs_generation_ != cur_gen) {
          DestroyPeerDecodeGraphsLocked();
          peer_graphs_generation_ = cur_gen;
        }
      }

      for (size_t p = 0; p < peer_runtimes_.size(); ++p) {
        auto& pr = peer_runtimes_[p];
        if (pr.device_id < 0 || pr.decode_stream == nullptr) continue;
        cudaError_t set_err = cudaSetDevice(pr.device_id);
        if (set_err != cudaSuccess) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer graph cudaSetDevice(", pr.device_id,
                                 ") failed: ", cudaGetErrorString(set_err));
        }

        cudaGraphExec_t exec_to_launch = nullptr;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          for (const auto& entry : pr.decode_graphs) {
            if (entry.sequence == captured_seq) {
              exec_to_launch = entry.exec;
              break;
            }
          }
        }
        if (exec_to_launch == nullptr) {
          cudaError_t cap_err = cudaStreamBeginCapture(pr.decode_stream, cudaStreamCaptureModeThreadLocal);
          if (cap_err != cudaSuccess) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer cudaStreamBeginCapture failed: ",
                                   cudaGetErrorString(cap_err));
          }
          common::Status rec_st = common::Status::OK();
          for (const auto& [node, nrows] : captured_seq) {
            const int local_peer = NodePeerIndexForDevice(node, pr.device_id);
            if (local_peer >= 0) {
              rec_st = node->RecordPeerDecodeStep(local_peer, pr.decode_stream, nrows, peer_cancel_flag_);
              if (!rec_st.IsOK()) break;
            }
          }
          cudaGraph_t peer_graph = nullptr;
          cudaError_t end_err = cudaStreamEndCapture(pr.decode_stream, &peer_graph);
          if (!rec_st.IsOK()) {
            if (peer_graph) static_cast<void>(cudaGraphDestroy(peer_graph));
            return rec_st;
          }
          if (end_err != cudaSuccess || peer_graph == nullptr) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer cudaStreamEndCapture failed: ",
                                   cudaGetErrorString(end_err));
          }
          cudaError_t inst_err = cudaGraphInstantiate(&exec_to_launch, peer_graph, nullptr, nullptr, 0);
          static_cast<void>(cudaGraphDestroy(peer_graph));
          if (inst_err != cudaSuccess || exec_to_launch == nullptr) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer cudaGraphInstantiate failed: ",
                                   cudaGetErrorString(inst_err));
          }
          std::lock_guard<std::mutex> lock(mutex_);
          pr.decode_graphs.push_back(PeerCapturedGraphEntry{captured_seq, exec_to_launch});
        }
        cudaError_t launch_err = cudaGraphLaunch(exec_to_launch, pr.decode_stream);
        if (launch_err != cudaSuccess) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer cudaGraphLaunch failed: ", cudaGetErrorString(launch_err));
        }
        cudaError_t q_err = cudaStreamQuery(pr.decode_stream);
        if (q_err != cudaSuccess && q_err != cudaErrorNotReady) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer cudaGraphLaunch flush failed: ", cudaGetErrorString(q_err));
        }
        peer_decode_active_this_run_.store(true, std::memory_order_release);
      }
    }
    replay_started = true;
    return common::Status::OK();
  }

  common::Status OnAfterGraphReplay(cudaStream_t stream, bool sync_stream) {
    auto release_replay = [this](bool* active) noexcept {
      if (*active) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (graph_replays_in_flight_ > 0) --graph_replays_in_flight_;
        state_cv_.notify_all();
      }
    };
    bool hold_replay = true;
    std::unique_ptr<bool, decltype(release_replay)> replay_guard(&hold_replay, release_replay);

    std::vector<GraphReplayNodeHook> hooks;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      hooks = graph_replay_hooks_;
    }
    common::Status first_err = common::Status::OK();
    if (stream != nullptr) {
      cudaError_t err = cudaStreamSynchronize(stream);
      if (err != cudaSuccess) {
        first_err = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload graph replay stream sync failed: ", cudaGetErrorString(err));
      }
    }
    for (auto& h : hooks) {
      if (h.after_replay) {
        common::Status st = h.after_replay(stream, sync_stream);
        if (!st.IsOK() && first_err.IsOK()) first_err = st;
      }
    }
    return first_err;
  }

  // Called on every Run by the EP hooks, so it must stay cheap for sessions without offload nodes.
  bool HasOffloadNodes() const noexcept {
    return registered_nodes_.load(std::memory_order_acquire) > 0;
  }

  size_t NumOffloadNodes() const noexcept {
    return std::max(registered_nodes_.load(std::memory_order_acquire),
                    planned_nodes_.load(std::memory_order_acquire));
  }

  bool IsShuttingDown() const noexcept {
    return shutting_down_.load(std::memory_order_acquire);
  }

  common::Status OnRunStart() {
    std::unique_lock<std::mutex> lock(mutex_);
    state_cv_.wait(lock, [this]() {
      return !reclaim_in_progress_ || shutting_down_.load(std::memory_order_acquire);
    });
    if (shutting_down_.load(std::memory_order_acquire)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "QMoEOffload session controller is shutting down.");
    }
    if (registered_nodes_ == 0) {
      return common::Status::OK();
    }
    if (run_in_flight_) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "QMoEOffload does not support concurrent overlapping InferenceSession::Run calls on the same session.");
    }
    run_in_flight_ = true;
    ++current_run_id_;
    active_invocations_.clear();
    pending_captured_peer_nodes_.clear();
    peer_decode_active_this_run_.store(false, std::memory_order_release);
    shared_expert_bridge_.DropAll();
    return common::Status::OK();
  }

  // Applies the QMoE controls carried by the Run()'s config entries (see qmoe_run_controls.h). Call it right after a
  // successful OnRunStart(); lookup(key, value) reports whether the Run supplied `key`. A malformed entry fails the
  // Run, and the caller ends the controller run as it does for any other OnRunStart failure.
  template <typename LookupFn>
  common::Status ApplyRunControls(LookupFn&& lookup) {
    std::string error;
    if (!run_controls_.Apply(std::forward<LookupFn>(lookup), error)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, error);
    }
    uint64_t elastic_target = 0;
    if (run_controls_.ConsumeElasticReclaimTarget(elastic_target)) {
      uint64_t evicted = 0;
      common::Status st = TrySetSessionElasticReclaimBytes(elastic_target, evicted, /*from_run_controls=*/true);
      if (!st.IsOK()) return st;
    }
    return common::Status::OK();
  }

  QMoERunControls& RunControls() noexcept { return run_controls_; }

  // A record stands for one logical execution of a node. A run that captures a CUDA graph registers it while
  // capturing and again when the captured graph is replayed right away, with no OnRunStart in between. Keeping both
  // entries would drain, and commit the observation of, that one execution twice.
  void RegisterInvocation(std::shared_ptr<QMoEInvocationRecord> inv) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (std::find(active_invocations_.begin(), active_invocations_.end(), inv) != active_invocations_.end()) {
      return;
    }
    inv->run_id = current_run_id_;
    inv->invocation_id = ++next_invocation_id_;
    active_invocations_.push_back(std::move(inv));
  }

  common::Status OnRunEnd(bool sync_stream, bool run_succeeded = true) {
    // A deferred MoE merge whose GatedAdd consumer never ran must still be enqueued before the drains below wait on
    // the run; a failed run drops it instead.
    common::Status bridge_status = common::Status::OK();
    if (run_succeeded) {
      if (shared_expert_bridge_.FlushAll() != 0) {
        bridge_status = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Deferred MoE merge/finalize launch failed at run end.");
      }
    } else {
      shared_expert_bridge_.DropAll();
    }
    std::vector<std::shared_ptr<QMoEInvocationRecord>> invocations;
    bool had_offload_nodes = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      had_offload_nodes = (registered_nodes_ > 0);
      if (!had_offload_nodes && !run_in_flight_) {
        return bridge_status;
      }
      invocations = std::move(active_invocations_);
      active_invocations_.clear();
    }

    // Hold run_in_flight_ until all device/CPU completion draining and observation commits finish (F19).
    // The run's controls end with it, on every exit path; a hand-off request only counts for a completed run.
    bool run_completed = false;
    auto release_in_flight = [this, &run_completed](bool* active) noexcept {
      if (*active) {
        run_controls_.EndRun(run_completed);
        std::lock_guard<std::mutex> lock(mutex_);
        run_in_flight_ = false;
        state_cv_.notify_all();
      }
    };
    bool hold_active = true;
    std::unique_ptr<bool, decltype(release_in_flight)> in_flight_guard(&hold_active, release_in_flight);

    common::Status first_error = bridge_status;
    if (had_offload_nodes && !sync_stream) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
      const char* strict_env = std::getenv("ORT_QMOE_REJECT_DISABLE_SYNC");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
      if (strict_env != nullptr && std::string(strict_env) == "1") {
        first_error = ORT_MAKE_STATUS(
            ONNXRUNTIME, INVALID_ARGUMENT,
            "QMoEOffload does not support disable_synchronize_execution_providers=1; required completion sync cannot be skipped.");
      }
    }
    cudaStream_t last_main_stream = nullptr;
    bool sync_last_main = false;
    for (auto& inv : invocations) {
      if (!inv) continue;
      if (inv->has_main_stream) {
        last_main_stream = inv->main_stream;
        sync_last_main = true;
      }
      if (inv->drain_device) {
        common::Status drain_st = inv->drain_device();
        if (!drain_st.IsOK() && first_error.IsOK()) {
          first_error = drain_st;
        }
      }
    }
    if (sync_last_main) {
      cudaError_t err = cudaStreamSynchronize(last_main_stream);
      if (err != cudaSuccess && first_error.IsOK()) {
        first_error = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                      "QMoEOffload compute stream sync failed: ", cudaGetErrorString(err));
      }
    }
    for (auto& inv : invocations) {
      if (!inv) continue;
      if (inv->has_main_stream && inv->main_stream != last_main_stream) {
        cudaError_t err = cudaStreamSynchronize(inv->main_stream);
        if (err != cudaSuccess && first_error.IsOK()) {
          first_error = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                        "QMoEOffload compute stream sync failed: ", cudaGetErrorString(err));
        }
      }
      std::lock_guard<std::mutex> inv_lock(inv->mutex);
      if (inv->failed && first_error.IsOK()) {
        first_error = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                      "QMoEOffload invocation failed on node '", inv->node_name,
                                      "' (layer ", inv->layer_index, "): ", inv->error_message);
      }
    }
    if (peer_decode_active_this_run_.exchange(false, std::memory_order_acq_rel) && !peer_runtimes_.empty()) {
      // The primary streams are drained, so no further doorbell can be posted this run. Release any peer wait
      // kernel still parked on a step the primary never reached (failed replay, aborted node) before syncing.
      SetPeerCancel(true);
      int prev_dev = -1;
      const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      for (const auto& pr : peer_runtimes_) {
        if (pr.device_id < 0 || pr.decode_stream == nullptr) continue;
        static_cast<void>(cudaSetDevice(pr.device_id));
        cudaError_t peer_err = cudaStreamSynchronize(pr.decode_stream);
        if (peer_err != cudaSuccess && first_error.IsOK()) {
          first_error = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                        "Peer GPU decode stream sync failed: ", cudaGetErrorString(peer_err));
        }
      }
      if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
      SetPeerCancel(false);
    }

    // Whole-run observation atomicity (v3 Section 5.1 & 7.1):
    // Commit staged observations only when the overall run and all invocations succeeded.
    // A staged observation is taken out of its record either way, so it is applied at most once and a discarded
    // one cannot leak into a later run that reuses the record.
    const bool commit_observations = run_succeeded && first_error.IsOK();
    for (auto& inv : invocations) {
      if (!inv) continue;
      std::function<void()> commit;
      {
        std::lock_guard<std::mutex> inv_lock(inv->mutex);
        commit = std::move(inv->commit_observation);
        inv->commit_observation = nullptr;
      }
      if (commit_observations && commit) {
        commit();
      }
    }
    run_completed = commit_observations;
    return first_error;
  }

  void Shutdown() noexcept {
    shutting_down_.store(true, std::memory_order_release);
    shared_expert_bridge_.DropAll();
    UnregisterActiveController(this);
    std::vector<std::shared_ptr<QMoEInvocationRecord>> invocations;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      invocations = std::move(active_invocations_);
      active_invocations_.clear();
      run_in_flight_ = false;
      graph_replays_in_flight_ = 0;
      state_cv_.notify_all();
    }
    UnregisterActiveController(this);
    for (auto& inv : invocations) {
      if (inv && inv->drain_device) {
        static_cast<void>(inv->drain_device());
      }
    }
    if (landing_ring_) {
      landing_ring_->Shutdown();
    }
    if (!peer_runtimes_.empty()) {
      SetPeerCancel(true);
      int prev_dev = -1;
      const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      for (auto& pr : peer_runtimes_) {
        if (pr.device_id >= 0 && (pr.decode_stream != nullptr || !pr.decode_graphs.empty())) {
          if (cudaSetDevice(pr.device_id) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            continue;
          }
          if (pr.decode_stream) {
            static_cast<void>(cudaStreamSynchronize(pr.decode_stream));
          }
          for (auto& entry : pr.decode_graphs) {
            if (entry.exec) {
              static_cast<void>(cudaGraphExecDestroy(entry.exec));
              entry.exec = nullptr;
            }
          }
          pr.decode_graphs.clear();
          if (pr.decode_stream) {
            static_cast<void>(cudaStreamDestroy(pr.decode_stream));
            pr.decode_stream = nullptr;
          }
        }
      }
      if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
      std::lock_guard<std::mutex> lock(mutex_);
      peer_runtimes_.clear();
      peer_seq_by_annotation_id_.clear();
      pending_captured_peer_nodes_.clear();
    }
    if (peer_cancel_flag_ != nullptr) {
      static_cast<void>(cudaFreeHost(const_cast<int32_t*>(peer_cancel_flag_)));
      peer_cancel_flag_ = nullptr;
    }
    {
      std::lock_guard<std::mutex> lock(pinned_pool_mutex_);
      pinned_pool_.reset();
    }
  }

  std::shared_ptr<QMoESessionLandingRing> LandingRing() const { return landing_ring_; }
  MoeSharedExpertBridge& SharedExpertBridge() noexcept { return shared_expert_bridge_; }
  const std::shared_ptr<CudaDeviceMemoryBudget>& PinnedBudget() const noexcept { return pinned_budget_; }
  int DeviceId() const noexcept { return device_id_; }

  void InspectSessionElasticState(uint64_t& out_evicted_bytes, bool& out_has_elastic_slab) const noexcept {
    out_evicted_bytes = 0;
    out_has_elastic_slab = false;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto* node : moe_nodes_) {
      if (!node) continue;
      const uint64_t ev = node->CurrentElasticEvictedBytes();
      out_evicted_bytes += ev;
      if (ev > 0 || node->HasElasticSlab()) {
        out_has_elastic_slab = true;
      }
    }
  }

  enum class ElasticReclaimMode { kAbsolute,
                                  kEvictMore,
                                  kRestoreSome,
                                  kRestoreUntilDeviceFree };

  common::Status TrySetSessionElasticReclaimBytes(uint64_t target_reclaim_bytes,
                                                  uint64_t& out_evicted_bytes,
                                                  bool from_run_controls = false,
                                                  bool* out_has_elastic_slab = nullptr,
                                                  ElasticReclaimMode mode = ElasticReclaimMode::kAbsolute,
                                                  uint64_t* out_changed_bytes = nullptr,
                                                  bool* out_retired = nullptr) noexcept {
    out_evicted_bytes = 0;
    if (out_has_elastic_slab) *out_has_elastic_slab = false;
    if (out_changed_bytes) *out_changed_bytes = 0;
    if (out_retired) *out_retired = false;
    try {
      std::vector<onnxruntime::moe_offload::IMoeOffloadNode*> nodes;
      std::unordered_map<const onnxruntime::moe_offload::IMoeOffloadNode*, int32_t> fmt_priorities;
      std::unordered_map<const onnxruntime::moe_offload::IMoeOffloadNode*, uint32_t> visit_counts_map;
      std::unordered_map<const onnxruntime::moe_offload::IMoeOffloadNode*, bool> whole_drain_map;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        if (from_run_controls) {
          state_cv_.wait(lock, [this]() {
            return !reclaim_in_progress_ || shutting_down_.load(std::memory_order_acquire);
          });
        } else {
          state_cv_.wait(lock, [this]() {
            return (!run_in_flight_ && graph_replays_in_flight_ == 0 && !reclaim_in_progress_) ||
                   shutting_down_.load(std::memory_order_acquire);
          });
        }
        if (shutting_down_.load(std::memory_order_acquire)) {
          if (out_retired) *out_retired = true;
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "MoE offload session controller is shutting down.");
        }
        // Copy containers before publishing reclaim_in_progress_ so an allocation failure cannot strand the flag.
        nodes = moe_nodes_;
        fmt_priorities = node_format_priority_;
        visit_counts_map = node_visit_count_;
        whole_drain_map = node_whole_layer_drain_;
        reclaim_in_progress_ = true;
      }

      auto release_reclaim = [this](bool* active) noexcept {
        if (*active) {
          std::lock_guard<std::mutex> lock(mutex_);
          reclaim_in_progress_ = false;
          state_cv_.notify_all();
        }
      };
      bool hold_reclaim = true;
      std::unique_ptr<bool, decltype(release_reclaim)> reclaim_guard(&hold_reclaim, release_reclaim);

      if (nodes.empty()) return common::Status::OK();

      auto sum_evicted = [&]() noexcept -> uint64_t {
        uint64_t total = 0;
        for (auto* node : nodes) {
          if (node) total += node->CurrentElasticEvictedBytes();
        }
        return total;
      };

      bool has_elastic_slab = false;
      for (auto* node : nodes) {
        if (node && (node->HasElasticSlab() || node->CurrentElasticEvictedBytes() > 0)) {
          has_elastic_slab = true;
          break;
        }
      }
      if (out_has_elastic_slab) *out_has_elastic_slab = has_elastic_slab;

      common::Status first_err = common::Status::OK();
      uint64_t current = sum_evicted();
      const uint64_t initial = current;
      if (mode == ElasticReclaimMode::kRestoreSome) {
        for (auto* node : nodes) {
          if (initial - current >= target_reclaim_bytes) break;
          if (!node || node->CurrentElasticEvictedBytes() == 0) continue;
          size_t restored = 0;
          common::Status st = node->TryRestoreElasticBytes(restored);
          current = sum_evicted();
          if (!st.IsOK()) {
            first_err = st;
            break;
          }
        }
        out_evicted_bytes = current;
        if (out_changed_bytes) *out_changed_bytes = initial - current;
        return first_err;
      }
      if (mode == ElasticReclaimMode::kRestoreUntilDeviceFree) {
        uint64_t usable = 0;
        ORT_RETURN_IF_ERROR(QueryUsableDeviceMemoryForReclaim(DeviceId(), usable));
        for (auto* node : nodes) {
          if (usable <= target_reclaim_bytes) break;
          if (!node || node->CurrentElasticEvictedBytes() == 0) continue;
          size_t restored = 0;
          common::Status st = node->TryRestoreElasticBytes(restored);
          current = sum_evicted();
          if (!st.IsOK()) {
            first_err = st;
            break;
          }
          ORT_RETURN_IF_ERROR(QueryUsableDeviceMemoryForReclaim(DeviceId(), usable));
        }
        out_evicted_bytes = current;
        if (out_changed_bytes) *out_changed_bytes = initial - current;
        return first_err;
      }
      if (mode == ElasticReclaimMode::kEvictMore) {
        // Resolve a relative target only after excluding concurrent session run-control reclaim.
        target_reclaim_bytes = current + std::min(target_reclaim_bytes, std::numeric_limits<uint64_t>::max() - current);
      }
      if (target_reclaim_bytes == 0) {
        if (mode == ElasticReclaimMode::kEvictMore) return common::Status::OK();
        for (auto* node : nodes) {
          if (!node) continue;
          size_t restored = 0;
          common::Status st = node->TryRestoreElasticBytes(restored);
          if (!st.IsOK() && first_err.IsOK()) first_err = st;
        }
        out_evicted_bytes = sum_evicted();
        if (first_err.IsOK() && out_evicted_bytes > 0) {
          first_err = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                      "Elastic MoE restoration left ", out_evicted_bytes, " bytes evicted.");
        }
        return first_err;
      }

      if (current > target_reclaim_bytes) {
        for (auto* node : nodes) {
          if (!node || current <= target_reclaim_bytes) break;
          if (node->CurrentElasticEvictedBytes() == 0) continue;
          size_t restored = 0;
          common::Status st = node->TryRestoreElasticBytes(restored);
          if (!st.IsOK() && first_err.IsOK()) first_err = st;
          current = sum_evicted();
        }
      }

      auto uses_whole_layer_drain = [&](const onnxruntime::moe_offload::IMoeOffloadNode* node) -> bool {
        if (!node) return false;
        const auto it = whole_drain_map.find(node);
        if (it != whole_drain_map.end()) return it->second;
        return node->GetSourceDescriptor().op_type == "MoEPacked";
      };

      // First, balance eviction evenly across already-partial QMoE nodes that own an elastic VMM slab so no partial
      // QMoE layer is greedily drained down to 4 experts while another stays at full partial residency, and intact
      // 128/128 pure-GPU slabs are not broken when already-partial layers suffice.
      std::vector<onnxruntime::moe_offload::IMoeOffloadNode*> balanced_nodes;
      balanced_nodes.reserve(nodes.size());
      for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
        if (*it && !uses_whole_layer_drain(*it) && (*it)->HasElasticSlab()) {
          balanced_nodes.push_back(*it);
        }
      }
      while (!balanced_nodes.empty() && current < target_reclaim_bytes) {
        const uint64_t rem = target_reclaim_bytes - current;
        const uint64_t n_bal = static_cast<uint64_t>(balanced_nodes.size());
        const uint64_t fair_share = 1ULL + (rem - 1ULL) / n_bal;
        bool made_progress = false;
        for (auto* node : balanced_nodes) {
          if (current >= target_reclaim_bytes) break;
          const uint64_t slot_step = std::max<uint64_t>(1, node->GetBackendCapabilities().gpu_slot_bytes);
          const uint64_t step_for_node = std::max<uint64_t>(slot_step, fair_share);
          const size_t want = static_cast<size_t>(std::min<uint64_t>(target_reclaim_bytes - current, step_for_node));
          size_t freed = 0;
          common::Status st = node->TryEvictElasticBytes(want, freed);
          if (!st.IsOK() && first_err.IsOK()) first_err = st;
          if (freed > 0) {
            current += freed;
            made_progress = true;
          }
        }
        if (!made_progress) break;
      }

      // Next, drain whole-slab candidates (MoEPacked nodes and initially-fully-resident QMoE slabs) in
      // (visit_count ASC, format_priority ASC, reverse-layer) order so the maximum number of layers remain on
      // zero-doorbell, zero-H2D-streaming pure-GPU fast paths.
      std::vector<onnxruntime::moe_offload::IMoeOffloadNode*> whole_evict_order;
      whole_evict_order.reserve(nodes.size());
      for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
        if (*it && uses_whole_layer_drain(*it)) {
          whole_evict_order.push_back(*it);
        }
      }
      if (!whole_evict_order.empty() && current < target_reclaim_bytes) {
        std::stable_sort(whole_evict_order.begin(), whole_evict_order.end(),
                         [&](const auto* a, const auto* b) {
                           const auto va_it = visit_counts_map.find(a);
                           const auto vb_it = visit_counts_map.find(b);
                           const uint32_t va = (va_it != visit_counts_map.end()) ? va_it->second : 1u;
                           const uint32_t vb = (vb_it != visit_counts_map.end()) ? vb_it->second : 1u;
                           if (va != vb) return va < vb;
                           const auto ita = fmt_priorities.find(a);
                           const auto itb = fmt_priorities.find(b);
                           const int32_t pa = (ita != fmt_priorities.end()) ? ita->second : 0;
                           const int32_t pb = (itb != fmt_priorities.end()) ? itb->second : 0;
                           return pa < pb;
                         });
        for (auto* node : whole_evict_order) {
          if (current >= target_reclaim_bytes) break;
          const size_t want = static_cast<size_t>(target_reclaim_bytes - current);
          size_t freed = 0;
          common::Status st = node->TryEvictElasticBytes(want, freed);
          if (!st.IsOK() && first_err.IsOK()) first_err = st;
          if (freed > 0) {
            current += freed;
          }
        }
      }
      out_evicted_bytes = sum_evicted();
      if (out_changed_bytes) *out_changed_bytes = out_evicted_bytes - initial;
      return first_err;
    } catch (const std::exception& ex) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "TrySetSessionElasticReclaimBytes failed: ", ex.what());
    } catch (...) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "TrySetSessionElasticReclaimBytes failed with unknown exception.");
    }
  }

  uint64_t SetSessionElasticReclaimBytes(uint64_t target_reclaim_bytes) noexcept {
    uint64_t evicted = 0;
    static_cast<void>(TrySetSessionElasticReclaimBytes(target_reclaim_bytes, evicted));
    return evicted;
  }

  static common::Status CheckDeviceId(int device_id) {
    int dev_count = 0;
    if (device_id < 0 || cudaGetDeviceCount(&dev_count) != cudaSuccess || device_id >= dev_count) {
      static_cast<void>(cudaGetLastError());
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "Invalid or unavailable CUDA device_id=", device_id, ".");
    }
    return common::Status::OK();
  }

  // Serializes device-wide elastic VRAM operations (Set/EnsureFree/Restore) so concurrent callers cannot
  // observe stale evicted totals and undo each other's evictions or restorations.
  static std::mutex& DeviceElasticReclaimMutex(int device_id) {
    static std::mutex registry_mutex;
    static std::map<int, std::mutex> device_mutexes;
    std::lock_guard<std::mutex> lock(registry_mutex);
    return device_mutexes.try_emplace(device_id).first->second;
  }

  // The active controllers on a device, kept from being removed for the lifetime of the object.
  struct DeviceControllerLeases {
    explicit DeviceControllerLeases(int device_id) {
      std::lock_guard<std::mutex> reg_lock(ActiveControllersMutex());
      // Pre-reserve so push_back cannot throw after active_reclaims is incremented.
      controllers.reserve(ActiveControllers().size());
      for (auto& entry : ActiveControllers()) {
        if (entry.ctrl && !entry.removing && entry.ctrl->DeviceId() == device_id && !entry.ctrl->IsShuttingDown()) {
          ++entry.active_reclaims;
          controllers.push_back(entry.ctrl);
        }
      }
    }
    ~DeviceControllerLeases() {
      if (controllers.empty()) return;
      std::lock_guard<std::mutex> reg_lock(ActiveControllersMutex());
      for (auto* ctrl : controllers) {
        for (auto& entry : ActiveControllers()) {
          if (entry.ctrl == ctrl && entry.active_reclaims > 0) {
            --entry.active_reclaims;
            break;
          }
        }
      }
      ActiveControllersCv().notify_all();
    }
    ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(DeviceControllerLeases);

    uint64_t EvictedBytes() const noexcept {
      uint64_t total = 0;
      for (const auto* ctrl : controllers) {
        uint64_t evicted = 0;
        bool has_slab = false;
        ctrl->InspectSessionElasticState(evicted, has_slab);
        total += evicted;
      }
      return total;
    }

    std::vector<QMoESessionController*> controllers;
  };

  static common::Status TrySetDeviceElasticReclaimBytesForLeases(
      int device_id,
      const std::vector<QMoESessionController*>& matching,
      uint64_t target_reclaim_bytes,
      uint64_t& out_evicted_bytes) {
    out_evicted_bytes = 0;
    if (matching.empty()) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "No active MoE offload session found on CUDA device ", device_id, ".");
    }

    std::vector<uint64_t> evicted_per_ctrl(matching.size(), 0);
    bool any_has_elastic_slab = false;
    uint64_t total_evicted = 0;
    for (size_t i = 0; i < matching.size(); ++i) {
      bool has_slab = false;
      matching[i]->InspectSessionElasticState(evicted_per_ctrl[i], has_slab);
      total_evicted += evicted_per_ctrl[i];
      if (has_slab) any_has_elastic_slab = true;
    }

    if (target_reclaim_bytes > 0 && !any_has_elastic_slab) {
      out_evicted_bytes = total_evicted;
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "No elastic MoE VMM slab available on CUDA device ", device_id, ".");
    }

    common::Status first_err = common::Status::OK();
    if (target_reclaim_bytes == 0) {
      uint64_t remaining_total = 0;
      for (auto* ctrl : matching) {
        uint64_t rem_ev = 0;
        common::Status st = ctrl->TrySetSessionElasticReclaimBytes(0, rem_ev);
        if (!st.IsOK() && first_err.IsOK()) first_err = st;
        remaining_total += rem_ev;
      }
      out_evicted_bytes = remaining_total;
      return first_err;
    }

    if (total_evicted > target_reclaim_bytes) {
      for (size_t i = 0; i < matching.size() && total_evicted > target_reclaim_bytes; ++i) {
        if (evicted_per_ctrl[i] == 0) continue;
        const uint64_t reduce_by = std::min(evicted_per_ctrl[i], total_evicted - target_reclaim_bytes);
        const uint64_t desired = evicted_per_ctrl[i] - reduce_by;
        uint64_t got = 0;
        common::Status st = matching[i]->TrySetSessionElasticReclaimBytes(desired, got);
        if (!st.IsOK() && first_err.IsOK()) first_err = st;
        total_evicted = total_evicted - evicted_per_ctrl[i] + got;
        evicted_per_ctrl[i] = got;
      }
    }

    const uint64_t share = 1ULL + (target_reclaim_bytes - 1ULL) / static_cast<uint64_t>(matching.size());
    for (size_t i = 0; i < matching.size() && total_evicted < target_reclaim_bytes; ++i) {
      if (evicted_per_ctrl[i] >= share) continue;
      const uint64_t add_want = std::min<uint64_t>(target_reclaim_bytes - total_evicted, share - evicted_per_ctrl[i]);
      if (add_want == 0) continue;
      uint64_t got = 0;
      common::Status st = matching[i]->TrySetSessionElasticReclaimBytes(evicted_per_ctrl[i] + add_want, got);
      if (!st.IsOK() && first_err.IsOK()) first_err = st;
      total_evicted = total_evicted - evicted_per_ctrl[i] + got;
      evicted_per_ctrl[i] = got;
    }
    if (total_evicted < target_reclaim_bytes) {
      for (size_t i = 0; i < matching.size() && total_evicted < target_reclaim_bytes; ++i) {
        const uint64_t extra = target_reclaim_bytes - total_evicted;
        const uint64_t next_target =
            (extra > std::numeric_limits<uint64_t>::max() - evicted_per_ctrl[i])
                ? std::numeric_limits<uint64_t>::max()
                : (evicted_per_ctrl[i] + extra);
        uint64_t got = 0;
        common::Status st = matching[i]->TrySetSessionElasticReclaimBytes(next_target, got);
        if (!st.IsOK() && first_err.IsOK()) first_err = st;
        total_evicted = total_evicted - evicted_per_ctrl[i] + got;
        evicted_per_ctrl[i] = got;
      }
    }

    uint64_t final_total = 0;
    for (auto* ctrl : matching) {
      uint64_t ev = 0;
      bool has_slab = false;
      ctrl->InspectSessionElasticState(ev, has_slab);
      final_total += ev;
    }
    out_evicted_bytes = final_total;
    return first_err;
  }

  static common::Status TrySetDeviceElasticReclaimBytes(int device_id,
                                                        uint64_t target_reclaim_bytes,
                                                        uint64_t& out_evicted_bytes) noexcept {
    out_evicted_bytes = 0;
    try {
      ORT_RETURN_IF_ERROR(CheckDeviceId(device_id));
      std::lock_guard<std::mutex> dev_op_lock(DeviceElasticReclaimMutex(device_id));
      const DeviceControllerLeases leases(device_id);
      return TrySetDeviceElasticReclaimBytesForLeases(device_id, leases.controllers, target_reclaim_bytes,
                                                      out_evicted_bytes);
    } catch (const std::exception& ex) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "TrySetDeviceElasticReclaimBytes failed: ", ex.what());
    } catch (...) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "TrySetDeviceElasticReclaimBytes failed with unknown exception.");
    }
  }

  static uint64_t SetDeviceElasticReclaimBytes(int device_id, uint64_t target_reclaim_bytes) noexcept {
    uint64_t evicted = 0;
    static_cast<void>(TrySetDeviceElasticReclaimBytes(device_id, target_reclaim_bytes, evicted));
    return evicted;
  }

  // Evicts elastic expert slots on `device_id` until `min_free_bytes` of device memory are usable
  // (QueryPlatformUsableDeviceMemory). TrySetDeviceElasticReclaimBytes takes a total to keep evicted instead, which a
  // caller that shares the device with other sessions cannot know. Fails when the experts cannot free enough.
  static common::Status TryEnsureDeviceFreeBytes(int device_id, uint64_t min_free_bytes,
                                                 uint64_t& out_evicted_bytes) noexcept {
    out_evicted_bytes = 0;
    try {
      ORT_RETURN_IF_ERROR(CheckDeviceId(device_id));
      std::lock_guard<std::mutex> dev_op_lock(DeviceElasticReclaimMutex(device_id));
      const DeviceControllerLeases leases(device_id);
      out_evicted_bytes = leases.EvictedBytes();
      uint64_t usable = 0;
      ORT_RETURN_IF_ERROR(QueryUsableDeviceMemoryForReclaim(device_id, usable));
      while (usable < min_free_bytes) {
        bool made_progress = false;
        for (auto* ctrl : leases.controllers) {
          uint64_t evicted = 0;
          uint64_t changed = 0;
          common::Status st = ctrl->TrySetSessionElasticReclaimBytes(
              min_free_bytes - usable, evicted, false, nullptr, ElasticReclaimMode::kEvictMore, &changed);
          out_evicted_bytes = leases.EvictedBytes();
          ORT_RETURN_IF_ERROR(st);
          ORT_RETURN_IF_ERROR(QueryUsableDeviceMemoryForReclaim(device_id, usable));
          if (usable >= min_free_bytes) break;
          made_progress |= changed != 0;
        }
        if (usable >= min_free_bytes) break;
        if (!made_progress) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Only ", usable, " of ", min_free_bytes,
                                 " bytes are usable on CUDA device ", device_id, " after evicting ",
                                 out_evicted_bytes, " bytes of MoE experts.");
        }
      }
      return common::Status::OK();
    } catch (const std::exception& ex) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "TryEnsureDeviceFreeBytes failed: ", ex.what());
    } catch (...) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "TryEnsureDeviceFreeBytes failed with unknown exception.");
    }
  }

  // Brings evicted experts back into the device memory that is usable beyond `keep_free_bytes`. A layer comes back
  // whole, so the last one can take a part of `keep_free_bytes`.
  static common::Status TryRestoreDeviceExperts(int device_id, uint64_t keep_free_bytes,
                                                uint64_t& out_evicted_bytes) noexcept {
    out_evicted_bytes = 0;
    try {
      ORT_RETURN_IF_ERROR(CheckDeviceId(device_id));
      std::lock_guard<std::mutex> dev_op_lock(DeviceElasticReclaimMutex(device_id));
      const DeviceControllerLeases leases(device_id);
      out_evicted_bytes = leases.EvictedBytes();
      if (out_evicted_bytes == 0) return common::Status::OK();
      uint64_t usable = 0;
      ORT_RETURN_IF_ERROR(QueryUsableDeviceMemoryForReclaim(device_id, usable));
      for (auto* ctrl : leases.controllers) {
        if (usable <= keep_free_bytes) break;
        if (ctrl->IsShuttingDown()) continue;
        uint64_t evicted = 0;
        bool retired = false;
        common::Status st = ctrl->TrySetSessionElasticReclaimBytes(
            keep_free_bytes, evicted, false, nullptr, ElasticReclaimMode::kRestoreUntilDeviceFree, nullptr,
            &retired);
        out_evicted_bytes = leases.EvictedBytes();
        if (!st.IsOK() && !retired) return st;
        ORT_RETURN_IF_ERROR(QueryUsableDeviceMemoryForReclaim(device_id, usable));
      }
      return common::Status::OK();
    } catch (const std::exception& ex) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "TryRestoreDeviceExperts failed: ", ex.what());
    } catch (...) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "TryRestoreDeviceExperts failed with unknown exception.");
    }
  }

  // Computes the auto-sized per-device MoE working-buffer pool for full-model (>= 24 layers, >= 15 GiB VRAM) and
  // pipeline-split stages (>= 4 layers, >= 10 GiB VRAM), honoring explicit `device_working_bytes` when set.
  static constexpr uint64_t AutoDeviceWorkingBytesForStage(
      size_t num_layers,
      uint64_t total_vram,
      uint64_t total_full_gpu_bytes,
      uint64_t current_working_bytes,
      bool explicit_working_bytes) noexcept {
    if (explicit_working_bytes) {
      return current_working_bytes;
    }
    const bool qualifies =
        (num_layers >= 24 && total_vram >= (15ULL << 30) && total_full_gpu_bytes >= (8ULL << 30)) ||
        (num_layers >= 4 && total_vram >= (10ULL << 30) && total_full_gpu_bytes >= (2ULL << 30));
    if (!qualifies) {
      return current_working_bytes;
    }
    const uint64_t target_working_bytes = (total_vram >= (15ULL << 30)) ? (560ULL << 20) : (384ULL << 20);
    return current_working_bytes < target_working_bytes ? target_working_bytes : current_working_bytes;
  }
  uint64_t CurrentRunId() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_run_id_;
  }

  std::shared_ptr<BoundedPinnedPool> GetOrCreatePinnedPool(size_t limit) {
    std::lock_guard<std::mutex> lock(pinned_pool_mutex_);
    if (!pinned_pool_) {
      auto sess_pinned = pinned_budget_;
      auto block_sizes = std::make_shared<std::pair<std::mutex, std::unordered_map<void*, size_t>>>();
      pinned_pool_ = std::make_shared<BoundedPinnedPool>(
          limit,
          [sess_pinned, block_sizes](size_t size) -> void* {
            auto host_ledger = GetCudaHostPinnedMemoryBudget();
            CudaDeviceMemoryBudget::Reservation sess_res;
            CudaDeviceMemoryBudget::Reservation host_res;
            try {
              if (sess_pinned) sess_res = sess_pinned->Reserve(size);
              if (host_ledger) host_res = host_ledger->ReserveAllocated(size);
            } catch (...) {
              return nullptr;
            }
            void* pointer = nullptr;
            if (cudaHostAlloc(&pointer, size, cudaHostAllocPortable) != cudaSuccess || !pointer) {
              static_cast<void>(cudaGetLastError());
              return nullptr;
            }
            {
              std::lock_guard<std::mutex> blk_lock(block_sizes->first);
              block_sizes->second[pointer] = size;
            }
            if (sess_res.Active()) sess_res.Commit();
            if (host_res.Active()) host_res.Commit();
            return pointer;
          },
          [sess_pinned, block_sizes](void* pointer) {
            if (!pointer) return;
            size_t size = 0;
            {
              std::lock_guard<std::mutex> blk_lock(block_sizes->first);
              auto it = block_sizes->second.find(pointer);
              if (it != block_sizes->second.end()) {
                size = it->second;
                block_sizes->second.erase(it);
              }
            }
            auto host_ledger = GetCudaHostPinnedMemoryBudget();
            if (sess_pinned && size > 0) sess_pinned->BeginFree(size);
            if (host_ledger && size > 0) host_ledger->BeginFreeAllocated(size);
            const bool ok = (cudaFreeHost(pointer) == cudaSuccess);
            if (host_ledger && size > 0) host_ledger->FinishFreeAllocated(size, ok);
            if (sess_pinned && size > 0) sess_pinned->FinishFree(size, ok);
          });
    }
    return pinned_pool_;
  }

  void SetBudgetAccount(std::shared_ptr<SessionBudgetAccount> account) {
    std::lock_guard<std::mutex> lock(mutex_);
    budget_account_ = std::move(account);
    if (landing_ring_) {
      landing_ring_->budget_account = budget_account_;
    }
  }

  std::shared_ptr<SessionBudgetAccount> BudgetAccount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return budget_account_;
  }

  void SetModelPath(std::filesystem::path model_path) {
    std::lock_guard<std::mutex> lock(mutex_);
    model_path_ = std::move(model_path);
  }

  void SetKvHotCacheStreaming(bool enabled) noexcept {
    kv_hot_cache_streaming_.store(enabled, std::memory_order_relaxed);
  }

  void SetStreamedHostKvBytes(uint64_t bytes) noexcept {
    streamed_host_kv_bytes_.store(bytes, std::memory_order_relaxed);
  }

  uint64_t StreamedHostKvBytes() const noexcept {
    return streamed_host_kv_bytes_.load(std::memory_order_relaxed);
  }

  std::filesystem::path GetModelPath() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return model_path_;
  }

  void RegisterMoeOffloadNode(onnxruntime::moe_offload::IMoeOffloadNode* node,
                              const onnxruntime::moe_offload::MoeOffloadSessionPolicy& policy,
                              int32_t& inout_layer_index) {
    if (!node) return;
    if (policy.mode_inferred_from_moe_packed_only &&
        node->GetSourceDescriptor().op_type != "MoEPacked") {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!policy_initialized_) {
      policy_ = policy;
      if (policy_.source_root.empty() && !model_path_.empty()) {
        std::error_code ec;
        policy_.source_root = std::filesystem::is_directory(model_path_, ec)
                                  ? model_path_
                                  : model_path_.parent_path();
      }
      if (!policy_.popularity_file.empty() && policy_.popularity_file.is_relative() &&
          !policy_.source_root.empty()) {
        policy_.popularity_file = policy_.source_root / policy_.popularity_file;
      }
      if (!policy_.budget_group.empty() && budget_account_) {
        const size_t acct_limit = budget_account_->GetAccountStats().limit;
        budget_account_->SetBudgetGroup(GetCudaBudgetGroupByName(
            device_id_, policy_.budget_group,
            acct_limit < std::numeric_limits<size_t>::max() ? acct_limit : 0));
      }
      if (pinned_budget_) {
        if (policy_.pinned_bytes_explicit && policy_.pinned_bytes == 0) {
          pinned_budget_->SetZeroLimit();
        } else if (policy_.pinned_bytes > 0) {
          pinned_budget_->SetExactLimit(static_cast<size_t>(policy_.pinned_bytes));
        }
      }
      policy_initialized_ = true;
    }
    // Preserve parsed non-negative layer IDs at registration time; PlanAndAdmitSession reserves all parsed IDs
    // across the full graph before assigning synthetic visit IDs so early duplicates never steal later layers' IDs.
    (void)inout_layer_index;
    for (auto* existing : moe_nodes_) {
      if (existing == node) return;
    }
    moe_nodes_.push_back(node);
  }

  void SetNodeFormatPriority(const onnxruntime::moe_offload::IMoeOffloadNode* node, int32_t format_priority) {
    if (!node) return;
    std::lock_guard<std::mutex> lock(mutex_);
    node_format_priority_[node] = format_priority;
  }

  void UnregisterMoeOffloadNode(onnxruntime::moe_offload::IMoeOffloadNode* node) {
    std::unique_lock<std::mutex> lock(mutex_);
    state_cv_.wait(lock, [this]() { return !reclaim_in_progress_; });
    node_format_priority_.erase(node);
    node_visit_count_.erase(node);
    node_whole_layer_drain_.erase(node);
    moe_nodes_.erase(std::remove(moe_nodes_.begin(), moe_nodes_.end(), node), moe_nodes_.end());
    pending_captured_peer_nodes_.clear();
    peer_seq_by_annotation_id_.clear();
  }

  static common::Status QueryUsableDeviceMemoryForReclaim(int device_id, uint64_t& usable) {
    uint64_t total = 0;
    QueryPlatformUsableDeviceMemory(device_id, &usable, &total);
    ORT_RETURN_IF_NOT(total != 0, "Failed to query usable memory on CUDA device ", device_id, ".");
    return common::Status::OK();
  }

  static void QueryPlatformUsableDeviceMemory(int device_id,
                                              uint64_t* out_usable_free_bytes,
                                              uint64_t* out_total_bytes = nullptr,
                                              uint64_t* out_non_local_usage_bytes = nullptr) noexcept {
    if (out_usable_free_bytes) *out_usable_free_bytes = 0;
    if (out_total_bytes) *out_total_bytes = 0;
    if (out_non_local_usage_bytes) *out_non_local_usage_bytes = 0;

    int prev_dev = 0;
    const bool have_prev = cudaGetDevice(&prev_dev) == cudaSuccess;
    const bool restore_dev = have_prev && prev_dev != device_id;
    if ((!have_prev || restore_dev) && cudaSetDevice(device_id) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return;
    }
    size_t cuda_free = 0;
    size_t cuda_total = 0;
    if (cudaMemGetInfo(&cuda_free, &cuda_total) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
      return;
    }

    uint64_t usable_free = static_cast<uint64_t>(cuda_free);
#if defined(_WIN32)
    cudaDeviceProp prop{};
    const uint64_t wddm_os_reserve =
        std::max<uint64_t>(1280ULL << 20, static_cast<uint64_t>(cuda_total) * 6 / 100);
    const uint64_t physical_ceiling =
        (static_cast<uint64_t>(cuda_total) > wddm_os_reserve)
            ? (static_cast<uint64_t>(cuda_total) - wddm_os_reserve)
            : 0ULL;
    if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
      Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
      if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) && factory) {
        LUID adapter_luid{};
        std::memcpy(&adapter_luid, prop.luid, sizeof(LUID));
        Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter3;
        if (SUCCEEDED(factory->EnumAdapterByLuid(adapter_luid, IID_PPV_ARGS(&adapter3))) && adapter3) {
          DXGI_QUERY_VIDEO_MEMORY_INFO local_info{};
          DXGI_QUERY_VIDEO_MEMORY_INFO non_local_info{};
          if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info))) {
            const uint64_t dxgi_rem =
                (local_info.Budget > local_info.CurrentUsage)
                    ? (local_info.Budget - local_info.CurrentUsage)
                    : 0ULL;
            const uint64_t phys_rem =
                (physical_ceiling > local_info.CurrentUsage)
                    ? (physical_ceiling - local_info.CurrentUsage)
                    : 0ULL;
            usable_free = std::min({usable_free, dxgi_rem, phys_rem});
          }
          if (out_non_local_usage_bytes &&
              SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &non_local_info))) {
            *out_non_local_usage_bytes = non_local_info.CurrentUsage;
          }
        }
      }
      // DXGI Budget/CurrentUsage and cudaMemGetInfo on WDDM are per-process and blind to dedicated VRAM already
      // held by other processes; query NVML by adapter UUID for true device-wide free physical VRAM. A CUDA ordinal
      // is not an NVML index (CUDA_VISIBLE_DEVICES reorders devices), so without a UUID match NVML is not used.
      struct NvmlMemInfo {
        unsigned long long total;
        unsigned long long free;
        unsigned long long used;
      };
      struct NvmlDynamic {
        using FnInit = int (*)();
        using FnByUuid = int (*)(const char*, void**);
        using FnMem = int (*)(void*, NvmlMemInfo*);
        FnByUuid by_uuid{nullptr};
        FnMem mem{nullptr};
        bool ok{false};
      };
      static const NvmlDynamic nvml = []() {
        NvmlDynamic n{};
        // The display driver installs NVML in System32; never search the application or current directory.
        HMODULE mod = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!mod) return n;
        auto init_fn = reinterpret_cast<NvmlDynamic::FnInit>(GetProcAddress(mod, "nvmlInit_v2"));
        if (!init_fn) init_fn = reinterpret_cast<NvmlDynamic::FnInit>(GetProcAddress(mod, "nvmlInit"));
        n.by_uuid = reinterpret_cast<NvmlDynamic::FnByUuid>(GetProcAddress(mod, "nvmlDeviceGetHandleByUUID"));
        n.mem = reinterpret_cast<NvmlDynamic::FnMem>(GetProcAddress(mod, "nvmlDeviceGetMemoryInfo"));
        n.ok = init_fn && n.by_uuid && n.mem && (init_fn() == 0);
        return n;
      }();
      if (nvml.ok) {
        const auto* u = reinterpret_cast<const uint8_t*>(prop.uuid.bytes);
        char uuid_str[64]{};
        std::snprintf(uuid_str, sizeof(uuid_str),
                      "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                      u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
                      u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
        void* nvml_dev = nullptr;
        NvmlMemInfo m{};
        if (nvml.by_uuid(uuid_str, &nvml_dev) == 0 && nvml_dev != nullptr && nvml.mem(nvml_dev, &m) == 0 &&
            m.total > 0) {
          // m.free already reflects all processes' dedicated VRAM usage; keep 640 MiB OS/WDDM margin.
          const uint64_t nvml_usable = (m.free > (640ULL << 20)) ? (m.free - (640ULL << 20)) : 0ULL;
          usable_free = std::min(usable_free, nvml_usable);
        }
      }
    } else {
      usable_free = (usable_free > wddm_os_reserve) ? (usable_free - wddm_os_reserve) : 0ULL;
    }
#else
    const uint64_t driver_reserve =
        std::max<uint64_t>(512ULL << 20, static_cast<uint64_t>(cuda_total) * 2 / 100);
    usable_free = (usable_free > driver_reserve) ? (usable_free - driver_reserve) : 0ULL;
#endif

    // Also respect the device-wide CudaDeviceMemoryBudget limit if configured. Per-session limits such as
    // session.moe.offload.gpu_device_mem_limit are applied through the session budget account.
    if (auto dev_budget = GetCudaDeviceMemoryBudgetByOrdinal(device_id)) {
      const auto stats = dev_budget->GetStats();
      if (stats.limit < std::numeric_limits<size_t>::max()) {
        const uint64_t cuda_used_now =
            (cuda_total > cuda_free) ? static_cast<uint64_t>(cuda_total - cuda_free) : 0ULL;
        const uint64_t tracked_used = static_cast<uint64_t>(stats.committed + stats.pending);
        const uint64_t effective_used = std::max(cuda_used_now, tracked_used);
        const uint64_t budget_rem =
            (static_cast<uint64_t>(stats.limit) > effective_used)
                ? (static_cast<uint64_t>(stats.limit) - effective_used)
                : 0ULL;
        usable_free = std::min(usable_free, budget_rem);
      }
    }

    if (restore_dev) {
      static_cast<void>(cudaSetDevice(prev_dev));
    }
    if (out_usable_free_bytes) *out_usable_free_bytes = usable_free;
    if (out_total_bytes) *out_total_bytes = static_cast<uint64_t>(cuda_total);
  }

  static size_t GetHostPageSize() noexcept {
#if !defined(_WIN32)
    const long page_sz_raw = sysconf(_SC_PAGESIZE);
    return (page_sz_raw > 0) ? static_cast<size_t>(page_sz_raw) : 4096u;
#else
    return 4096u;
#endif
  }

  static void EvictUploadedHostPages(const onnxruntime::moe_offload::MoeExpertSourceDescriptor& desc,
                                     const std::vector<int32_t>& uploaded_experts) noexcept {
    if (uploaded_experts.empty() || desc.num_experts <= 0) return;
    const size_t page_size = GetHostPageSize();
    std::vector<uint8_t> is_uploaded(static_cast<size_t>(desc.num_experts), 0);
    for (int32_t e : uploaded_experts) {
      if (e >= 0 && e < desc.num_experts) is_uploaded[static_cast<size_t>(e)] = 1;
    }

    for (const auto& opt_bank : desc.banks) {
      if (!opt_bank.has_value()) continue;
      const auto& bank = *opt_bank;
      if (!bank.host_data || bank.bytes_per_expert < page_size) continue;
      const size_t total_bank_bytes =
          (bank.total_bytes > 0) ? bank.total_bytes
                                 : (static_cast<size_t>(desc.num_experts) * bank.bytes_per_expert);
      // Only evict verified read-only regular-file mappings; anonymous/heap memory would be zeroed by MADV_DONTNEED.
#if defined(_WIN32)
      (void)total_bank_bytes;
      MEMORY_BASIC_INFORMATION mbi{};
      const bool reloadable_win_map =
          bank.is_file_mapped ||
          (VirtualQuery(bank.host_data, &mbi, sizeof(mbi)) != 0 &&
           mbi.State == MEM_COMMIT && mbi.Type == MEM_MAPPED);
      if (!reloadable_win_map) {
        continue;
      }
#else
      if (!bank.is_file_mapped &&
          !onnxruntime::moe_offload::IsReloadableFileMapping(bank.host_data, total_bank_bytes)) {
        continue;
      }
#endif
      const uintptr_t base_addr = reinterpret_cast<uintptr_t>(bank.host_data);
      int32_t run_start = -1;
      for (int32_t e = 0; e <= desc.num_experts; ++e) {
        const bool up = (e < desc.num_experts) && (is_uploaded[static_cast<size_t>(e)] != 0);
        if (up && run_start < 0) {
          run_start = e;
        } else if (!up && run_start >= 0) {
          const uintptr_t start_byte = base_addr + static_cast<size_t>(run_start) * bank.bytes_per_expert;
          const uintptr_t end_byte = base_addr + static_cast<size_t>(e) * bank.bytes_per_expert;
          // Align inward to page boundaries so we never evict a page shared with a cold CPU expert!
          const uintptr_t aligned_start = (start_byte + page_size - 1) & ~(page_size - 1);
          const uintptr_t aligned_end = end_byte & ~(page_size - 1);
          if (aligned_end > aligned_start) {
            void* ptr = reinterpret_cast<void*>(aligned_start);
            const size_t len = static_cast<size_t>(aligned_end - aligned_start);
#if defined(_WIN32)
            static_cast<void>(VirtualUnlock(ptr, len));
#else
            static_cast<void>(madvise(ptr, len, MADV_DONTNEED));
#endif
          }
          run_start = -1;
        }
      }
    }
  }

#if defined(__linux__)
  static void PrepareLinuxHostExpertMappings(
      const std::vector<onnxruntime::moe_offload::IMoeOffloadNode*>& nodes) noexcept {
    const char* interleave_env = std::getenv("ORT_QMOE_NUMA_INTERLEAVE");
    const bool interleave = (interleave_env == nullptr || std::strcmp(interleave_env, "0") != 0);
    const char* diag_env = std::getenv("ORT_QMOE_NUMA_DIAGNOSTICS");
    const bool diagnostics = (diag_env != nullptr && std::strcmp(diag_env, "0") != 0);
    const char* migrate_env = std::getenv("ORT_QMOE_NUMA_MIGRATE");
    const bool migrate = (migrate_env == nullptr || std::strcmp(migrate_env, "0") != 0);
    if (!interleave && !diagnostics) return;

    const long page_sz_raw = sysconf(_SC_PAGESIZE);
    const size_t page_size = (page_sz_raw > 0) ? static_cast<size_t>(page_sz_raw) : 4096u;

    constexpr size_t kMaxNodes = 1024;
    constexpr size_t kWordBits = sizeof(unsigned long) * 8;
    std::array<unsigned long, kMaxNodes / kWordBits> allowed{};
    if (syscall(SYS_get_mempolicy, nullptr, allowed.data(), kMaxNodes, nullptr, MPOL_F_MEMS_ALLOWED) != 0) {
      return;
    }
    std::vector<int> numa_nodes;
    for (size_t n = 0; n < kMaxNodes; ++n) {
      if (allowed[n / kWordBits] & (1UL << (n % kWordBits))) {
        numa_nodes.push_back(static_cast<int>(n));
      }
    }
    if (numa_nodes.empty()) return;

    struct VmaEntry {
      uintptr_t start = 0;
      uintptr_t end = 0;
      uint64_t file_offset = 0;
      std::string filename;
    };
    std::vector<VmaEntry> vmas;
    if (std::ifstream maps("/proc/self/maps"); maps) {
      std::string line;
      while (std::getline(maps, line)) {
        std::istringstream iss(line);
        std::string range_str, perms, offset_str, dev, inode;
        if (!(iss >> range_str >> perms >> offset_str >> dev >> inode)) continue;
        std::string path_str;
        std::getline(iss >> std::ws, path_str);
        const auto dash = range_str.find('-');
        if (dash == std::string::npos) continue;
        try {
          VmaEntry v;
          v.start = static_cast<uintptr_t>(std::stoull(range_str.substr(0, dash), nullptr, 16));
          v.end = static_cast<uintptr_t>(std::stoull(range_str.substr(dash + 1), nullptr, 16));
          v.file_offset = std::stoull(offset_str, nullptr, 16);
          if (!path_str.empty()) {
            v.filename = std::filesystem::path(path_str).filename().string();
          }
          vmas.push_back(std::move(v));
        } catch (...) {
        }
      }
    }

    std::vector<std::pair<uintptr_t, uintptr_t>> raw_ranges;
    for (auto* node : nodes) {
      if (!node) continue;
      const auto& desc = node->GetSourceDescriptor();
      for (const auto& opt_bank : desc.banks) {
        if (!opt_bank.has_value()) continue;
        const auto& bank = *opt_bank;
        if (!bank.host_data || bank.total_bytes < (size_t{1} << 20)) continue;
        if (!onnxruntime::moe_offload::IsReloadableFileMapping(bank.host_data, bank.total_bytes)) continue;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(bank.host_data) & ~(page_size - 1);
        const uintptr_t hi =
            (reinterpret_cast<uintptr_t>(bank.host_data) + bank.total_bytes + page_size - 1) & ~(page_size - 1);
        if (hi > lo) raw_ranges.emplace_back(lo, hi);
      }
    }
    if (raw_ranges.empty()) return;
    std::sort(raw_ranges.begin(), raw_ranges.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    for (const auto& iv : raw_ranges) {
      if (merged.empty() || iv.first > merged.back().second) {
        merged.push_back(iv);
      } else {
        merged.back().second = std::max(merged.back().second, iv.second);
      }
    }

    for (const auto& [lo, hi] : merged) {
      const size_t bytes = hi - lo;
      const size_t pages = bytes / page_size;
      uint64_t file_offset = 0;
      std::string fname = "expert_mmap";
      for (const auto& v : vmas) {
        if (lo >= v.start && lo < v.end) {
          file_offset = v.file_offset + static_cast<uint64_t>(lo - v.start);
          if (!v.filename.empty()) fname = v.filename;
          break;
        }
      }

      std::array<unsigned long, kMaxNodes / kWordBits> saved_mask{};
      int saved_mode = 0;
      bool policy_applied = false;
      if (interleave && numa_nodes.size() > 1) {
        if (syscall(SYS_get_mempolicy, &saved_mode, saved_mask.data(), kMaxNodes, nullptr, 0) == 0 &&
            syscall(SYS_set_mempolicy, MPOL_INTERLEAVE, allowed.data(), kMaxNodes) == 0) {
          policy_applied = true;
        }
      }

      const volatile uint8_t* data = reinterpret_cast<const volatile uint8_t*>(lo);
      for (size_t p = 0; p < pages; ++p) {
        static_cast<void>(data[p * page_size]);
      }

      if (policy_applied) {
        const bool empty = std::all_of(saved_mask.begin(), saved_mask.end(), [](unsigned long v) { return v == 0; });
        static_cast<void>(syscall(SYS_set_mempolicy, saved_mode, empty ? nullptr : saved_mask.data(),
                                  empty ? 0 : kMaxNodes));
      }

      if ((interleave && migrate && numa_nodes.size() > 1) || diagnostics) {
        constexpr size_t kBatchPages = 4096;
        std::array<void*, kBatchPages> batch_ptrs{};
        std::array<void*, kBatchPages> move_ptrs{};
        std::array<int, kBatchPages> targets{};
        std::array<int, kBatchPages> status{};
        std::array<int, kBatchPages> move_status{};
        std::vector<size_t> pages_before(numa_nodes.size(), 0);
        std::vector<size_t> pages_after(numa_nodes.size(), 0);
        size_t misplaced_before = 0, misplaced_after = 0, move_attempts = 0, move_failures = 0;
        const uint8_t* base = reinterpret_cast<const uint8_t*>(lo);

        for (size_t first = 0; first < pages; first += kBatchPages) {
          const size_t count = std::min(kBatchPages, pages - first);
          for (size_t i = 0; i < count; ++i) {
            batch_ptrs[i] = const_cast<uint8_t*>(base + (first + i) * page_size);
          }
          if (syscall(SYS_move_pages, 0, count, batch_ptrs.data(), nullptr, status.data(), 0) < 0) break;
          size_t to_move = 0;
          for (size_t i = 0; i < count; ++i) {
            const int target = numa_nodes[(file_offset / page_size + first + i) % numa_nodes.size()];
            auto it = std::find(numa_nodes.begin(), numa_nodes.end(), status[i]);
            if (it != numa_nodes.end()) ++pages_before[static_cast<size_t>(it - numa_nodes.begin())];
            if (status[i] >= 0 && status[i] != target) {
              ++misplaced_before;
              if (interleave && migrate && numa_nodes.size() > 1) {
                move_ptrs[to_move] = batch_ptrs[i];
                targets[to_move++] = target;
              }
            }
          }
          if (to_move > 0) {
            move_attempts += to_move;
            if (syscall(SYS_move_pages, 0, to_move, move_ptrs.data(), targets.data(),
                        move_status.data(), MPOL_MF_MOVE) == 0) {
              for (size_t i = 0; i < to_move; ++i) {
                if (move_status[i] != targets[i]) ++move_failures;
              }
            } else {
              move_failures += to_move;
            }
            if (syscall(SYS_move_pages, 0, count, batch_ptrs.data(), nullptr, status.data(), 0) < 0) break;
          }
          for (size_t i = 0; i < count; ++i) {
            const int target = numa_nodes[(file_offset / page_size + first + i) % numa_nodes.size()];
            auto it = std::find(numa_nodes.begin(), numa_nodes.end(), status[i]);
            if (it != numa_nodes.end()) ++pages_after[static_cast<size_t>(it - numa_nodes.begin())];
            if (status[i] >= 0 && status[i] != target) ++misplaced_after;
          }
        }
        if (diagnostics) {
          std::ostringstream oss;
          oss << "[QMoE NUMA] file=" << fname << " offset=" << file_offset << " bytes=" << bytes
              << " policy_applied=" << (policy_applied ? 1 : 0) << " pages=" << pages;
          for (size_t n = 0; n < numa_nodes.size(); ++n) {
            oss << " N" << numa_nodes[n] << "=" << pages_before[n] << "->" << pages_after[n];
          }
          oss << " misplaced=" << misplaced_before << "->" << misplaced_after
              << " move_attempts=" << move_attempts << " move_failures=" << move_failures;
          std::fprintf(stderr, "%s\n", oss.str().c_str());
        }
      }
    }
  }
#endif

  common::Status PlanAndAdmitSession(SessionPlanReport& report) {
    report = SessionPlanReport{};
    std::vector<onnxruntime::moe_offload::IMoeOffloadNode*> nodes;
    onnxruntime::moe_offload::MoeOffloadSessionPolicy policy;
    std::unordered_map<const onnxruntime::moe_offload::IMoeOffloadNode*, int32_t> fmt_priorities;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (session_plan_finalized_ || moe_nodes_.empty()) {
        return common::Status::OK();
      }
      session_plan_finalized_ = true;
      nodes = moe_nodes_;
      policy = policy_;
      fmt_priorities = node_format_priority_;
    }

    auto rollback_guard = [this](bool* committed) {
      if (!*committed) {
        std::lock_guard<std::mutex> lock(mutex_);
        session_plan_finalized_ = false;
      }
    };
    bool plan_committed = false;
    std::unique_ptr<bool, decltype(rollback_guard)> guard(&plan_committed, rollback_guard);

    const size_t num_layers = nodes.size();
    uint64_t usable_free_vram = 0;
    uint64_t total_vram = 0;
    uint64_t non_local_before = 0;
    QueryPlatformUsableDeviceMemory(device_id_, &usable_free_vram, &total_vram, &non_local_before);
#if defined(_WIN32)
    const uint64_t platform_free_vram = usable_free_vram;
#endif
    if (auto acct = BudgetAccount()) {
      for (const auto& st : {acct->GetAccountStats(), acct->GetGroupStats(), acct->GetPhysicalStats()}) {
        if (st.limit < std::numeric_limits<size_t>::max()) {
          const uint64_t used = static_cast<uint64_t>(st.committed + st.pending);
          const uint64_t rem = (static_cast<uint64_t>(st.limit) > used) ? (static_cast<uint64_t>(st.limit) - used) : 0ULL;
          usable_free_vram = std::min(usable_free_vram, rem);
        }
      }
    }

    // Validate minimum host/device working budgets, check for duplicate layer indices (F09, F14),
    // and detect weight-shared looped layers (e.g. Inkling-2 core layers visited multiple times per pass)
    // so identical constant CPU expert banks share a single physical GPU ResidentSlab instead of duplicating VRAM.
    // Reserve every parsed non-negative layer ID first, then allocate synthetic visit IDs for unnumbered or
    // duplicate-visit nodes from unused IDs so an early duplicate never steals a later layer's parsed ID.
    std::unordered_map<int32_t, size_t> layer_to_idx;
    std::unordered_map<int32_t, bool> reserved_layer_ids;
    for (size_t i = 0; i < num_layers; ++i) {
      const int32_t parsed_id = nodes[i]->GetSourceDescriptor().layer_index;
      if (parsed_id >= 0) reserved_layer_ids[parsed_id] = true;
    }
    std::vector<int32_t> resolved_layer_ids(num_layers, -1);
    int32_t next_synth_id = 0;
    auto alloc_synth_id = [&]() -> int32_t {
      while (reserved_layer_ids.count(next_synth_id) || layer_to_idx.count(next_synth_id)) {
        ++next_synth_id;
      }
      const int32_t chosen = next_synth_id++;
      reserved_layer_ids[chosen] = true;
      return chosen;
    };

    std::vector<int32_t> primary_of(num_layers, -1);
    std::vector<bool> has_followers(num_layers, false);
    auto shares_identical_expert_banks = [](const onnxruntime::moe_offload::MoeExpertSourceDescriptor& a,
                                            const onnxruntime::moe_offload::MoeExpertSourceDescriptor& b) noexcept {
      if (a.op_type != b.op_type || (a.op_type != "QMoE" && a.op_type != "MoEPacked")) return false;
      if (a.quant_type != b.quant_type || a.num_experts != b.num_experts ||
          a.hidden_size != b.hidden_size || a.inter_size != b.inter_size ||
          a.block_size != b.block_size || a.weight_bits != b.weight_bits ||
          a.weights_prepacked != b.weights_prepacked) {
        return false;
      }
      const auto& a_fc1 = a.banks[static_cast<size_t>(onnxruntime::moe_offload::ExpertBankKind::kFc1Weights)];
      const auto& b_fc1 = b.banks[static_cast<size_t>(onnxruntime::moe_offload::ExpertBankKind::kFc1Weights)];
      if (!a_fc1.has_value() || !b_fc1.has_value() || a_fc1->host_data == nullptr || b_fc1->host_data == nullptr) {
        return false;
      }
      for (size_t k = 0; k < a.banks.size(); ++k) {
        if (a.banks[k].has_value() != b.banks[k].has_value()) return false;
        if (a.banks[k].has_value()) {
          if (a.banks[k]->host_data != b.banks[k]->host_data ||
              a.banks[k]->total_bytes != b.banks[k]->total_bytes ||
              a.banks[k]->bytes_per_expert != b.banks[k]->bytes_per_expert ||
              a.banks[k]->elem_type != b.banks[k]->elem_type ||
              a.banks[k]->full_shape != b.banks[k]->full_shape ||
              a.banks[k]->external_file_offset != b.banks[k]->external_file_offset ||
              a.banks[k]->external_file_path != b.banks[k]->external_file_path) {
            return false;
          }
        }
      }
      return true;
    };

    uint64_t total_fixed_table_bytes = 0;
    uint64_t total_dummy_bytes = 0;
    uint64_t total_full_gpu_bytes = 0;
    uint64_t peer_base_bytes = 0;
    for (size_t i = 0; i < num_layers; ++i) {
      auto* node = nodes[i];
      const auto& desc = node->GetSourceDescriptor();
      const auto& caps = node->GetBackendCapabilities();
      for (size_t p = 0; p < i; ++p) {
        if (primary_of[p] < 0 && shares_identical_expert_banks(nodes[p]->GetSourceDescriptor(), desc)) {
          primary_of[i] = static_cast<int32_t>(p);
          has_followers[p] = true;
          break;
        }
      }
      if (desc.layer_index >= 0 && layer_to_idx.find(desc.layer_index) == layer_to_idx.end()) {
        resolved_layer_ids[i] = desc.layer_index;
      } else {
        resolved_layer_ids[i] = alloc_synth_id();
      }
      layer_to_idx.emplace(resolved_layer_ids[i], i);

      const uint64_t min_node_host_work =
          static_cast<uint64_t>(std::max(1, desc.hidden_size + 2 * desc.inter_size)) * sizeof(float) * 4ULL;
      if (policy.host_working_bytes < min_node_host_work) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                               "MoE Offload session admission failed: host_working_bytes (", policy.host_working_bytes,
                               ") is smaller than minimum CPU working buffer (", min_node_host_work,
                               " bytes) for node '", desc.stable_node_id, "'.");
      }
      if (primary_of[i] >= 0) {
        continue;
      }
      // The dummy slot is mandatory for every node whose decode kernel cannot skip negative slots, so it is
      // reserved before any resident capacity is distributed.
      const uint64_t dummy_bytes = caps.decode_kernel_skips_negative_slots ? 0ULL : caps.gpu_slot_bytes;
      total_fixed_table_bytes += caps.gpu_fixed_table_bytes;
      total_dummy_bytes += dummy_bytes;
      total_full_gpu_bytes += caps.gpu_fixed_table_bytes + dummy_bytes +
                              static_cast<uint64_t>(desc.num_experts) * caps.gpu_slot_bytes;
      if (caps.supports_peer_residency) {
        peer_base_bytes += caps.gpu_fixed_table_bytes + dummy_bytes;
      }
    }
    const uint64_t total_base_bytes = total_fixed_table_bytes + total_dummy_bytes;

    // Resolve optional per-node overrides (F14). Byte caps cover the complete node cost: fixed tables, dummy slot,
    // resident slots and spare slots.
    std::vector<int32_t> max_resident_slots_for_node(num_layers);
    std::vector<uint64_t> node_slot_budget_bytes(num_layers, std::numeric_limits<uint64_t>::max());
    for (size_t i = 0; i < num_layers; ++i) {
      max_resident_slots_for_node[i] = nodes[i]->GetSourceDescriptor().num_experts;
    }
    for (const auto& ov : policy.node_overrides) {
      bool matched = false;
      for (size_t i = 0; i < num_layers; ++i) {
        const auto& desc = nodes[i]->GetSourceDescriptor();
        if (!ov.op_type.empty() && desc.op_type != ov.op_type) {
          continue;
        }
        const int32_t eff_id = resolved_layer_ids[i];
        const bool matches_parsed =
            (desc.layer_index >= 0) &&
            (std::to_string(desc.layer_index) == ov.node_name ||
             ("layer." + std::to_string(desc.layer_index)) == ov.node_name);
        if (ov.node_name == "*" ||
            desc.stable_node_id == ov.node_name ||
            std::to_string(eff_id) == ov.node_name ||
            ("layer." + std::to_string(eff_id)) == ov.node_name ||
            matches_parsed) {
          matched = true;
          if (ov.max_resident_slots.has_value()) {
            max_resident_slots_for_node[i] =
                std::clamp<int32_t>(*ov.max_resident_slots, 0, desc.num_experts);
          }
          if (ov.device_expert_bytes.has_value()) {
            const auto& caps = nodes[i]->GetBackendCapabilities();
            const uint64_t base = caps.gpu_fixed_table_bytes +
                                  (caps.decode_kernel_skips_negative_slots ? 0ULL : caps.gpu_slot_bytes);
            // The fixed tables and dummy slot are mandatory, so a cap that cannot hold them is rejected instead of
            // being clamped to zero resident slots (which would silently admit the node at its fixed overhead).
            if (*ov.device_expert_bytes < base) {
              return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                     "MoE Offload session admission failed: node_overrides entry '", ov.node_name,
                                     "' sets device_expert_bytes (", *ov.device_expert_bytes,
                                     ") smaller than the fixed lookup table and dummy slot overhead (", base,
                                     " bytes) of node '", desc.stable_node_id, "'.");
            }
            node_slot_budget_bytes[i] = std::min(node_slot_budget_bytes[i], *ov.device_expert_bytes - base);
          }
        }
      }
      if (!matched && ov.op_type.empty()) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "MoE Offload node_overrides references unknown node '", ov.node_name, "'.");
      }
    }
    for (size_t i = 0; i < num_layers; ++i) {
      if (primary_of[i] >= 0) {
        const size_t p = static_cast<size_t>(primary_of[i]);
        max_resident_slots_for_node[p] = std::min(max_resident_slots_for_node[p], max_resident_slots_for_node[i]);
        node_slot_budget_bytes[p] = std::min(node_slot_budget_bytes[p], node_slot_budget_bytes[i]);
      }
    }

    const bool full_model_auto_budget =
        num_layers >= 24 && total_vram >= (15ULL << 30) && total_full_gpu_bytes >= (8ULL << 30);
    const bool pipeline_stage_auto_budget =
        num_layers >= 4 && total_vram >= (10ULL << 30) && total_full_gpu_bytes >= (2ULL << 30);
    if (full_model_auto_budget || pipeline_stage_auto_budget) {
      uint64_t max_gpu_slot_bytes = 0;
      for (size_t i = 0; i < num_layers; ++i) {
        max_gpu_slot_bytes = std::max<uint64_t>(max_gpu_slot_bytes, nodes[i]->GetBackendCapabilities().gpu_slot_bytes);
      }
      // Ensure auto working/pinned budgets cover at least a 16-expert double-buffered DMA + BF16 dequant wave
      // even for wider-intermediate MoE models (e.g. 4.27 MiB/expert NVFP4 -> ~380 MiB wave + ~200 MiB runner live).
      const uint64_t min_wave_experts = std::clamp<uint64_t>(policy.prefill_wave_experts, 8ULL, 16ULL);
      policy.device_working_bytes = AutoDeviceWorkingBytesForStage(
          num_layers, total_vram, total_full_gpu_bytes,
          policy.device_working_bytes, policy.device_working_bytes_explicit);
      if (full_model_auto_budget) {
        const uint64_t auto_working_target = std::clamp<uint64_t>(
            6ULL * min_wave_experts * max_gpu_slot_bytes + (224ULL << 20), 560ULL << 20, 768ULL << 20);
        if (!policy.device_working_bytes_explicit && policy.device_working_bytes < auto_working_target) {
          policy.device_working_bytes = auto_working_target;
        }
      }
      const bool has_peers = policy.HasPeerDevicesConfigured();
      uint64_t auto_pinned_target = has_peers ? (384ULL << 20) : (192ULL << 20);
      uint64_t max_auto_pinned = has_peers ? (384ULL << 20) : (320ULL << 20);
      bool has_sufficient_ram = true;
#if defined(_WIN32)
      MEMORYSTATUSEX mem_stat{};
      mem_stat.dwLength = sizeof(mem_stat);
      if (GlobalMemoryStatusEx(&mem_stat)) {
        has_sufficient_ram = (mem_stat.ullTotalPhys >= (16ULL << 30));
        if (mem_stat.ullTotalPhys < (48ULL << 30)) {
          auto_pinned_target = has_peers ? (256ULL << 20) : (160ULL << 20);
          max_auto_pinned = has_peers ? (320ULL << 20) : (256ULL << 20);
        }
      }
#endif
      const uint64_t wave_pinned_need = 2ULL * min_wave_experts * max_gpu_slot_bytes + (48ULL << 20);
      auto_pinned_target = std::clamp<uint64_t>(std::max(auto_pinned_target, wave_pinned_need), 160ULL << 20, max_auto_pinned);
      if (has_sufficient_ram && !policy.pinned_bytes_explicit && policy.pinned_bytes < auto_pinned_target) {
        policy.pinned_bytes = auto_pinned_target;
        std::lock_guard<std::mutex> lock(mutex_);
        if (pinned_budget_ && pinned_budget_->GetStats().limit < static_cast<size_t>(policy.pinned_bytes)) {
          pinned_budget_->SetExactLimit(static_cast<size_t>(policy.pinned_bytes));
        }
      }
    }

    uint64_t admitted_gpu_expert_budget = 0;
    if (!policy.device_expert_bytes.is_auto) {
      admitted_gpu_expert_budget = policy.device_expert_bytes.bytes;
#if defined(_WIN32)
      if (num_layers >= 24 && admitted_gpu_expert_budget >= (4ULL << 30) &&
          policy.reserve_device_bytes >= (1ULL << 30)) {
        char strict_buf[8]{};
        const DWORD strict_len = GetEnvironmentVariableA("ORT_QMOE_STRICT_DEVICE_EXPERT_BYTES", strict_buf, sizeof(strict_buf));
        const bool strict_budget = (strict_len > 0 && strict_buf[0] == '1');
        if (!strict_budget) {
          const bool is_moe_packed = !nodes.empty() && nodes[0]->GetSourceDescriptor().op_type == "MoEPacked";
          uint64_t effective_reserve = policy.reserve_device_bytes;
          uint64_t extra_wddm_reserve =
              (total_vram >= (28ULL << 30)) ? (is_moe_packed ? (512ULL << 20) : (1792ULL << 20)) : (1536ULL << 20);
          if (total_vram < (20ULL << 30)) {
            // On 16 GB GPUs (e.g. RTX 5060 Ti), platform_free_vram is queried at OnSessionInitializationEnd after
            // target non-MoE weights and shared weight pools are already allocated in VRAM, so credit the already-
            // allocated non-MoE footprint from policy.reserve_device_bytes while leaving >=500 MiB WDDM headroom.
            const uint64_t deducted_non_moe = is_moe_packed ? (2816ULL << 20) : (1984ULL << 20);
            if (effective_reserve > deducted_non_moe) {
              effective_reserve -= deducted_non_moe;
            }
            extra_wddm_reserve = 0ULL;
          } else if (total_vram < (28ULL << 30) &&
                     (policy.reserve_device_bytes <= (5700ULL << 20) || is_moe_packed ||
                      kv_hot_cache_streaming_.load(std::memory_order_relaxed))) {
            extra_wddm_reserve = 256ULL << 20;
          }
          const uint64_t post_session_reserve =
              effective_reserve + policy.device_working_bytes + extra_wddm_reserve;
          const uint64_t acct_internal_reserve = policy.device_working_bytes + (640ULL << 20);
          const uint64_t acct_cap =
              (usable_free_vram > acct_internal_reserve)
                  ? (usable_free_vram - acct_internal_reserve)
                  : 0ULL;
          if (platform_free_vram > post_session_reserve) {
            uint64_t live_optimal = platform_free_vram - post_session_reserve;
            if (acct_cap > 0) {
              live_optimal = std::min(live_optimal, acct_cap);
            }
            if (admitted_gpu_expert_budget >= total_base_bytes &&
                live_optimal < admitted_gpu_expert_budget) {
              admitted_gpu_expert_budget = std::max(total_base_bytes, live_optimal);
            }
          }
        }
      }
#endif
    } else {
      uint64_t eff_reserve = policy.reserve_device_bytes;
      if (!policy.reserve_device_bytes_explicit && eff_reserve == 0 && num_layers > 1 && !nodes.empty() &&
          nodes[0]->GetSourceDescriptor().op_type == "MoEPacked") {
        eff_reserve = std::min<uint64_t>(usable_free_vram / 4, 2560ULL << 20);
      }
      // Subtract one reserve at a time: both reserves are user-provided and may be as large as UINT64_MAX, so their
      // sum can wrap around and turn an impossible reserve into a tiny one.
      const uint64_t after_reserve = (usable_free_vram > eff_reserve)
                                         ? (usable_free_vram - eff_reserve)
                                         : 0ULL;
      admitted_gpu_expert_budget = (after_reserve > policy.device_working_bytes)
                                       ? (after_reserve - policy.device_working_bytes)
                                       : 0ULL;
    }

    if (admitted_gpu_expert_budget < total_base_bytes) {
      if (policy.mode == onnxruntime::moe_offload::OffloadMode::kRequired &&
          !policy.device_expert_bytes.is_auto && policy.device_expert_bytes.bytes == 0) {
        admitted_gpu_expert_budget = total_base_bytes;
      } else {
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                               "MoE Offload session admission failed: device_expert_bytes (",
                               admitted_gpu_expert_budget, ") is smaller than fixed lookup table and dummy slot overhead (",
                               total_base_bytes, " bytes across ", num_layers, " layers).");
      }
    }

    // Load optional popularity profile (STRP binary format 0x50525453) without hardcoded developer paths (F13, F18).
    std::filesystem::path prof_path = policy.popularity_file;
    if (prof_path.empty() && !policy.source_root.empty()) {
      const auto candidate1 = policy.source_root / "expert-profile.bin";
      std::error_code ec;
      if (std::filesystem::exists(candidate1, ec)) {
        prof_path = candidate1;
      }
    }

    std::vector<std::pair<int32_t, int32_t>> global_ranked_pairs;
    std::vector<std::vector<int32_t>> per_layer_ranked(num_layers);
    bool is_8byte_strp = false;
    if (!prof_path.empty()) {
      std::ifstream pf(prof_path, std::ios::binary);
      uint32_t hdr[6]{};
      bool profile_valid = false;
      if (pf && pf.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
        const uint32_t magic = hdr[0], ver = hdr[1], n_layers = hdr[2], n_exp = hdr[3], n_ranked = hdr[5];
        if (magic == 0x50525453u && ver == 1u && n_layers > 0 && n_exp > 0 && n_ranked <= n_layers * n_exp) {
          std::error_code fsz_ec;
          const auto fsz = std::filesystem::file_size(prof_path, fsz_ec);
          const bool has_8b_bytes = !fsz_ec && fsz >= sizeof(hdr) + static_cast<uint64_t>(n_ranked) * 8ULL;
          std::vector<uint16_t> raw_pairs(static_cast<size_t>(n_ranked) * (has_8b_bytes ? 4 : 2));
          if (pf.read(reinterpret_cast<char*>(raw_pairs.data()),
                      static_cast<std::streamsize>(raw_pairs.size() * sizeof(uint16_t)))) {
            is_8byte_strp = has_8b_bytes;
            if (is_8byte_strp) {
              for (uint32_t i = 0; i < n_ranked; ++i) {
                if (raw_pairs[4 * i + 2] != 0 || raw_pairs[4 * i + 3] != 0) {
                  is_8byte_strp = false;
                  break;
                }
              }
            }
            const size_t stride = is_8byte_strp ? 4 : 2;
            profile_valid = true;
            global_ranked_pairs.reserve(n_ranked);
            for (uint32_t i = 0; i < n_ranked; ++i) {
              global_ranked_pairs.emplace_back(static_cast<int32_t>(raw_pairs[stride * i]),
                                               static_cast<int32_t>(raw_pairs[stride * i + 1]));
            }
          }
        }
      }
      if (!profile_valid && policy.popularity_file_explicit) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "MoE Offload failed to load or validate explicitly requested popularity_file: '",
                               prof_path.string(), "'.");
      }
    }

    bool homogeneous_primary_layers = (num_layers >= 24);
    if (homogeneous_primary_layers) {
      uint64_t ref_slot_bytes = 0;
      int32_t ref_num_experts = 0;
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] >= 0) continue;
        const uint64_t sb = nodes[i]->GetBackendCapabilities().gpu_slot_bytes;
        const int32_t ne = nodes[i]->GetSourceDescriptor().num_experts;
        if (has_followers[i]) {
          homogeneous_primary_layers = false;
          break;
        }
        if (ref_slot_bytes == 0) {
          ref_slot_bytes = sb;
          ref_num_experts = ne;
        } else if (sb != ref_slot_bytes || ne != ref_num_experts) {
          homogeneous_primary_layers = false;
          break;
        }
      }
    }
    const bool use_balanced_per_layer_strp =
        (num_layers >= 24) && (is_8byte_strp || homogeneous_primary_layers);

    std::vector<int32_t> resident_counts(num_layers, 0);
    std::vector<int32_t> spare_counts(num_layers, 0);
    uint64_t remaining_gpu = admitted_gpu_expert_budget - total_base_bytes;
    const bool is_adaptive = (policy.placement == onnxruntime::moe_offload::PlacementPolicy::kAdaptive);

    bool all_unconstrained = true;
    for (size_t i = 0; i < num_layers; ++i) {
      if (primary_of[i] >= 0) continue;
      const auto& desc = nodes[i]->GetSourceDescriptor();
      const uint64_t full_slot_bytes =
          static_cast<uint64_t>(desc.num_experts) * nodes[i]->GetBackendCapabilities().gpu_slot_bytes;
      if (max_resident_slots_for_node[i] < desc.num_experts || node_slot_budget_bytes[i] < full_slot_bytes) {
        all_unconstrained = false;
        break;
      }
    }

    // Spare slots exist only while a QMoE node is adaptively and partially resident
    // (MoEPacked promotes in-place into unpinned resident slots and allocates no spare slots).
    auto spare_slots_for = [&](size_t idx, int32_t resident) -> int32_t {
      const auto& desc = nodes[idx]->GetSourceDescriptor();
      if (desc.op_type == "MoEPacked") return 0;
      return (is_adaptive && resident > 0 && resident < desc.num_experts) ? 2 : 0;
    };
    auto try_set_resident_slots = [&](size_t idx, int32_t target) -> bool {
      if (primary_of[idx] >= 0) return false;
      const auto& desc = nodes[idx]->GetSourceDescriptor();
      const uint64_t slot_cost = nodes[idx]->GetBackendCapabilities().gpu_slot_bytes;
      const int32_t cur = resident_counts[idx];
      if (target <= cur || target > max_resident_slots_for_node[idx] || target > desc.num_experts) return false;
      const int32_t spares = spare_slots_for(idx, target);
      const uint64_t old_slots = static_cast<uint64_t>(cur) + spare_slots_for(idx, cur);
      const uint64_t new_slots = static_cast<uint64_t>(target) + spares;
      if (new_slots * slot_cost > node_slot_budget_bytes[idx]) return false;
      if (new_slots >= old_slots) {
        const uint64_t delta = (new_slots - old_slots) * slot_cost;
        if (remaining_gpu < delta) return false;
        remaining_gpu -= delta;
      } else {
        remaining_gpu += (old_slots - new_slots) * slot_cost;
      }
      resident_counts[idx] = target;
      spare_counts[idx] = spares;
      return true;
    };
    auto try_add_slot = [&](size_t idx) {
      return resident_counts[idx] < max_resident_slots_for_node[idx] &&
             try_set_resident_slots(idx, resident_counts[idx] + 1);
    };

    std::vector<uint32_t> visit_counts(num_layers, 1);
    std::vector<int32_t> format_prios(num_layers, 0);
    bool use_priority_full_pack = false;
    for (size_t i = 0; i < num_layers; ++i) {
      const bool node_is_packed = (nodes[i]->GetSourceDescriptor().op_type == "MoEPacked");
      if (primary_of[i] >= 0) {
        ++visit_counts[static_cast<size_t>(primary_of[i])];
        if (node_is_packed) use_priority_full_pack = true;
      } else {
        auto it = fmt_priorities.find(nodes[i]);
        if (it != fmt_priorities.end() && it->second > 0) {
          format_prios[i] = it->second;
          if (node_is_packed) use_priority_full_pack = true;
        }
      }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] < 0) node_visit_count_[nodes[i]] = visit_counts[i];
      }
    }

    // Check if full GPU residency fits when mode == kAuto and no explicit smaller cap was set.
    if (policy.mode == onnxruntime::moe_offload::OffloadMode::kAuto &&
        all_unconstrained &&
        admitted_gpu_expert_budget >= total_full_gpu_bytes) {
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] >= 0) continue;
        const int32_t ne = nodes[i]->GetSourceDescriptor().num_experts;
        resident_counts[i] = ne;
        spare_counts[i] = 0;
        per_layer_ranked[i].resize(static_cast<size_t>(ne));
        for (int32_t e = 0; e < ne; ++e) per_layer_ranked[i][static_cast<size_t>(e)] = e;
      }
      remaining_gpu = admitted_gpu_expert_budget - total_full_gpu_bytes;
    } else if (!global_ranked_pairs.empty()) {
      // Profile-guided byte-aware water-filling across globally ranked (layer, expert) pairs
      // with a per-layer floor (min_slots_per_layer = 4) before global ranking.
      std::vector<std::vector<uint8_t>> seen(num_layers);
      for (size_t i = 0; i < num_layers; ++i) {
        seen[i].assign(static_cast<size_t>(nodes[i]->GetSourceDescriptor().num_experts), 0);
      }
      for (const auto& [l_id, e_id] : global_ranked_pairs) {
        auto it = layer_to_idx.find(l_id);
        if (it == layer_to_idx.end()) continue;
        const size_t idx = (primary_of[it->second] >= 0) ? static_cast<size_t>(primary_of[it->second]) : it->second;
        const auto& desc = nodes[idx]->GetSourceDescriptor();
        if (e_id < 0 || e_id >= desc.num_experts || seen[idx][static_cast<size_t>(e_id)]) continue;
        seen[idx][static_cast<size_t>(e_id)] = 1;
        per_layer_ranked[idx].push_back(e_id);
      }
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] >= 0) continue;
        const int32_t ne = nodes[i]->GetSourceDescriptor().num_experts;
        for (int32_t e = 0; e < ne; ++e) {
          if (!seen[i][static_cast<size_t>(e)]) per_layer_ranked[i].push_back(e);
        }
      }

      constexpr int32_t kMinFloorSlotsPerLayer = 4;
      std::vector<std::vector<uint8_t>> admitted(num_layers);
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] >= 0) continue;
        const int32_t ne = nodes[i]->GetSourceDescriptor().num_experts;
        admitted[i].assign(static_cast<size_t>(ne), 0);
        const int32_t floor_slots = std::min({kMinFloorSlotsPerLayer, ne, max_resident_slots_for_node[i]});
        for (int32_t s = 0; s < floor_slots && static_cast<size_t>(s) < per_layer_ranked[i].size(); ++s) {
          if (try_add_slot(i)) {
            admitted[i][static_cast<size_t>(per_layer_ranked[i][static_cast<size_t>(s)])] = 1;
          }
        }
      }

      if (!use_balanced_per_layer_strp) {
        for (const auto& [l_id, e_id] : global_ranked_pairs) {
          auto it = layer_to_idx.find(l_id);
          if (it == layer_to_idx.end()) continue;
          const size_t idx = (primary_of[it->second] >= 0) ? static_cast<size_t>(primary_of[it->second]) : it->second;
          const auto& desc = nodes[idx]->GetSourceDescriptor();
          if (e_id < 0 || e_id >= desc.num_experts || admitted[idx][static_cast<size_t>(e_id)]) continue;
          if (try_add_slot(idx)) {
            admitted[idx][static_cast<size_t>(e_id)] = 1;
          }
        }
      }

      // Round-robin over completed per-layer rankings for balanced STRP, or to fill gaps in a partial global profile.
      std::vector<size_t> next_rank_cursor(num_layers, 0);
      bool rem_progress = true;
      while (rem_progress) {
        rem_progress = false;
        for (size_t i = 0; i < num_layers; ++i) {
          if (primary_of[i] >= 0) continue;
          while (next_rank_cursor[i] < per_layer_ranked[i].size() &&
                 admitted[i][static_cast<size_t>(per_layer_ranked[i][next_rank_cursor[i]])]) {
            ++next_rank_cursor[i];
          }
          if (next_rank_cursor[i] >= per_layer_ranked[i].size()) continue;
          const int32_t cand_e = per_layer_ranked[i][next_rank_cursor[i]];
          if (try_add_slot(i)) {
            admitted[i][static_cast<size_t>(cand_e)] = 1;
            ++next_rank_cursor[i];
            rem_progress = true;
          }
        }
        if (!rem_progress && use_balanced_per_layer_strp) {
          // A full layer needs no adaptive spares, so it may fit even when the next partial step does not.
          for (size_t i = 0; i < num_layers; ++i) {
            if (spare_counts[i] > 0 && try_set_resident_slots(i, nodes[i]->GetSourceDescriptor().num_experts)) {
              next_rank_cursor[i] = per_layer_ranked[i].size();
              rem_progress = true;
            }
          }
        }
      }
    } else {
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] >= 0) continue;
        const int32_t ne = nodes[i]->GetSourceDescriptor().num_experts;
        per_layer_ranked[i].resize(static_cast<size_t>(ne));
        for (int32_t e = 0; e < ne; ++e) per_layer_ranked[i][static_cast<size_t>(e)] = e;
      }
      if (use_priority_full_pack) {
        // Pack multi-visit shared layers (e.g. 3x looped core layers) and slower K-quant/IQ4_XS layers to full 128/128
        // GPU residency first so they execute via the zero-doorbell, zero-H2D-streaming LaunchMoEPackedCuda fast path.
        std::vector<size_t> prim_order;
        prim_order.reserve(num_layers);
        for (size_t i = 0; i < num_layers; ++i) {
          if (primary_of[i] < 0) prim_order.push_back(i);
        }
        std::stable_sort(prim_order.begin(), prim_order.end(), [&](size_t a, size_t b) {
          if (visit_counts[a] != visit_counts[b]) return visit_counts[a] > visit_counts[b];
          if (format_prios[a] != format_prios[b]) return format_prios[a] > format_prios[b];
          return a < b;
        });
        for (size_t idx : prim_order) {
          while (try_add_slot(idx)) {
          }
          // When adaptive spares (+2 slots) block the penultimate cur -> cur+1 step even though full num_experts
          // requires 0 spares (same or fewer physical slots than cur + 2), upgrade directly to full residency.
          if (spare_counts[idx] > 0) {
            try_set_resident_slots(idx, nodes[idx]->GetSourceDescriptor().num_experts);
          }
        }
      } else {
        // Uniform proportional water-filling pass across all primary layers.
        bool progress = true;
        while (progress) {
          progress = false;
          for (size_t i = 0; i < num_layers; ++i) {
            if (try_add_slot(i)) progress = true;
          }
        }
      }
    }

    for (size_t i = 0; i < num_layers; ++i) {
      if (primary_of[i] >= 0) {
        const size_t p = static_cast<size_t>(primary_of[i]);
        resident_counts[i] = resident_counts[p];
        spare_counts[i] = spare_counts[p];
        per_layer_ranked[i] = per_layer_ranked[p];
      }
    }

    std::vector<uint8_t> whole_layer_drain(num_layers, 0);
    for (size_t i = 0; i < num_layers; ++i) {
      if (primary_of[i] >= 0) continue;
      const auto& desc = nodes[i]->GetSourceDescriptor();
      if (desc.op_type == "MoEPacked" || resident_counts[i] >= desc.num_experts) {
        whole_layer_drain[i] = 1;
      }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (size_t i = 0; i < num_layers; ++i) {
        node_whole_layer_drain_[nodes[i]] = (primary_of[i] < 0) && (whole_layer_drain[i] != 0);
      }
    }

    // Partition admitted `resident_counts` into Permanent Core `[0, core_counts[i])` and Elastic VMM Tail
    // `[core_counts[i], resident_counts[i])` across unique primary layers when `policy.elastic_reclaim_bytes > 0`.
    // Prefer single-visit outer layers (`!has_followers[idx]`) before multi-visit looped core layers (`has_followers[idx]`)
    // so weight-shared core loop layers stay 100% GPU-resident across all context lengths whenever outer layers suffice.
    std::vector<int32_t> core_counts = resident_counts;
    uint64_t planned_elastic_bytes = 0;
    if (policy.elastic_reclaim_bytes > 0) {
      for (int pass = 0; pass < 2 && planned_elastic_bytes < policy.elastic_reclaim_bytes; ++pass) {
        const bool allow_shared_primaries = (pass == 1);
        auto can_shrink_core = [&](size_t idx) -> bool {
          if (primary_of[idx] >= 0) return false;
          if (!allow_shared_primaries && has_followers[idx]) return false;
          const bool node_is_packed = (nodes[idx]->GetSourceDescriptor().op_type == "MoEPacked");
          const int32_t min_core = node_is_packed ? 0 : std::min<int32_t>(resident_counts[idx], 4);
          return core_counts[idx] > min_core && nodes[idx]->GetBackendCapabilities().gpu_slot_bytes > 0;
        };
        // For already-partially-resident QMoE layers (which have no 128/128 pure-GPU fast path to preserve),
        // shrink balanced across layers (peeling coldest profile-ranked tails first, then reverse round-robin)
        // so no partial QMoE layer is greedily drained down to 4 experts.
        if (!global_ranked_pairs.empty() && !use_balanced_per_layer_strp) {
          for (auto it = global_ranked_pairs.rbegin();
               it != global_ranked_pairs.rend() && planned_elastic_bytes < policy.elastic_reclaim_bytes; ++it) {
            auto lit = layer_to_idx.find(it->first);
            if (lit == layer_to_idx.end()) continue;
            const size_t idx = (primary_of[lit->second] >= 0) ? static_cast<size_t>(primary_of[lit->second]) : lit->second;
            if (whole_layer_drain[idx] || !can_shrink_core(idx)) continue;
            const int32_t tail_rank = core_counts[idx] - 1;
            if (static_cast<size_t>(tail_rank) < per_layer_ranked[idx].size() &&
                per_layer_ranked[idx][static_cast<size_t>(tail_rank)] == it->second) {
              --core_counts[idx];
              planned_elastic_bytes += nodes[idx]->GetBackendCapabilities().gpu_slot_bytes;
            }
          }
        }
        bool partial_qmoe_progress = true;
        while (planned_elastic_bytes < policy.elastic_reclaim_bytes && partial_qmoe_progress) {
          partial_qmoe_progress = false;
          for (size_t rev = 0; rev < num_layers && planned_elastic_bytes < policy.elastic_reclaim_bytes; ++rev) {
            const size_t idx = num_layers - 1 - rev;
            if (whole_layer_drain[idx] || !can_shrink_core(idx)) continue;
            --core_counts[idx];
            planned_elastic_bytes += nodes[idx]->GetBackendCapabilities().gpu_slot_bytes;
            partial_qmoe_progress = true;
          }
        }
        // For MoEPacked slabs and initially-fully-resident QMoE slabs, drain lowest-visit, lowest-format-priority
        // slabs whole (core_counts -> min_core) before breaking additional 128/128 slabs so the maximum number of
        // layers keep pure-GPU fast paths without VMM overhead.
        std::vector<size_t> shrink_order;
        for (size_t rev = 0; rev < num_layers; ++rev) {
          const size_t idx = num_layers - 1 - rev;
          if (whole_layer_drain[idx] && can_shrink_core(idx)) shrink_order.push_back(idx);
        }
        std::stable_sort(shrink_order.begin(), shrink_order.end(), [&](size_t a, size_t b) {
          if (visit_counts[a] != visit_counts[b]) return visit_counts[a] < visit_counts[b];
          const auto ita = fmt_priorities.find(nodes[a]);
          const auto itb = fmt_priorities.find(nodes[b]);
          const int32_t pa = (ita != fmt_priorities.end()) ? ita->second : 0;
          const int32_t pb = (itb != fmt_priorities.end()) ? itb->second : 0;
          return pa < pb;
        });
        for (size_t idx : shrink_order) {
          while (planned_elastic_bytes < policy.elastic_reclaim_bytes && can_shrink_core(idx)) {
            --core_counts[idx];
            planned_elastic_bytes += nodes[idx]->GetBackendCapabilities().gpu_slot_bytes;
          }
        }
      }
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] >= 0) {
          core_counts[i] = core_counts[static_cast<size_t>(primary_of[i])];
        }
      }
    }

    // Optional coordinated multi-peer GPU expert admission (up to 7 peer GPUs = 8 GPUs total, globally disjoint).
    struct AdmittedPeerStage {
      int device_id{-1};
      bool mock_only{false};
      std::vector<int32_t> resident_counts;
      std::vector<std::vector<int32_t>> initial_experts;
    };
    std::vector<AdmittedPeerStage> admitted_peers;
    uint64_t total_admitted_peer_gpu_bytes = 0;
    int64_t total_peer_resident_slots = 0;
    bool any_peer_eligible_partial = false;
    for (size_t i = 0; i < num_layers; ++i) {
      if (primary_of[i] < 0 && nodes[i]->GetBackendCapabilities().supports_peer_residency &&
          resident_counts[i] < nodes[i]->GetSourceDescriptor().num_experts) {
        any_peer_eligible_partial = true;
        break;
      }
    }
    if (policy.HasPeerDevicesConfigured() && any_peer_eligible_partial) {
      std::vector<PeerDeviceProbeInfo> visible_peers;
      int total_dev_count = 0;
      if (has_mock_peer_topology_) {
        visible_peers = mock_peer_topology_;
        for (const auto& mp : visible_peers) {
          total_dev_count = std::max(total_dev_count, mp.device_id + 1);
        }
        total_dev_count = std::max(total_dev_count, device_id_ + 1);
      } else {
        if (cudaGetDeviceCount(&total_dev_count) != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          total_dev_count = 0;
        }
        for (int d = 0; d < total_dev_count; ++d) {
          if (d == device_id_) continue;
          cudaDeviceProp prop{};
          if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            continue;
          }
          uint64_t d_free = 0, d_total = 0;
          QueryPlatformUsableDeviceMemory(d, &d_free, &d_total);
          PeerDeviceProbeInfo info{};
          info.device_id = d;
          info.compute_major = prop.major;
          info.usable_free_bytes = d_free;
          info.total_vram_bytes = d_total;
          info.sm_count = prop.multiProcessorCount;
          info.clock_khz = 1000000;
          info.mock_only = false;
          visible_peers.push_back(info);
        }
      }

      std::vector<PeerDeviceProbeInfo> candidate_peers;
      if (policy.peer_devices_auto) {
        for (const auto& vp : visible_peers) {
          if (vp.device_id != device_id_ && vp.compute_major >= 8 && vp.usable_free_bytes > (768ULL << 20)) {
            candidate_peers.push_back(vp);
          }
        }
        std::sort(candidate_peers.begin(), candidate_peers.end(),
                  [](const PeerDeviceProbeInfo& a, const PeerDeviceProbeInfo& b) {
                    if (a.usable_free_bytes != b.usable_free_bytes) return a.usable_free_bytes > b.usable_free_bytes;
                    const double sa = static_cast<double>(a.sm_count) * static_cast<double>(a.clock_khz);
                    const double sb = static_cast<double>(b.sm_count) * static_cast<double>(b.clock_khz);
                    if (sa != sb) return sa > sb;
                    return a.device_id < b.device_id;
                  });
        if (candidate_peers.size() > onnxruntime::moe_offload::kMaxPeerMoeDevices) {
          candidate_peers.resize(onnxruntime::moe_offload::kMaxPeerMoeDevices);
        }
      } else {
        for (int32_t req_id : policy.peer_device_ids) {
          if (req_id == device_id_) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                   "MoE Offload session.moe.offload.peer_device_ids entry ", req_id,
                                   " must differ from primary session device_id=", device_id_, ".");
          }
          if (req_id < 0 || req_id >= total_dev_count) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                   "MoE Offload session.moe.offload.peer_device_ids entry ", req_id,
                                   " is out of range (visible CUDA devices=", total_dev_count, ").");
          }
          auto it = std::find_if(visible_peers.begin(), visible_peers.end(),
                                 [req_id](const PeerDeviceProbeInfo& p) { return p.device_id == req_id; });
          if (it == visible_peers.end() || it->compute_major < 8) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                   "MoE Offload session.moe.offload.peer_device_ids entry ", req_id,
                                   " requires Compute Capability >= 8.0 (Ampere+).");
          }
          candidate_peers.push_back(*it);
        }
      }

      if (!candidate_peers.empty()) {
        std::vector<std::vector<uint8_t>> occupied(num_layers);
        std::vector<int32_t> occupied_counts(num_layers, 0);
        for (size_t i = 0; i < num_layers; ++i) {
          const int32_t ne = nodes[i]->GetSourceDescriptor().num_experts;
          // Mark ineligible layers as occupied so none of the peer placement passes reserve slots for them.
          const bool skip = primary_of[i] >= 0 || !nodes[i]->GetBackendCapabilities().supports_peer_residency;
          occupied[i].assign(static_cast<size_t>(ne), skip ? 1 : 0);
          if (skip) {
            occupied_counts[i] = ne;
            continue;
          }
          const size_t n0 = std::min<size_t>(static_cast<size_t>(resident_counts[i]), per_layer_ranked[i].size());
          for (size_t r = 0; r < n0; ++r) {
            const int32_t e = per_layer_ranked[i][r];
            if (e >= 0 && e < ne && !occupied[i][static_cast<size_t>(e)]) {
              occupied[i][static_cast<size_t>(e)] = 1;
              ++occupied_counts[i];
            }
          }
        }

        for (const auto& peer_info : candidate_peers) {
          bool still_partial = false;
          for (size_t i = 0; i < num_layers; ++i) {
            if (occupied_counts[i] < nodes[i]->GetSourceDescriptor().num_experts) {
              still_partial = true;
              break;
            }
          }
          if (!still_partial) break;

          const uint64_t peer_usable_free = peer_info.usable_free_bytes;
          const uint64_t peer_total_vram = peer_info.total_vram_bytes;
          const uint64_t peer_working_bytes = (peer_total_vram >= (15ULL << 30)) ? (560ULL << 20) : (384ULL << 20);
          uint64_t peer_budget = 0;
          if (policy.peer_device_expert_bytes.is_auto) {
            const uint64_t after_res =
                (peer_usable_free > policy.peer_reserve_device_bytes)
                    ? (peer_usable_free - policy.peer_reserve_device_bytes)
                    : 0ULL;
            peer_budget = (after_res > peer_working_bytes) ? (after_res - peer_working_bytes) : 0ULL;
          } else {
            peer_budget = policy.peer_device_expert_bytes.bytes;
#if defined(_WIN32)
            char strict_buf[8]{};
            const DWORD strict_len =
                GetEnvironmentVariableA("ORT_QMOE_STRICT_DEVICE_EXPERT_BYTES", strict_buf, sizeof(strict_buf));
            const bool strict_budget = (strict_len > 0 && strict_buf[0] == '1');
            if (!peer_info.mock_only && !strict_budget && peer_usable_free > peer_working_bytes + (128ULL << 20)) {
              peer_budget = std::min(peer_budget, peer_usable_free - peer_working_bytes - (128ULL << 20));
            }
#endif
          }
          if (peer_budget < peer_base_bytes) continue;

          uint64_t rem_peer = peer_budget - peer_base_bytes;
          AdmittedPeerStage stage;
          stage.device_id = peer_info.device_id;
          stage.mock_only = peer_info.mock_only;
          stage.resident_counts.assign(num_layers, 0);
          stage.initial_experts.resize(num_layers);

          auto try_admit_peer_expert = [&](size_t idx, int32_t e_id) -> bool {
            const auto& desc = nodes[idx]->GetSourceDescriptor();
            const uint64_t slot_cost = nodes[idx]->GetBackendCapabilities().gpu_slot_bytes;
            if (e_id < 0 || e_id >= desc.num_experts || occupied[idx][static_cast<size_t>(e_id)]) return false;
            if (occupied_counts[idx] >= desc.num_experts) return false;
            if (rem_peer < slot_cost) return false;
            rem_peer -= slot_cost;
            occupied[idx][static_cast<size_t>(e_id)] = 1;
            ++occupied_counts[idx];
            ++stage.resident_counts[idx];
            stage.initial_experts[idx].push_back(e_id);
            return true;
          };

          // 1) Floor of up to 4 peer slots on each layer that still has cold experts.
          constexpr int32_t kMinPeerFloorSlots = 4;
          std::vector<size_t> peer_cursor(num_layers, 0);
          for (size_t i = 0; i < num_layers; ++i) {
            while (stage.resident_counts[i] < kMinPeerFloorSlots && peer_cursor[i] < per_layer_ranked[i].size()) {
              const int32_t cand = per_layer_ranked[i][peer_cursor[i]++];
              if (!occupied[i][static_cast<size_t>(cand)]) {
                if (!try_admit_peer_expert(i, cand)) break;
              }
            }
          }

          // 2) Follow STRP global popularity ranking across all layers when available.
          if (!global_ranked_pairs.empty() && !use_balanced_per_layer_strp) {
            for (const auto& [l_id, e_id] : global_ranked_pairs) {
              auto it = layer_to_idx.find(l_id);
              if (it == layer_to_idx.end()) continue;
              static_cast<void>(try_admit_peer_expert(it->second, e_id));
            }
          }

          // 3) Round-robin remainder water-filling across per-layer rankings.
          bool peer_progress = true;
          while (peer_progress) {
            peer_progress = false;
            for (size_t i = 0; i < num_layers; ++i) {
              while (peer_cursor[i] < per_layer_ranked[i].size() &&
                     occupied[i][static_cast<size_t>(per_layer_ranked[i][peer_cursor[i]])]) {
                ++peer_cursor[i];
              }
              if (peer_cursor[i] >= per_layer_ranked[i].size()) continue;
              const int32_t cand = per_layer_ranked[i][peer_cursor[i]];
              if (try_admit_peer_expert(i, cand)) {
                ++peer_cursor[i];
                peer_progress = true;
              }
            }
          }

          bool any_stage_admitted = false;
          for (size_t i = 0; i < num_layers; ++i) {
            if (stage.resident_counts[i] > 0) {
              any_stage_admitted = true;
              break;
            }
          }
          if (!any_stage_admitted) continue;

          cudaStream_t created_peer_stream = nullptr;
          if (!stage.mock_only) {
            int prev_dev = -1;
            const bool restore = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != stage.device_id);
            if (restore) {
              cudaError_t set_err = cudaSetDevice(stage.device_id);
              if (set_err != cudaSuccess) {
                return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer admission cudaSetDevice(", stage.device_id,
                                       ") failed: ", cudaGetErrorString(set_err));
              }
            }
            cudaError_t s_err = cudaStreamCreateWithFlags(&created_peer_stream, cudaStreamNonBlocking);
            if (restore) static_cast<void>(cudaSetDevice(prev_dev));
            if (s_err != cudaSuccess) {
              return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer admission cudaStreamCreateWithFlags failed: ",
                                     cudaGetErrorString(s_err));
            }
            if (peer_cancel_flag_ == nullptr) {
              void* cancel_host = nullptr;
              cudaError_t c_err = cudaHostAlloc(&cancel_host, sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable);
              if (c_err != cudaSuccess || cancel_host == nullptr) {
                return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Peer admission cancel-word cudaHostAlloc failed: ",
                                       cudaGetErrorString(c_err));
              }
              *static_cast<volatile int32_t*>(cancel_host) = 0;
              peer_cancel_flag_ = static_cast<volatile int32_t*>(cancel_host);
            }
          }
          PeerRuntimeSlot rt_slot{};
          rt_slot.device_id = stage.device_id;
          rt_slot.decode_stream = created_peer_stream;
          peer_runtimes_.push_back(std::move(rt_slot));
          admitted_peers.push_back(std::move(stage));
        }
      }
    }

    // Host expert cache budget distribution across unique primary layers with cold experts (F07, F10).
    uint64_t total_cold_bytes = 0;
    uint64_t total_full_cpu_bytes = 0;
    uint64_t min_bounded_host_bytes = 0;
    size_t partial_layers = 0;
    // Smallest bounded host cache (in expert slots) each partially offloaded layer's backend can operate with.
    std::vector<int32_t> min_host_cache_slots_for_node(num_layers, 0);
    for (size_t i = 0; i < num_layers; ++i) {
      if (primary_of[i] >= 0) continue;
      const auto& desc = nodes[i]->GetSourceDescriptor();
      const auto& caps = nodes[i]->GetBackendCapabilities();
      total_full_cpu_bytes += static_cast<uint64_t>(desc.num_experts) * caps.cpu_slot_bytes;
      const int32_t min_res_i = std::min(resident_counts[i], core_counts[i]);
      if (min_res_i < desc.num_experts) {
        ++partial_layers;
        const int32_t cold_experts = desc.num_experts - min_res_i;
        total_cold_bytes += static_cast<uint64_t>(cold_experts) * caps.cpu_slot_bytes;
        min_host_cache_slots_for_node[i] = static_cast<int32_t>(
            std::min<uint64_t>(std::max<uint64_t>(caps.min_host_cache_slots, 1ULL),
                               static_cast<uint64_t>(cold_experts)));
        min_bounded_host_bytes += static_cast<uint64_t>(min_host_cache_slots_for_node[i]) * caps.cpu_slot_bytes;
      }
    }

#if defined(_WIN32)
    char allow_unbounded_host_cache[2]{};
    const bool allow_unbounded =
        GetEnvironmentVariableA("ORT_QMOE_ALLOW_UNBOUNDED_HOST_CACHE", allow_unbounded_host_cache,
                                sizeof(allow_unbounded_host_cache)) == 1 &&
        allow_unbounded_host_cache[0] == '1';
    if (partial_layers > 0 && !policy.host_expert_bytes.is_auto &&
        policy.allow_file_backing && policy.host_expert_bytes.bytes < total_cold_bytes && allow_unbounded) {
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] >= 0) continue;
        const auto& desc = nodes[i]->GetSourceDescriptor();
        const auto& caps = nodes[i]->GetBackendCapabilities();
        if (std::min(resident_counts[i], core_counts[i]) < desc.num_experts &&
            caps.cpu_slot_bytes > 0 && !caps.supports_file_backed_bounded_host_cache) {
          report.host_budget_warning =
              "Ignoring session.moe.offload.host_expert_bytes on Windows: node '" +
              desc.stable_node_id +
              "' does not support a bounded file-backed host cache. Host expert memory is uncapped; "
              "Linux continues to enforce this budget.";
          policy.host_expert_bytes.is_auto = true;
          break;
        }
      }
    }
#endif
    if (partial_layers > 0 && !policy.host_expert_bytes.is_auto) {
      if (!policy.allow_file_backing && policy.host_expert_bytes.bytes < total_cold_bytes) {
        return ORT_MAKE_STATUS(
            ONNXRUNTIME, FAIL,
            "MoE Offload session admission failed: host_expert_bytes (", policy.host_expert_bytes.bytes,
            ") is smaller than cold expert complement (", total_cold_bytes,
            " bytes) while allow_file_backing=0.");
      }
      if (policy.allow_file_backing && policy.host_expert_bytes.bytes < total_cold_bytes) {
        // A byte cap below the cold expert complement can only be honored by a bounded file-backed host cache.
        for (size_t i = 0; i < num_layers; ++i) {
          if (primary_of[i] >= 0) continue;
          const auto& desc = nodes[i]->GetSourceDescriptor();
          const auto& caps = nodes[i]->GetBackendCapabilities();
          const int32_t min_res_i = std::min(resident_counts[i], core_counts[i]);
          if (min_res_i < desc.num_experts && caps.cpu_slot_bytes > 0 &&
              !caps.supports_file_backed_bounded_host_cache) {
            return ORT_MAKE_STATUS(
                ONNXRUNTIME, FAIL,
                "MoE Offload session admission failed: host_expert_bytes (", policy.host_expert_bytes.bytes,
                ") is smaller than cold expert complement (", total_cold_bytes,
                " bytes) and requires a file-backed bounded host cache, which node '", desc.stable_node_id,
                "' does not support.");
          }
        }
        if (policy.host_expert_bytes.bytes < min_bounded_host_bytes) {
          return ORT_MAKE_STATUS(
              ONNXRUNTIME, FAIL,
              "MoE Offload session admission failed: host_expert_bytes (", policy.host_expert_bytes.bytes,
              ") is smaller than minimum bounded host cache capacity (", min_bounded_host_bytes,
              " bytes across ", partial_layers, " partially offloaded layers).");
        }
      }
    }

    bool use_bounded_file_cache =
        partial_layers > 0 &&
        !policy.host_expert_bytes.is_auto &&
        policy.host_expert_bytes.bytes < total_cold_bytes &&
        policy.allow_file_backing;
    bool bounded_cache_replaced_by_mapping = false;
#if defined(_WIN32)
    // A private bounded cache that takes more than half of physical RAM can neither be pinned (page-locking it starves
    // the other pinned allocations of the process) nor kept resident pageable (it is written to the page file). On such a
    // host the experts are read through the direct file mapping instead, which commits no private memory and whose pages
    // the memory manager can drop at any time. ORT_QMOE_FORCE_BOUNDED_HOST_CACHE=1 keeps the bounded cache.
    if (use_bounded_file_cache) {
      MEMORYSTATUSEX ram_stat{};
      ram_stat.dwLength = sizeof(ram_stat);
      char force_buf[8]{};
      const DWORD force_len = GetEnvironmentVariableA("ORT_QMOE_FORCE_BOUNDED_HOST_CACHE", force_buf, sizeof(force_buf));
      const bool force_bounded = (force_len > 0 && force_len < sizeof(force_buf) && force_buf[0] == '1');
      if (!force_bounded && GlobalMemoryStatusEx(&ram_stat) &&
          policy.host_expert_bytes.bytes > ram_stat.ullTotalPhys / 2) {
        use_bounded_file_cache = false;
        bounded_cache_replaced_by_mapping = true;
      }
    }
#endif

    std::vector<int32_t> host_cache_counts(num_layers, 0);
    if (use_bounded_file_cache && partial_layers > 0) {
      uint64_t effective_host_budget = std::min(policy.host_expert_bytes.bytes, total_cold_bytes);
#if defined(_WIN32)
      char force_buf[8]{};
      const DWORD force_len =
          GetEnvironmentVariableA("ORT_QMOE_FORCE_BOUNDED_HOST_CACHE", force_buf, sizeof(force_buf));
      const bool force_bounded = (force_len > 0 && force_buf[0] == '1');
      MEMORYSTATUSEX mem_stat{};
      mem_stat.dwLength = sizeof(mem_stat);
      if (GlobalMemoryStatusEx(&mem_stat)) {
        const uint64_t win_ram_cap = force_bounded ? mem_stat.ullTotalPhys : (mem_stat.ullTotalPhys / 2);
        if (win_ram_cap < effective_host_budget) {
          effective_host_budget = std::clamp(win_ram_cap, min_bounded_host_bytes, effective_host_budget);
        }
      }
#endif
      uint64_t rem_host = effective_host_budget;
      // 1) Reserve each partial layer's required minimum number of bounded host cache slots first (F07). Admission
      // above guarantees that these minimums fit in the host budget.
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] >= 0) continue;
        const auto& desc = nodes[i]->GetSourceDescriptor();
        const auto& caps = nodes[i]->GetBackendCapabilities();
        const int32_t min_res_i = std::min(resident_counts[i], core_counts[i]);
        const int32_t max_cold = desc.num_experts - min_res_i;
        if (max_cold <= 0 || caps.cpu_slot_bytes == 0) continue;
        host_cache_counts[i] = min_host_cache_slots_for_node[i];
        rem_host -= static_cast<uint64_t>(host_cache_counts[i]) * caps.cpu_slot_bytes;
      }
      // 2) Fast uniform base pass + water-filling remainder pass across layers with cold capacity.
      for (size_t i = 0; i < num_layers; ++i) {
        if (primary_of[i] >= 0) continue;
        const auto& desc = nodes[i]->GetSourceDescriptor();
        const auto& caps = nodes[i]->GetBackendCapabilities();
        const int32_t min_res_i = std::min(resident_counts[i], core_counts[i]);
        const int32_t max_cold = desc.num_experts - min_res_i;
        if (max_cold <= host_cache_counts[i] || caps.cpu_slot_bytes == 0) continue;
        const uint64_t base_share = effective_host_budget / partial_layers;
        const int32_t target_slots = static_cast<int32_t>(
            std::clamp<uint64_t>(base_share / caps.cpu_slot_bytes, 1ULL, static_cast<uint64_t>(max_cold)));
        const int32_t extra_slots = std::max<int32_t>(0, target_slots - host_cache_counts[i]);
        const uint64_t cost = static_cast<uint64_t>(extra_slots) * caps.cpu_slot_bytes;
        if (extra_slots > 0 && rem_host >= cost) {
          host_cache_counts[i] += extra_slots;
          rem_host -= cost;
        }
      }
      bool host_progress = true;
      while (host_progress) {
        host_progress = false;
        for (size_t i = 0; i < num_layers; ++i) {
          if (primary_of[i] >= 0) continue;
          const auto& desc = nodes[i]->GetSourceDescriptor();
          const auto& caps = nodes[i]->GetBackendCapabilities();
          const int32_t min_res_i = std::min(resident_counts[i], core_counts[i]);
          const int32_t max_cold = desc.num_experts - min_res_i;
          if (host_cache_counts[i] >= max_cold || caps.cpu_slot_bytes == 0) continue;
          if (rem_host >= caps.cpu_slot_bytes) {
            ++host_cache_counts[i];
            rem_host -= caps.cpu_slot_bytes;
            host_progress = true;
          }
        }
      }
    }

    uint64_t total_admitted_gpu_bytes = 0;
    int64_t total_resident_slots = 0;
    int64_t total_spare_slots = 0;
    planned_nodes_.store(num_layers, std::memory_order_release);

#if defined(__linux__)
    if (!use_bounded_file_cache && partial_layers > 0) {
      PrepareLinuxHostExpertMappings(nodes);
    }
#endif

    for (size_t i = 0; i < num_layers; ++i) {
      const auto& desc = nodes[i]->GetSourceDescriptor();
      const auto& node_caps = nodes[i]->GetBackendCapabilities();
      const bool is_follower = (primary_of[i] >= 0);

      onnxruntime::moe_offload::MoeNodeExecutionPlan plan;
      plan.layer_index = resolved_layer_ids[i];
      plan.shared_weight_primary_layer =
          is_follower ? resolved_layer_ids[static_cast<size_t>(primary_of[i])] : -1;
      plan.part_of_shared_weight_group = is_follower || has_followers[i];
      plan.num_experts = desc.num_experts;
      plan.resident_slots = resident_counts[i];
      plan.core_resident_slots = core_counts[i];
      const int32_t min_res_i = std::min(plan.resident_slots, plan.core_resident_slots);
      plan.spare_slots = (plan.resident_slots > 0 && plan.resident_slots < desc.num_experts && is_adaptive)
                             ? spare_counts[i]
                             : 0;
      plan.dummy_slots = node_caps.decode_kernel_skips_negative_slots ? 0 : 1;
      plan.enable_hybrid_cpu_decode =
          (min_res_i < desc.num_experts) &&
          (policy.cpu_execution != onnxruntime::moe_offload::CpuExecutionMode::kDisabled) &&
          node_caps.supports_hybrid_doorbell_decode;
      plan.enable_streaming_dma_prefill =
          (min_res_i < desc.num_experts) && node_caps.supports_gpu_streaming_prefill;
      plan.enable_background_promotion = !is_follower && (plan.spare_slots > 0) && is_adaptive;
      plan.admitted_gpu_expert_bytes =
          is_follower
              ? 0ULL
              : (node_caps.gpu_fixed_table_bytes +
                 static_cast<uint64_t>(plan.resident_slots + plan.spare_slots + plan.dummy_slots) *
                     node_caps.gpu_slot_bytes);

      if (is_follower) {
        plan.use_file_backing = false;
        plan.host_cache_slots = 0;
        plan.host_cache_bytes = 0;
        plan.admitted_host_expert_bytes = 0;
      } else if (use_bounded_file_cache && min_res_i < desc.num_experts && host_cache_counts[i] > 0 &&
                 node_caps.cpu_slot_bytes > 0) {
        const int32_t cache_slots = host_cache_counts[i];
        plan.use_file_backing = true;
        plan.host_cache_slots = cache_slots;
        plan.host_cache_bytes = static_cast<uint64_t>(cache_slots) * node_caps.cpu_slot_bytes;
        plan.admitted_host_expert_bytes = plan.host_cache_bytes;
      } else {
        plan.use_file_backing = false;
        plan.host_cache_slots = 0;
        plan.host_cache_bytes = 0;
        plan.admitted_host_expert_bytes =
            static_cast<uint64_t>(desc.num_experts - min_res_i) * node_caps.cpu_slot_bytes;
      }

      plan.ranked_experts = per_layer_ranked[i];
      plan.initial_resident_experts.assign(
          plan.ranked_experts.begin(),
          plan.ranked_experts.begin() + std::min<size_t>(static_cast<size_t>(plan.resident_slots),
                                                         plan.ranked_experts.size()));

      for (const auto& stage : admitted_peers) {
        if (stage.resident_counts[i] > 0) {
          onnxruntime::moe_offload::MoeNodeExecutionPlan::PeerDevicePlan pplan;
          pplan.device_id = stage.device_id;
          pplan.resident_slots = stage.resident_counts[i];
          pplan.spare_slots = 0;
          pplan.initial_resident_experts = stage.initial_experts[i];
          pplan.admitted_gpu_expert_bytes =
              node_caps.gpu_fixed_table_bytes +
              static_cast<uint64_t>(pplan.resident_slots + plan.dummy_slots) * node_caps.gpu_slot_bytes;
          plan.peers.push_back(std::move(pplan));
        }
      }

      ORT_RETURN_IF_ERROR(nodes[i]->InitializeAdmittedPlan(policy, plan));
      if (!is_follower && (!plan.initial_resident_experts.empty() || !plan.peers.empty() || use_bounded_file_cache)) {
        std::vector<int32_t> permanent_host_evict(
            plan.initial_resident_experts.begin(),
            plan.initial_resident_experts.begin() +
                std::min<size_t>(static_cast<size_t>(plan.core_resident_slots),
                                 plan.initial_resident_experts.size()));
        if (nodes[i]->HasPeerDecode()) {
          for (const auto& pplan : plan.peers) {
            permanent_host_evict.insert(permanent_host_evict.end(),
                                        pplan.initial_resident_experts.begin(),
                                        pplan.initial_resident_experts.end());
          }
        }
#if defined(_WIN32)
        if (!permanent_host_evict.empty()) {
          EvictUploadedHostPages(desc, permanent_host_evict);
        }
#else
        if (use_bounded_file_cache) {
          std::vector<int32_t> all_experts(static_cast<size_t>(desc.num_experts));
          for (int32_t e = 0; e < desc.num_experts; ++e) all_experts[static_cast<size_t>(e)] = e;
          EvictUploadedHostPages(desc, all_experts);
        } else if (!permanent_host_evict.empty()) {
          EvictUploadedHostPages(desc, permanent_host_evict);
        }
#endif
      }

      if (!is_follower) {
        total_admitted_gpu_bytes += plan.admitted_gpu_expert_bytes;
        total_resident_slots += plan.resident_slots;
        total_spare_slots += plan.spare_slots;
        if (nodes[i]->HasPeerDecode() || !admitted_peers.empty()) {
          total_admitted_peer_gpu_bytes += plan.TotalAdmittedPeerBytes();
          total_peer_resident_slots += plan.TotalPeerResidentSlots();
        }
      }
    }

#if defined(_WIN32)
    // On >=48 GiB Windows hosts with unbounded cold RAM cache, prefetch cold file-mapped experts sequentially into
    // physical RAM at session initialization (preserving >=6 GiB free RAM) to eliminate 4 KB SSD page faults on the
    // critical path of prefill and doorbell decode.
    if (!use_bounded_file_cache && partial_layers > 0) {
      char pf_buf[8]{};
      const DWORD pf_len = GetEnvironmentVariableA("ORT_QMOE_WIN_PREFETCH_COLD", pf_buf, sizeof(pf_buf));
      if (!(pf_len > 0 && pf_buf[0] == '0')) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys >= (48ULL << 30) && ms.ullAvailPhys > (14ULL << 30)) {
          uint64_t pf_budget = std::min<uint64_t>(ms.ullAvailPhys - (12ULL << 30), 20ULL << 30);
          std::vector<WIN32_MEMORY_RANGE_ENTRY> batch;
          batch.reserve(512);
          uint64_t batch_bytes = 0;
          size_t max_rank = 0;
          for (size_t i = 0; i < num_layers; ++i) {
            max_rank = std::max(max_rank, per_layer_ranked[i].size());
          }
          for (size_t r = 0; r < max_rank && pf_budget > 0; ++r) {
            for (size_t i = 0; i < num_layers && pf_budget > 0; ++i) {
              if (r < static_cast<size_t>(resident_counts[i]) || r >= per_layer_ranked[i].size()) continue;
              const int32_t exp = per_layer_ranked[i][r];
              const auto& desc = nodes[i]->GetSourceDescriptor();
              if (exp < 0 || exp >= desc.num_experts) continue;
              for (const auto& opt_bank : desc.banks) {
                if (!opt_bank.has_value() || !opt_bank->host_data || opt_bank->bytes_per_expert == 0) continue;
                if (opt_bank->bytes_per_expert > pf_budget) {
                  pf_budget = 0;
                  break;
                }
                const uint8_t* ptr = static_cast<const uint8_t*>(opt_bank->host_data) +
                                     static_cast<size_t>(exp) * opt_bank->bytes_per_expert;
                batch.push_back({const_cast<uint8_t*>(ptr), opt_bank->bytes_per_expert});
                batch_bytes += opt_bank->bytes_per_expert;
                pf_budget -= opt_bank->bytes_per_expert;
                if (batch.size() >= 512 || batch_bytes >= (128ULL << 20)) {
                  static_cast<void>(PrefetchVirtualMemory(GetCurrentProcess(), batch.size(), batch.data(), 0));
                  batch.clear();
                  batch_bytes = 0;
                }
              }
            }
          }
          if (!batch.empty()) {
            static_cast<void>(PrefetchVirtualMemory(GetCurrentProcess(), batch.size(), batch.data(), 0));
          }
        }
      }
    }
#endif

#if defined(_WIN32)
    static_cast<void>(SetProcessWorkingSetSizeEx(
        GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1), 0));
    uint64_t non_local_after = 0;
    QueryPlatformUsableDeviceMemory(device_id_, nullptr, nullptr, &non_local_after);
    if (non_local_after > non_local_before + (64ULL << 20)) {
      report.paging_warning =
          "QMoE Offload v4 detected Windows WDDM Shared GPU Memory (non-local) paging delta of " +
          std::to_string((non_local_after - non_local_before) >> 20) +
          " MiB after session materialization. Increase session.moe.offload.reserve_device_bytes "
          "or reduce session.moe.offload.device_expert_bytes.";
    }
#endif

    std::string peer_summary_part;
    if (total_peer_resident_slots > 0 && !admitted_peers.empty()) {
      std::string peer_dev_list;
      for (size_t p = 0; p < admitted_peers.size(); ++p) {
        if (p > 0) peer_dev_list += ",";
        peer_dev_list += std::to_string(admitted_peers[p].device_id);
      }
      peer_summary_part = ", peer_devices=" + peer_dev_list +
                          ", peer_resident_slots=" + std::to_string(total_peer_resident_slots) +
                          ", admitted_peer_gpu_expert_mib=" + std::to_string(total_admitted_peer_gpu_bytes >> 20);
    }

    report.summary = "QMoE Offload v4 session plan committed across " + std::to_string(num_layers) +
                     " layers: total_resident_slots=" + std::to_string(total_resident_slots) +
                     ", total_spare_slots=" + std::to_string(total_spare_slots) +
                     ", admitted_gpu_expert_mib=" + std::to_string(total_admitted_gpu_bytes >> 20) +
                     peer_summary_part +
                     ", bounded_file_cache=" + (use_bounded_file_cache ? "1" : "0") +
                     (bounded_cache_replaced_by_mapping
                          ? " (host_expert_bytes exceeds half of physical RAM: direct file mapping)"
                          : "");

    plan_committed = true;
    return common::Status::OK();
  }

 private:
  MoeSharedExpertBridge shared_expert_bridge_;
  struct PeerCapturedGraphEntry {
    std::vector<std::pair<onnxruntime::moe_offload::IMoeOffloadNode*, int>> sequence;
    cudaGraphExec_t exec = nullptr;
  };

  struct PeerRuntimeSlot {
    int device_id = -1;
    cudaStream_t decode_stream = nullptr;
    std::vector<PeerCapturedGraphEntry> decode_graphs;
  };

  // Nodes keep only the peers they hold experts on, so the session peer index is not the node-local index.
  static int NodePeerIndexForDevice(onnxruntime::moe_offload::IMoeOffloadNode* node, int device_id) noexcept {
    const int n = node->NumPeerDevices();
    for (int i = 0; i < n; ++i) {
      if (node->PeerDeviceId(i) == device_id) return i;
    }
    return -1;
  }

  void SetPeerCancel(bool cancel) noexcept {
    if (peer_cancel_flag_ == nullptr) return;
    *peer_cancel_flag_ = cancel ? 1 : 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
  }

  void DestroyPeerDecodeGraphsLocked() noexcept {
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (auto& pr : peer_runtimes_) {
      if (pr.device_id >= 0 && !pr.decode_graphs.empty()) {
        static_cast<void>(cudaSetDevice(pr.device_id));
        for (auto& entry : pr.decode_graphs) {
          if (entry.exec != nullptr) {
            static_cast<void>(cudaGraphExecDestroy(entry.exec));
            entry.exec = nullptr;
          }
        }
        pr.decode_graphs.clear();
      }
    }
    if (have_prev) static_cast<void>(cudaSetDevice(prev_dev));
  }

  int device_id_ = 0;
  std::vector<PeerRuntimeSlot> peer_runtimes_;
  // Mapped, portable pinned word read by every peer wait kernel (UVA pointer, valid on all devices).
  volatile int32_t* peer_cancel_flag_ = nullptr;
  bool has_mock_peer_topology_ = false;
  std::vector<PeerDeviceProbeInfo> mock_peer_topology_;
  std::atomic<bool> peer_decode_active_this_run_{false};
  uint64_t peer_graphs_generation_ = 0;
  std::vector<std::pair<onnxruntime::moe_offload::IMoeOffloadNode*, int>> pending_captured_peer_nodes_;
  std::map<std::pair<std::thread::id, int>, std::vector<std::pair<onnxruntime::moe_offload::IMoeOffloadNode*, int>>>
      peer_seq_by_annotation_id_;
  std::atomic<bool> shutting_down_{false};
  std::atomic<uint64_t> graph_generation_{0};
  std::atomic<bool> warmup_touched_host_pages_{false};
  QMoERunControls run_controls_;
  mutable std::mutex mutex_;
  mutable std::condition_variable state_cv_;
  // Written under mutex_; read without it by HasOffloadNodes() / NumOffloadNodes().
  std::atomic<size_t> registered_nodes_{0};
  std::atomic<size_t> planned_nodes_{0};
  bool run_in_flight_ = false;
  uint32_t graph_replays_in_flight_ = 0;
  bool reclaim_in_progress_ = false;
  uint64_t current_run_id_ = 0;
  uint64_t next_invocation_id_ = 0;
  std::vector<std::shared_ptr<QMoEInvocationRecord>> active_invocations_;
  std::vector<GraphReplayNodeHook> graph_replay_hooks_;
  std::shared_ptr<QMoESessionLandingRing> landing_ring_;
  std::shared_ptr<SessionBudgetAccount> budget_account_;
  std::shared_ptr<CudaDeviceMemoryBudget> pinned_budget_;
  std::mutex pinned_pool_mutex_;
  std::shared_ptr<BoundedPinnedPool> pinned_pool_;
  std::filesystem::path model_path_;
  std::atomic<bool> kv_hot_cache_streaming_{false};
  std::atomic<uint64_t> streamed_host_kv_bytes_{0};
  bool policy_initialized_ = false;
  bool session_plan_finalized_ = false;
  onnxruntime::moe_offload::MoeOffloadSessionPolicy policy_;
  std::vector<onnxruntime::moe_offload::IMoeOffloadNode*> moe_nodes_;
  std::unordered_map<const onnxruntime::moe_offload::IMoeOffloadNode*, int32_t> node_format_priority_;
  std::unordered_map<const onnxruntime::moe_offload::IMoeOffloadNode*, uint32_t> node_visit_count_;
  std::unordered_map<const onnxruntime::moe_offload::IMoeOffloadNode*, bool> node_whole_layer_drain_;

  struct ActiveControllerEntry {
    QMoESessionController* ctrl{nullptr};
    uint32_t active_reclaims{0};
    bool removing{false};
  };

  static std::mutex& ActiveControllersMutex() noexcept {
    static std::mutex mu;
    return mu;
  }

  static std::condition_variable& ActiveControllersCv() noexcept {
    static std::condition_variable cv;
    return cv;
  }

  static std::vector<ActiveControllerEntry>& ActiveControllers() noexcept {
    static std::vector<ActiveControllerEntry> list;
    return list;
  }

  static void RegisterActiveController(QMoESessionController* ctrl) noexcept {
    if (!ctrl) return;
    try {
      std::lock_guard<std::mutex> lk(ActiveControllersMutex());
      auto& list = ActiveControllers();
      for (const auto& entry : list) {
        if (entry.ctrl == ctrl) return;
      }
      list.push_back(ActiveControllerEntry{ctrl, 0u, false});
    } catch (...) {
    }
  }

  static void UnregisterActiveController(QMoESessionController* ctrl) noexcept {
    if (!ctrl) return;
    std::unique_lock<std::mutex> lk(ActiveControllersMutex());
    auto& list = ActiveControllers();
    auto it = std::find_if(list.begin(), list.end(),
                           [ctrl](const ActiveControllerEntry& e) { return e.ctrl == ctrl; });
    if (it == list.end()) return;
    it->removing = true;
    ActiveControllersCv().wait(lk, [ctrl]() {
      auto& cur = ActiveControllers();
      auto cur_it = std::find_if(cur.begin(), cur.end(),
                                 [ctrl](const ActiveControllerEntry& e) { return e.ctrl == ctrl; });
      return cur_it == cur.end() || cur_it->active_reclaims == 0;
    });
    list.erase(std::remove_if(list.begin(), list.end(),
                              [ctrl](const ActiveControllerEntry& e) { return e.ctrl == ctrl; }),
               list.end());
  }
};

}  // namespace onnxruntime::cuda
