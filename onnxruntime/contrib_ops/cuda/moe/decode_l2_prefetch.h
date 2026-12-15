// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace onnxruntime::contrib::cuda::decode_l2_prefetch {

// While a MoE layer's GPU work waits for its CPU experts, DRAM is idle. With L2 prefetch (the MoEPacked session config
// entry ep.cuda.moe_packed_l2_prefetch, or ORT_MOE_PACKED_L2_PREFETCH) the layer pulls the dense weights that the session
// reads before its next MoE layer (hyper-connections, attention or linear attention projections, router and shared
// expert) into L2, so those latency-bound kernels read from L2.
//
// The weight ops report their device weights on every non-captured Compute. Only the first pass after each MoE layer
// is recorded, in execution order, and only for sessions whose MoE layers prefetch. A segment ends at the next MoE
// layer, or without a successor at a read too large for L2 (the LM head), which leaves the last layer without a
// prefetch.
struct Range {
  const void* ptr;
  size_t bytes;
};

class Registry {
 public:
  static constexpr size_t kMinRangeBytes = size_t{64} << 10;
  static constexpr size_t kMaxRangeBytes = size_t{64} << 20;

  static Registry& Instance() {
    static Registry* registry = new Registry();  // outlives the sessions' kernels at process exit
    return *registry;
  }

  // Whether any session prefetches. The weight ops check it before they take the lock.
  bool Active() const noexcept { return active_sessions_.load(std::memory_order_relaxed) != 0; }

  void NoteWeights(const void* session, const void* op, const void* ptr, size_t bytes) {
    if (ptr == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sessions_.find(session);
    if (it == sessions_.end() || it->second.current == nullptr) return;
    Segment& seg = it->second.segments[it->second.current];
    if (seg.closed) return;
    if (bytes > kMaxRangeBytes) {
      seg.closed = true;
      return;
    }
    if (bytes < kMinRangeBytes || std::find(seg.ops.begin(), seg.ops.end(), op) != seg.ops.end()) return;
    seg.ops.push_back(op);
    // Bulk L2 prefetches need 16-byte aligned addresses and sizes.
    const uintptr_t begin = (reinterpret_cast<uintptr_t>(ptr) + 15) & ~uintptr_t{15};
    const uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + bytes) & ~uintptr_t{15};
    if (end > begin) seg.ranges.push_back({reinterpret_cast<const void*>(begin), static_cast<size_t>(end - begin)});
  }

  void NoteMoeLayer(const void* session, const void* moe) {
    std::lock_guard<std::mutex> lock(mutex_);
    Session& s = sessions_[session];
    active_sessions_.store(sessions_.size(), std::memory_order_relaxed);
    if (s.current != nullptr && s.current != moe) {
      Segment& prev = s.segments[s.current];
      if (!prev.closed) {
        prev.closed = true;
        prev.next_moe = true;
      }
    }
    s.current = moe;
    s.segments.try_emplace(moe);
  }

  // The weights read after `moe` up to the next MoE layer that are at least `min_bytes`, at most `budget` bytes in
  // execution order.
  bool RangesAfter(const void* session, const void* moe, size_t min_bytes, size_t budget, std::vector<Range>& out) {
    out.clear();
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sessions_.find(session);
    if (it == sessions_.end()) return false;
    auto seg = it->second.segments.find(moe);
    if (seg == it->second.segments.end() || !seg->second.closed || !seg->second.next_moe) return false;
    for (const Range& r : seg->second.ranges) {
      if (budget == 0) break;
      if (r.bytes < min_bytes) continue;
      const size_t take = std::min(r.bytes, budget) & ~size_t{15};
      if (take == 0) break;
      out.push_back({r.ptr, take});
      budget -= take;
    }
    return !out.empty();
  }

  struct Lane {
    cudaStream_t side{};
    cudaEvent_t fork{};
    cudaEvent_t join{};
    bool pending{false};
    unsigned long long pending_capture{0};
  };

  // The session's side stream, created outside stream capture on first use.
  Lane* LaneFor(const void* session, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    Lane& lane = sessions_[session].lane;
    active_sessions_.store(sessions_.size(), std::memory_order_relaxed);
    if (lane.side == nullptr) {
      if (CaptureId(stream) != 0) return nullptr;
      Lane created{};
      if (cudaStreamCreateWithFlags(&created.side, cudaStreamNonBlocking) != cudaSuccess ||
          cudaEventCreateWithFlags(&created.fork, cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&created.join, cudaEventDisableTiming) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        DestroyLane(created);
        return nullptr;
      }
      lane = created;
    }
    return &lane;
  }

  void MarkPending(Lane& lane, cudaStream_t stream) {
    const unsigned long long capture = CaptureId(stream);
    std::lock_guard<std::mutex> lock(mutex_);
    lane.pending = true;
    lane.pending_capture = capture;
  }

  // Joins an open prefetch of the session into `stream`. A prefetch forked in another capture (or outside one) is
  // not part of this graph and is left alone.
  cudaError_t JoinPending(const void* session, cudaStream_t stream) {
    cudaEvent_t join = nullptr;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = sessions_.find(session);
      if (it == sessions_.end() || !it->second.lane.pending) return cudaSuccess;
      Lane& lane = it->second.lane;
      lane.pending = false;
      if (lane.pending_capture != CaptureId(stream)) return cudaSuccess;
      join = lane.join;
    }
    return cudaStreamWaitEvent(stream, join, 0);
  }

  // Drops what `moe` recorded and, with the session's last MoE layer, the session's entry and side stream: the key of a
  // later session can be the same address.
  void ForgetMoeLayer(const void* session, const void* moe) noexcept {
    Lane lane;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = sessions_.find(session);
      if (it == sessions_.end()) return;
      Session& s = it->second;
      s.segments.erase(moe);
      if (s.current == moe) s.current = nullptr;
      if (!s.segments.empty()) return;
      lane = s.lane;
      sessions_.erase(it);
      active_sessions_.store(sessions_.size(), std::memory_order_relaxed);
    }
    DestroyLane(lane);
  }

  static unsigned long long CaptureId(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long id = 0;
    if (cudaStreamGetCaptureInfo(stream, &status, &id) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return 0;
    }
    return status == cudaStreamCaptureStatusActive ? id : 0;
  }

 private:
  // Errors are ignored: at process exit the CUDA context may already be gone.
  static void DestroyLane(const Lane& lane) noexcept {
    if (lane.join != nullptr) static_cast<void>(cudaEventDestroy(lane.join));
    if (lane.fork != nullptr) static_cast<void>(cudaEventDestroy(lane.fork));
    if (lane.side != nullptr) static_cast<void>(cudaStreamDestroy(lane.side));
  }

  struct Segment {
    std::vector<Range> ranges;
    std::vector<const void*> ops;
    bool closed{false};
    bool next_moe{false};
  };
  struct Session {
    const void* current{nullptr};
    std::unordered_map<const void*, Segment> segments;
    Lane lane;
  };

  std::mutex mutex_;
  std::unordered_map<const void*, Session> sessions_;
  std::atomic<size_t> active_sessions_{0};
};

// Whether any session prefetches; the weight ops skip reporting their weights otherwise.
inline bool Active() noexcept { return Registry::Instance().Active(); }

inline void NoteWeights(const void* session, const void* op, const void* ptr, size_t bytes) {
  if (Active()) Registry::Instance().NoteWeights(session, op, ptr, bytes);
}

}  // namespace onnxruntime::contrib::cuda::decode_l2_prefetch
