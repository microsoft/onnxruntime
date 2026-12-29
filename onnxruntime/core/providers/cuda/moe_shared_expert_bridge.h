// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace onnxruntime {
namespace cuda {

// Session-owned bridge that lets a hybrid MoE decode node (QMoEOffload or MoEPacked) defer its cross-device
// doorbell wait + merge/finalize kernel past an independent shared-expert projection until the GatedAdd that
// consumes the routed output runs.
//
// A node may defer only when its routed output is eligible: the output has exactly one consumer, a com.microsoft
// GatedAdd assigned to the same CUDA EP, and it is not a graph output. GetCapability computes eligibility, so no
// other kernel can read the routed output before the deferred launch.
//
// Deferred callbacks only enqueue GPU work on the given stream (no host blocking), so eager execution and CUDA graph
// capture record the same order:
//   [MoE classify + resident GEMM] -> [shared expert GEMM] -> [MoE merge/finalize wait] -> [GatedAdd]
//
// The session controller drops pending entries at run start and flushes (or drops, on failure) them at run end, so no
// entry outlives the run that recorded it.
class MoeSharedExpertBridge {
 public:
  // Returns 0 on success. `trigger` is 1 when GatedAdd consumes the entry, 0 when it is flushed.
  using DeferredLaunchFn = int (*)(void* ctx, cudaStream_t stream, void* shared_out_ptr, int trigger);

  static std::string MakeRoutedOutputKey(const void* node_identity,
                                         const std::string& op_type,
                                         const std::string& node_name,
                                         const std::vector<std::string>& input_names,
                                         const std::string& output0_name) {
    if (output0_name.empty()) return {};
    std::string key;
    if (node_identity != nullptr) {
      key.append("ptr:");
      key.append(std::to_string(reinterpret_cast<uintptr_t>(node_identity)));
      key.push_back('|');
    }
    key.append(op_type);
    key.push_back('|');
    key.append(node_name);
    key.push_back('|');
    for (const auto& inp : input_names) {
      key.append(inp);
      key.push_back(',');
    }
    key.push_back('|');
    key.append(output0_name);
    return key;
  }

  void AddEligibleRoutedOutput(const std::string& name) {
    if (name.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (ineligible_routed_outputs_.count(name) == 0) {
      eligible_routed_outputs_.insert(name);
    }
  }

  void MarkIneligibleRoutedOutput(const std::string& name) {
    if (name.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    ineligible_routed_outputs_.insert(name);
    eligible_routed_outputs_.erase(name);
  }

  bool IsEligibleRoutedOutput(const std::string& name) const {
    if (name.empty()) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    return eligible_routed_outputs_.count(name) != 0 && ineligible_routed_outputs_.count(name) == 0;
  }

  bool HasPending() const noexcept { return num_pending_.load(std::memory_order_acquire) != 0; }

  // Records a deferred launch for `routed_output` on `stream`. An entry already pending on the stream is launched
  // first so its routed output is complete before this node continues.
  int Defer(cudaStream_t stream, const void* routed_output, DeferredLaunchFn fn, void* ctx) {
    Entry previous;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = pending_.find(stream);
      if (it != pending_.end()) {
        previous = it->second;
        it->second = Entry{routed_output, fn, ctx};
      } else {
        pending_.emplace(stream, Entry{routed_output, fn, ctx});
        num_pending_.fetch_add(1, std::memory_order_acq_rel);
      }
    }
    return Launch(previous, stream, /*trigger=*/0);
  }

  // Launches every pending entry whose routed output is `x` or `y`, enqueueing on the consumer's stream. ORT orders
  // the consumer stream after the producers before GatedAdd runs, so launching there is correct for both inputs.
  int Consume(cudaStream_t consumer_stream, const void* x, const void* y) {
    if (!HasPending()) return 0;
    std::vector<Entry> matched;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto it = pending_.begin(); it != pending_.end();) {
        const void* routed = it->second.routed_output;
        if (routed != nullptr && (routed == x || (y != nullptr && routed == y))) {
          matched.push_back(it->second);
          it = pending_.erase(it);
          num_pending_.fetch_sub(1, std::memory_order_acq_rel);
        } else {
          ++it;
        }
      }
    }
    int result = 0;
    for (const auto& entry : matched) {
      const int rc = Launch(entry, consumer_stream, /*trigger=*/1);
      if (result == 0) result = rc;
    }
    return result;
  }

  int FlushStream(cudaStream_t stream) {
    if (!HasPending()) return 0;
    Entry entry;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = pending_.find(stream);
      if (it == pending_.end()) return 0;
      entry = it->second;
      pending_.erase(it);
      num_pending_.fetch_sub(1, std::memory_order_acq_rel);
    }
    return Launch(entry, stream, /*trigger=*/0);
  }

  int FlushAll() {
    if (!HasPending()) return 0;
    std::vector<std::pair<cudaStream_t, Entry>> entries;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      entries.assign(pending_.begin(), pending_.end());
      pending_.clear();
      num_pending_.store(0, std::memory_order_release);
    }
    int result = 0;
    for (const auto& [stream, entry] : entries) {
      const int rc = Launch(entry, stream, /*trigger=*/0);
      if (result == 0) result = rc;
    }
    return result;
  }

  // Forgets pending entries without launching them; used when a run failed or the session shuts down.
  void DropAll() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.clear();
    num_pending_.store(0, std::memory_order_release);
  }

 private:
  struct Entry {
    const void* routed_output = nullptr;
    DeferredLaunchFn fn = nullptr;
    void* ctx = nullptr;
  };

  static int Launch(const Entry& entry, cudaStream_t stream, int trigger) {
    return entry.fn != nullptr ? entry.fn(entry.ctx, stream, nullptr, trigger) : 0;
  }

  mutable std::mutex mutex_;
  std::unordered_set<std::string> eligible_routed_outputs_;
  std::unordered_set<std::string> ineligible_routed_outputs_;
  std::unordered_map<cudaStream_t, Entry> pending_;
  std::atomic<int> num_pending_{0};
};

}  // namespace cuda
}  // namespace onnxruntime
