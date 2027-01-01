// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace onnxruntime {
namespace cuda {

// With programmatic dependent launch the kernels of a stream overlap: a kernel may start while several kernels in front
// of it still run, and before its wait it may read only what is known to be written. This keeps what the launches tell
// about data that an earlier kernel of the stream wrote.
//
// A barrier is a launch behind which every kernel in front of the launched one has finished:
//   - a kernel launched in plain stream order starts after all earlier kernels,
//   - a kernel that lets its dependents start only after its own wait. A kernel launched behind it starts after that.
// If there was a barrier between the launch that wrote the data and the launch that reads it, the writer has finished
// when the reader starts. A captured graph keeps the order of its launches, so this holds for its replays as well.
//
// Tracking is disabled for a stream after notes arrive from multiple host threads because launch order and bookkeeping
// must have the same host-thread order.
//
// Both per-stream writer tables and the stream table itself are bounded; eviction drops entries conservatively so
// WriterFinished() always fails closed (returns false) rather than reporting a false positive.
class StreamLaunchOrder {
 public:
  static constexpr size_t kMaxStreams = 256;
  static constexpr size_t kMaxWriters = 4096;

  // Call after launching a barrier kernel on `stream`.
  static void NoteBarrier(cudaStream_t stream) {
    State& state = Instance();
    if (!state.has_entries.load(std::memory_order_acquire)) return;
    const std::lock_guard<std::mutex> lock(state.mutex);
    const auto entry = state.streams.find(stream);
    if (entry != state.streams.end()) {
      Stream& stream_state = entry->second;
      if (stream_state.ObserveSubmissionThread(std::this_thread::get_id())) ++stream_state.barriers;
    }
  }

  // Call after launching the last kernel that writes `data` on `stream`.
  static void NoteWriter(cudaStream_t stream, const void* data) {
    if (data == nullptr) return;
    State& state = Instance();
    const std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.streams.find(stream);
    if (it == state.streams.end()) {
      if (state.streams.size() >= kMaxStreams) state.streams.clear();
      it = state.streams.emplace(stream, Stream{std::this_thread::get_id()}).first;
    }
    Stream& entry = it->second;
    if (!entry.ObserveSubmissionThread(std::this_thread::get_id())) return;
    if (entry.writers.size() >= kMaxWriters && entry.writers.find(data) == entry.writers.end()) {
      entry.writers.clear();
    }
    entry.writers[data] = entry.barriers;
    state.has_entries.store(true, std::memory_order_release);
  }

  // Whether the last noted writer of `data` has finished when a kernel starts that is launched next. The caller must
  // know that this writer, and not another kernel, produced what it is going to read.
  static bool WriterFinished(cudaStream_t stream, const void* data) {
    if (data == nullptr) return false;
    State& state = Instance();
    if (!state.has_entries.load(std::memory_order_acquire)) return false;
    const std::lock_guard<std::mutex> lock(state.mutex);
    const auto entry = state.streams.find(stream);
    if (entry == state.streams.end()) return false;
    if (!entry->second.ObserveSubmissionThread(std::this_thread::get_id())) return false;
    const auto writer = entry->second.writers.find(data);
    return writer != entry->second.writers.end() && entry->second.barriers > writer->second;
  }

  // Drops all tracked state for `stream`. Call before destroying a stream so a later stream reusing the same handle
  // cannot inherit stale writer records.
  static void ForgetStream(cudaStream_t stream) {
    State& state = Instance();
    if (!state.has_entries.load(std::memory_order_acquire)) return;
    const std::lock_guard<std::mutex> lock(state.mutex);
    state.streams.erase(stream);
    if (state.streams.empty()) {
      state.has_entries.store(false, std::memory_order_release);
    }
  }

 private:
  struct Stream {
    explicit Stream(std::thread::id thread) : owner_thread(thread) {}

    bool ObserveSubmissionThread(std::thread::id thread) {
      if (owner_thread != thread) {
        concurrent_submission = true;
        writers.clear();
      }
      return !concurrent_submission;
    }

    std::thread::id owner_thread;
    bool concurrent_submission = false;
    uint64_t barriers = 0;
    std::unordered_map<const void*, uint64_t> writers;  // barriers noted before the launch of the writer
  };
  struct State {
    std::atomic<bool> has_entries{false};
    std::mutex mutex;
    std::unordered_map<cudaStream_t, Stream> streams;
  };
  // Never destroyed, so callers running during static destruction (e.g., stream teardown) stay valid.
  static State& Instance() {
    static State* const state = new State();
    return *state;
  }
};

}  // namespace cuda
}  // namespace onnxruntime
