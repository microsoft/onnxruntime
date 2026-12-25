// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <mutex>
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
class StreamLaunchOrder {
 public:
  // Call after launching such a kernel.
  static void NoteBarrier(cudaStream_t stream) {
    State& state = Instance();
    const std::lock_guard<std::mutex> lock(state.mutex);
    ++state.streams[stream].barriers;
  }

  // Call after launching the last kernel that writes `data`.
  static void NoteWriter(cudaStream_t stream, const void* data) {
    State& state = Instance();
    const std::lock_guard<std::mutex> lock(state.mutex);
    Stream& entry = state.streams[stream];
    if (entry.writers.size() >= kMaxWriters) entry.writers.clear();
    entry.writers[data] = entry.barriers;
  }

  // Whether the last noted writer of `data` has finished when a kernel starts that is launched next. The caller must
  // know that this writer, and not another kernel, produced what it is going to read.
  static bool WriterFinished(cudaStream_t stream, const void* data) {
    State& state = Instance();
    const std::lock_guard<std::mutex> lock(state.mutex);
    const auto entry = state.streams.find(stream);
    if (entry == state.streams.end()) return false;
    const auto writer = entry->second.writers.find(data);
    return writer != entry->second.writers.end() && entry->second.barriers > writer->second;
  }

 private:
  static constexpr size_t kMaxWriters = 4096;
  struct Stream {
    uint64_t barriers = 0;
    std::unordered_map<const void*, uint64_t> writers;  // barriers noted before the launch of the writer
  };
  struct State {
    std::mutex mutex;
    std::unordered_map<cudaStream_t, Stream> streams;
  };
  static State& Instance() {
    static State state;
    return state;
  }
};

}  // namespace cuda
}  // namespace onnxruntime
