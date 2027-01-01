// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/cuda/cu_inc/stream_launch_order.h"

namespace onnxruntime {
namespace cuda {
namespace test {
namespace {

cudaStream_t MakeStreamHandle(uintptr_t id) {
  return reinterpret_cast<cudaStream_t>(id);
}

const void* MakeBufferAddress(uintptr_t id) {
  return reinterpret_cast<const void*>(id);
}

struct ScopedForgetStreams {
  std::vector<cudaStream_t> streams;
  ~ScopedForgetStreams() {
    for (cudaStream_t stream : streams) {
      StreamLaunchOrder::ForgetStream(stream);
    }
  }
};

TEST(StreamLaunchOrderTest, UnknownStreamAndDataReturnFalse) {
  const cudaStream_t stream = MakeStreamHandle(0x10010);
  const void* data = MakeBufferAddress(0x20010);
  ScopedForgetStreams cleanup{{stream}};

  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, data));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(nullptr, data));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, nullptr));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(nullptr, nullptr));
}

TEST(StreamLaunchOrderTest, BarrierProvesWriterFinishedMonotonically) {
  const cudaStream_t stream = MakeStreamHandle(0x10020);
  const void* data_a = MakeBufferAddress(0x20020);
  const void* data_b = MakeBufferAddress(0x20028);
  ScopedForgetStreams cleanup{{stream}};

  // A barrier before any writer does not prove a future writer finished.
  StreamLaunchOrder::NoteBarrier(stream);
  StreamLaunchOrder::NoteWriter(stream, data_a);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, data_a));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, data_b));

  // Plain/barrier launch proves data_a finished.
  StreamLaunchOrder::NoteBarrier(stream);
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream, data_a));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, data_b));

  // Writing data_b after the first barrier still requires a subsequent barrier.
  StreamLaunchOrder::NoteWriter(stream, data_b);
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream, data_a));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, data_b));

  // A second barrier proves both data_a and data_b finished, and remains monotonic.
  StreamLaunchOrder::NoteBarrier(stream);
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream, data_a));
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream, data_b));

  StreamLaunchOrder::NoteBarrier(stream);
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream, data_a));
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream, data_b));
}

TEST(StreamLaunchOrderTest, RewritingDataResetsCompletionUntilNextBarrier) {
  const cudaStream_t stream = MakeStreamHandle(0x10030);
  const void* data = MakeBufferAddress(0x20030);
  ScopedForgetStreams cleanup{{stream}};

  StreamLaunchOrder::NoteWriter(stream, data);
  StreamLaunchOrder::NoteBarrier(stream);
  ASSERT_TRUE(StreamLaunchOrder::WriterFinished(stream, data));

  // A new writer for the same buffer invalidates prior completion proof.
  StreamLaunchOrder::NoteWriter(stream, data);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, data));

  StreamLaunchOrder::NoteBarrier(stream);
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream, data));
}

TEST(StreamLaunchOrderTest, NullDataIsIgnored) {
  const cudaStream_t stream = MakeStreamHandle(0x10040);
  ScopedForgetStreams cleanup{{stream}};

  StreamLaunchOrder::NoteWriter(stream, nullptr);
  StreamLaunchOrder::NoteBarrier(stream);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, nullptr));
}

TEST(StreamLaunchOrderTest, DistinctStreamsAndDefaultNullStreamAreIsolated) {
  const cudaStream_t stream_a = MakeStreamHandle(0x10050);
  const cudaStream_t stream_b = MakeStreamHandle(0x10060);
  const cudaStream_t default_stream = nullptr;
  const void* data = MakeBufferAddress(0x20050);
  ScopedForgetStreams cleanup{{stream_a, stream_b, default_stream}};

  StreamLaunchOrder::NoteWriter(stream_a, data);
  StreamLaunchOrder::NoteWriter(default_stream, data);

  // A barrier on stream_b does not advance stream_a or the default stream.
  StreamLaunchOrder::NoteBarrier(stream_b);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream_a, data));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream_b, data));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(default_stream, data));

  // A barrier on the default stream proves only the default stream's writer.
  StreamLaunchOrder::NoteBarrier(default_stream);
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(default_stream, data));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream_a, data));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream_b, data));

  // A barrier on stream_a proves stream_a without affecting stream_b.
  StreamLaunchOrder::NoteBarrier(stream_a);
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream_a, data));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream_b, data));
}

TEST(StreamLaunchOrderTest, ForgetStreamPreventsStaleStateOnStreamReuse) {
  const cudaStream_t reused_handle = MakeStreamHandle(0x10070);
  const void* data = MakeBufferAddress(0x20070);
  ScopedForgetStreams cleanup{{reused_handle}};

  StreamLaunchOrder::NoteWriter(reused_handle, data);
  StreamLaunchOrder::NoteBarrier(reused_handle);
  ASSERT_TRUE(StreamLaunchOrder::WriterFinished(reused_handle, data));

  // Simulate destroying the stream and creating a new stream that gets the same handle.
  StreamLaunchOrder::ForgetStream(reused_handle);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(reused_handle, data));

  // A barrier alone on the reused stream still must not claim completion.
  StreamLaunchOrder::NoteBarrier(reused_handle);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(reused_handle, data));

  // Tracking resumes normally on the reused handle.
  StreamLaunchOrder::NoteWriter(reused_handle, data);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(reused_handle, data));
  StreamLaunchOrder::NoteBarrier(reused_handle);
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(reused_handle, data));
}

TEST(StreamLaunchOrderTest, BoundedWritersTableEvictsConservatively) {
  const cudaStream_t stream = MakeStreamHandle(0x10080);
  ScopedForgetStreams cleanup{{stream}};

  const uintptr_t base = 0x300000;
  for (size_t i = 0; i < StreamLaunchOrder::kMaxWriters; ++i) {
    StreamLaunchOrder::NoteWriter(stream, MakeBufferAddress(base + i * 16));
  }
  StreamLaunchOrder::NoteBarrier(stream);

  const void* first = MakeBufferAddress(base);
  const void* second = MakeBufferAddress(base + 16);
  ASSERT_TRUE(StreamLaunchOrder::WriterFinished(stream, first));
  ASSERT_TRUE(StreamLaunchOrder::WriterFinished(stream, second));

  // Updating an existing writer at capacity must not evict unrelated writers.
  StreamLaunchOrder::NoteWriter(stream, first);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, first));
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream, second));

  // Inserting a new writer past capacity evicts older entries conservatively (fails closed).
  const void* overflow = MakeBufferAddress(base + StreamLaunchOrder::kMaxWriters * 16);
  StreamLaunchOrder::NoteWriter(stream, overflow);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, second));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, overflow));

  StreamLaunchOrder::NoteBarrier(stream);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, second));
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(stream, overflow));
}

TEST(StreamLaunchOrderTest, BoundedStreamsTableEvictsConservatively) {
  ScopedForgetStreams cleanup;
  const uintptr_t stream_base = 0x400000;
  const void* data = MakeBufferAddress(0x500000);

  for (size_t i = 0; i < StreamLaunchOrder::kMaxStreams; ++i) {
    const cudaStream_t s = MakeStreamHandle(stream_base + i * 16);
    cleanup.streams.push_back(s);
    StreamLaunchOrder::NoteWriter(s, data);
    StreamLaunchOrder::NoteBarrier(s);
  }

  const cudaStream_t first_stream = MakeStreamHandle(stream_base);
  const cudaStream_t overflow_stream = MakeStreamHandle(stream_base + StreamLaunchOrder::kMaxStreams * 16);
  cleanup.streams.push_back(overflow_stream);

  // Inserting a new stream past capacity clears the table conservatively.
  StreamLaunchOrder::NoteWriter(overflow_stream, data);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(first_stream, data));
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(overflow_stream, data));

  StreamLaunchOrder::NoteBarrier(overflow_stream);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(first_stream, data));
  EXPECT_TRUE(StreamLaunchOrder::WriterFinished(overflow_stream, data));
}

TEST(StreamLaunchOrderTest, ConcurrentAccessIsThreadSafe) {
  static constexpr size_t kNumThreads = 8;
  static constexpr size_t kIterations = 500;
  static constexpr uintptr_t kStreamBase = 0x600000;
  static constexpr uintptr_t kDataBase = 0x700000;

  ScopedForgetStreams cleanup;
  for (size_t t = 0; t < kNumThreads; ++t) {
    cleanup.streams.push_back(MakeStreamHandle(kStreamBase + t * 16));
  }
  const cudaStream_t shared_stream = MakeStreamHandle(kStreamBase + kNumThreads * 16);
  cleanup.streams.push_back(shared_stream);

  std::atomic<bool> failed{false};
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (size_t t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([t, shared_stream, &failed]() {
      const cudaStream_t own_stream = MakeStreamHandle(kStreamBase + t * 16);
      const void* own_data = MakeBufferAddress(kDataBase + t * 16);
      const void* shared_data = MakeBufferAddress(kDataBase + kNumThreads * 16);

      for (size_t i = 0; i < kIterations; ++i) {
        StreamLaunchOrder::NoteWriter(own_stream, own_data);
        if (StreamLaunchOrder::WriterFinished(own_stream, own_data)) {
          failed.store(true, std::memory_order_relaxed);
        }
        StreamLaunchOrder::NoteBarrier(own_stream);
        if (!StreamLaunchOrder::WriterFinished(own_stream, own_data)) {
          failed.store(true, std::memory_order_relaxed);
        }

        // Also contend on a shared stream from all threads.
        StreamLaunchOrder::NoteWriter(shared_stream, shared_data);
        StreamLaunchOrder::NoteBarrier(shared_stream);
        static_cast<void>(StreamLaunchOrder::WriterFinished(shared_stream, shared_data));
        if ((i & 31) == 0) {
          StreamLaunchOrder::ForgetStream(shared_stream);
        }
      }
    });
  }

  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_FALSE(failed.load());
}

TEST(StreamLaunchOrderTest, CrossThreadSubmissionsFailClosed) {
  const cudaStream_t stream = MakeStreamHandle(0x800000);
  const void* data = MakeBufferAddress(0x900000);
  ScopedForgetStreams cleanup{{stream}};

  std::thread writer([=]() { StreamLaunchOrder::NoteWriter(stream, data); });
  writer.join();

  StreamLaunchOrder::NoteBarrier(stream);
  EXPECT_FALSE(StreamLaunchOrder::WriterFinished(stream, data));
}

}  // namespace
}  // namespace test
}  // namespace cuda
}  // namespace onnxruntime
