// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <absl/base/config.h>
#include "core/framework/bfc_arena.h"
#include "core/framework/allocator_utils.h"
#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include <cstdlib>
#include <limits>
#include "core/framework/stream_handles.h"

namespace onnxruntime {
namespace test {
static void CheckStats(BFCArena* a, int64_t num_allocs, int64_t bytes_in_use,
                       int64_t max_bytes_in_use, int64_t max_alloc_size) {
  AllocatorStats stats;
  a->GetStats(&stats);
  EXPECT_EQ(stats.bytes_in_use, bytes_in_use);
  EXPECT_EQ(stats.max_bytes_in_use, max_bytes_in_use);
  EXPECT_EQ(stats.num_allocs, num_allocs);
  EXPECT_EQ(stats.max_alloc_size, max_alloc_size);
}

static void CheckStatsDetailed(BFCArena* a, int64_t num_allocs, int64_t bytes_in_use,
                               int64_t bytes_requested_in_use, int64_t max_bytes_in_use,
                               int64_t max_alloc_size) {
  AllocatorStats stats;
  a->GetStats(&stats);
  EXPECT_EQ(stats.bytes_in_use, bytes_in_use);
  EXPECT_EQ(stats.bytes_requested_in_use, bytes_requested_in_use);
  EXPECT_EQ(stats.max_bytes_in_use, max_bytes_in_use);
  EXPECT_EQ(stats.num_allocs, num_allocs);
  EXPECT_EQ(stats.max_alloc_size, max_alloc_size);
}

TEST(BFCArenaTest, NoDups) {
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30);
  CheckStats(&a, 0, 0, 0, 0);

  // Allocate a lot of raw pointers
  std::vector<void*> ptrs;
  for (int s = 1; s < 1024; s++) {
    void* raw = a.Alloc(s);
    ptrs.push_back(raw);
  }
  CheckStats(&a, 1023, 654336, 654336, 1024);

  std::sort(ptrs.begin(), ptrs.end());

  // Make sure none of them are equal, and that none of them overlap.
  for (size_t i = 1; i < ptrs.size(); i++) {
    ASSERT_NE(ptrs[i], ptrs[i - 1]);  // No dups
    size_t req_size = a.RequestedSize(ptrs[i - 1]);
    ASSERT_GT(req_size, 0u);
    ASSERT_GE(static_cast<size_t>(static_cast<char*>(ptrs[i]) - static_cast<char*>(ptrs[i - 1])),
              req_size);
  }

  for (size_t i = 0; i < ptrs.size(); i++) {
    a.Free(ptrs[i]);
  }
  CheckStats(&a, 1023, 0, 654336, 1024);
}

TEST(BFCArenaTest, AllocationsAndDeallocations) {
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30);
  // Allocate 256 raw pointers of sizes between 100 bytes and about a meg
  std::srand(static_cast<unsigned int>(std::time(nullptr)));

  std::vector<void*> initial_ptrs;
  for (int s = 1; s < 256; s++) {
    size_t size = std::min<size_t>(
        std::max<size_t>(rand() % 1048576, 100), 1048576);
    void* raw = a.Alloc(size);

    initial_ptrs.push_back(raw);
  }

  // Deallocate half of the memory, and keep track of the others.
  std::vector<void*> existing_ptrs;
  for (size_t i = 0; i < initial_ptrs.size(); i++) {
    if (i % 2 == 1) {
      a.Free(initial_ptrs[i]);
    } else {
      existing_ptrs.push_back(initial_ptrs[i]);
    }
  }

  // Ensure out of memory errors work and do not prevent future allocations from
  // working.

  EXPECT_THROW(a.Alloc((1 << 30) + 1), OnnxRuntimeException);

  // Allocate a lot of raw pointers
  for (int s = 1; s < 256; s++) {
    size_t size = std::min<size_t>(
        std::max<size_t>(rand() % 1048576, 100), 1048576);
    void* raw = a.Alloc(size);
    existing_ptrs.push_back(raw);
  }

  std::sort(existing_ptrs.begin(), existing_ptrs.end());
  // Make sure none of them are equal
  for (size_t i = 1; i < existing_ptrs.size(); i++) {
    EXPECT_NE(existing_ptrs[i], existing_ptrs[i - 1]);  // No dups

    size_t req_size = a.RequestedSize(existing_ptrs[i - 1]);
    ASSERT_GT(req_size, 0u);

    // Check that they don't overlap.
    ASSERT_GE(static_cast<size_t>(static_cast<char*>(existing_ptrs[i]) -
                                  static_cast<char*>(existing_ptrs[i - 1])),
              req_size);
  }

  for (size_t i = 0; i < existing_ptrs.size(); i++) {
    a.Free(existing_ptrs[i]);
  }
}

TEST(BFCArenaTest, ExerciseCoalescing) {
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30);
  CheckStats(&a, 0, 0, 0, 0);

  void* first_ptr = a.Alloc(4096);
  a.Free(first_ptr);
  CheckStats(&a, 1, 0, 4096, 4096);
  for (int i = 0; i < 1024; ++i) {
    // Allocate several buffers of different sizes, and then clean them
    // all up.  We should be able to repeat this endlessly without
    // causing fragmentation and growth.
    void* t1 = a.Alloc(4096);

    void* t2 = a.Alloc(1048576 * sizeof(int64_t));
    void* t3 = a.Alloc(2048 * sizeof(double));
    void* t4 = a.Alloc(1048576 * sizeof(int64_t) * sizeof(float));

    a.Free(t1);
    a.Free(t2);
    a.Free(t3);
    a.Free(t4);
  }
  CheckStats(&a, 4097, 0,
             1024 * sizeof(float) + 1048576 * sizeof(int64_t) +
                 2048 * sizeof(double) + 1048576 * sizeof(int64_t) * sizeof(float),
             1048576 * sizeof(int64_t) * sizeof(float));

  // At the end, we should have coalesced all memory into one region
  // starting at the beginning, so validate that allocating a pointer
  // starts from this region.
  void* first_ptr_after = a.Alloc(1024 * sizeof(float));
  EXPECT_EQ(first_ptr, first_ptr_after);
  a.Free(first_ptr_after);
}

TEST(BFCArenaTest, AllocateZeroBufSize) {
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30);
  void* ptr = a.Alloc(0);
  EXPECT_EQ(nullptr, ptr);
}

TEST(BFCArenaTest, RoundedBytesOverflowThrows) {
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30);
  void* ptr = a.Alloc(256);
  a.Free(ptr);

  EXPECT_THROW(a.Alloc(std::numeric_limits<size_t>::max()), OnnxRuntimeException);
}

TEST(BFCArenaTest, AllocatedVsRequested) {
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30);
  void* t1 = a.Alloc(4);
  EXPECT_EQ(4u, a.RequestedSize(t1));
  EXPECT_EQ(256u, a.AllocatedSize(t1));
  a.Free(t1);
}

void TestCustomMemoryLimit_ProcessException(const OnnxRuntimeException& ex) {
#ifdef GTEST_USES_POSIX_RE
  EXPECT_THAT(ex.what(),
              testing::ContainsRegex("Available memory of [0-9]+ is smaller than requested bytes of [0-9]+"));
#else
  EXPECT_THAT(ex.what(),
              testing::ContainsRegex("Available memory of \\d+ is smaller than requested bytes of \\d+"));
#endif  // #ifdef GTEST_USES_POSIX_RE
}

// Address Sanitizer would report allocation-size-too-big if we don't disable this test.
#ifndef ABSL_HAVE_ADDRESS_SANITIZER
TEST(BFCArenaTest, TestCustomMemoryLimit) {
  {
    // Configure a 1MiB byte limit
    BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 20);

    void* first_ptr = a.Alloc(sizeof(float) * (1 << 6));
    EXPECT_NE(nullptr, first_ptr);

    // test allocation of more than available memory throws
    ORT_TRY {
      a.Alloc(sizeof(float) * (1 << 20));
      FAIL() << "Allocation should have thrown";
    }
    ORT_CATCH(const OnnxRuntimeException& ex) {
      ORT_HANDLE_EXCEPTION([&ex]() {
        TestCustomMemoryLimit_ProcessException(ex);
      });
    }
    ORT_CATCH(...) {
      FAIL() << "Allocation should have thrown OnnxRuntimeException";
    }
    a.Free(first_ptr);
  }

  {
    // allow for the maximum amount of memory less 5MiB
    constexpr size_t available = std::numeric_limits<size_t>::max() - (5 * 1024 * 1024);
    BFCArena b(std::unique_ptr<IAllocator>(new CPUAllocator()), available,
               ArenaExtendStrategy::kSameAsRequested);  // need this strategy. kNextPowerOfTwo would overflow size_t

    void* first_ptr = b.Alloc(sizeof(float) * (1 << 6));
    EXPECT_NE(nullptr, first_ptr);

    // test allocation that is less than available memory, but more than what could reasonably be expected to exist.
    // first alloc creates a 1MB block so allow for that not being available.
    ORT_TRY {
      b.Alloc(available - (3 * 1024 * 1024));
      FAIL() << "Allocation should have thrown";
    }
    ORT_CATCH(const OnnxRuntimeException& ex) {
      ORT_HANDLE_EXCEPTION([&ex]() {
        EXPECT_THAT(ex.what(), testing::HasSubstr("Failed to allocate memory for requested buffer of size"));
      });
    }
    ORT_CATCH(...) {
      FAIL() << "Allocation should have thrown OnnxRuntimeException";
    }
    b.Free(first_ptr);
  }
}
#endif

TEST(BFCArenaTest, AllocationsAndDeallocationsWithGrowth) {
  // Max of 2GiB, but starts out small.
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1LL << 31);

  // Allocate 10 raw pointers of sizes between 100 bytes and about
  // 64 megs.
  std::srand(static_cast<unsigned int>(std::time(nullptr)));

  constexpr int32_t max_mem = 1 << 27;

  std::vector<void*> initial_ptrs;
  for (int s = 1; s < 10; s++) {
    size_t size = std::min<size_t>(
        std::max<size_t>(rand() % max_mem, 100), max_mem);
    void* raw = a.Alloc(size);

    initial_ptrs.push_back(raw);
  }

  // Deallocate half of the memory, and keep track of the others.
  std::vector<void*> existing_ptrs;
  for (size_t i = 0; i < initial_ptrs.size(); i++) {
    if (i % 2 == 1) {
      a.Free(initial_ptrs[i]);
    } else {
      existing_ptrs.push_back(initial_ptrs[i]);
    }
  }

  constexpr int32_t max_mem_2 = 1 << 26;
  // Allocate a lot of raw pointers between 100 bytes and 64 megs.
  for (int s = 1; s < 10; s++) {
    size_t size = std::min<size_t>(
        std::max<size_t>(rand() % max_mem_2, 100), max_mem_2);
    void* raw = a.Alloc(size);
    existing_ptrs.push_back(raw);
  }

  std::sort(existing_ptrs.begin(), existing_ptrs.end());
  // Make sure none of them are equal
  for (size_t i = 1; i < existing_ptrs.size(); i++) {
    EXPECT_NE(existing_ptrs[i], existing_ptrs[i - 1]);  // No dups

    size_t req_size = a.RequestedSize(existing_ptrs[i - 1]);
    ASSERT_GT(req_size, 0u);

    // Check that they don't overlap.
    ASSERT_GE(static_cast<size_t>(
                  static_cast<char*>(existing_ptrs[i]) -
                  static_cast<char*>(existing_ptrs[i - 1])),
              req_size);
  }

  for (size_t i = 0; i < existing_ptrs.size(); i++) {
    a.Free(existing_ptrs[i]);
  }
}

TEST(BFCArenaTest, TestReserve) {
  // Configure a 1GiB byte limit
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30);

  void* first_ptr = a.Alloc(sizeof(float) * (1 << 6));
  void* second_ptr = a.Reserve(sizeof(float) * (1 << 20));
  a.Free(first_ptr);
  a.Free(second_ptr);

  AllocatorStats stats;
  a.GetStats(&stats);
  EXPECT_EQ(stats.total_allocated_bytes, 1048576);
}

TEST(BFCArenaTest, BytesRequestedInUse) {
  // Use kSameAsRequested to avoid large arena extensions that complicate byte counts.
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30, ArenaExtendStrategy::kSameAsRequested);

  // Initially everything is zero.
  CheckStatsDetailed(&a, 0, 0, 0, 0, 0);

  // Allocate 100 bytes. BFC rounds up to 256-byte chunk, but requested is 100.
  void* p1 = a.Alloc(100);
  AllocatorStats stats;
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_allocs, 1);
  EXPECT_EQ(stats.bytes_requested_in_use, 100);
  EXPECT_GE(stats.bytes_in_use, 100);  // bytes_in_use >= requested due to rounding

  // Allocate 200 bytes. Requested cumulative = 300.
  void* p2 = a.Alloc(200);
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_allocs, 2);
  EXPECT_EQ(stats.bytes_requested_in_use, 300);
  EXPECT_GE(stats.bytes_in_use, 300);

  // Free first allocation. Requested drops by 100.
  a.Free(p1);
  a.GetStats(&stats);
  EXPECT_EQ(stats.bytes_requested_in_use, 200);

  // Free second allocation. Requested drops to 0.
  a.Free(p2);
  a.GetStats(&stats);
  EXPECT_EQ(stats.bytes_requested_in_use, 0);
  EXPECT_EQ(stats.bytes_in_use, 0);
}

TEST(BFCArenaTest, BytesRequestedInUseWithReserve) {
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30);

  // Reserve bypasses BFC (no rounding), so requested == actual.
  const size_t reserve_size = 4096;
  void* p = a.Reserve(reserve_size);
  AllocatorStats stats;
  a.GetStats(&stats);
  EXPECT_EQ(stats.bytes_requested_in_use, static_cast<int64_t>(reserve_size));
  EXPECT_EQ(stats.bytes_in_use, static_cast<int64_t>(reserve_size));

  a.Free(p);
  a.GetStats(&stats);
  EXPECT_EQ(stats.bytes_requested_in_use, 0);
  EXPECT_EQ(stats.bytes_in_use, 0);
}

TEST(BFCArenaTest, TestShrink) {
  AllocatorStats stats;
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30, ArenaExtendStrategy::kSameAsRequested);
  void* p1k = a.Alloc(1024);
  /* void* p10M =*/a.Alloc(10 * 1024 * 1024);
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_arena_extensions, 2) << "Expect 2 regions but got " << stats.num_arena_extensions << " region";
  a.Free(p1k);

  EXPECT_EQ(a.Shrink(), Status::OK());
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_arena_extensions, 1) << "1 region left as p10M is still in use";
  EXPECT_EQ(stats.num_arena_shrinkages, 1) << "shrink only once as only p1k is freed";
  EXPECT_EQ(stats.total_allocated_bytes, 10 * 1024 * 1024) << "Expect 10M bytes but actually " << stats.total_allocated_bytes << " bytes";
}

class BadAllocator : public IAllocator {
 public:
  BadAllocator() : IAllocator(OrtMemoryInfo(CPU, OrtAllocatorType::OrtDeviceAllocator)) {}

  void* Alloc(size_t /*size*/) override { throw std::bad_alloc(); }
  void Free(void* /*p*/) override {}
};

TEST(BFCArenaTest, TestBackoffDoesntHang) {
  // test that if there are allocation failures the backoff logic doesn't hang. See comments in BFCArena::Extend
  BFCArena a(std::unique_ptr<IAllocator>(new BadAllocator()), 10 * 1024 * 1024);
  EXPECT_THROW(a.Alloc(1024), OnnxRuntimeException) << "Arena should be unable to allocate memory";
}

struct NotificationMock : public synchronize::Notification {
 public:
  NotificationMock(Stream& s) : Notification(s) {}
  void Activate() override {}
};

struct StreamMock : public Stream {
 public:
  StreamMock(const OrtDevice& device) : Stream(nullptr, device) {}
  std::unique_ptr<synchronize::Notification> CreateNotification(size_t /*num_consumers*/) override {
    return std::make_unique<NotificationMock>(*this);
  }
  void Flush() override {}
  Status CleanUpOnRunEnd() override { return Status::OK(); }
};

#ifdef ORT_ENABLE_STREAM
TEST(StreamAwareArenaTest, TwoStreamAllocation) {
  StreamAwareBFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30);
  CheckStats(&a, 0, 0, 0, 0);

  OrtDevice tmp;

  StreamMock stream1(tmp), stream2(tmp);

  auto* stream1_chunk_a = a.AllocOnStream(4096, &stream1);  // 4K chunk on stream 1
  auto* stream2_chunk_a = a.AllocOnStream(4096, &stream2);  // 4K chunk on stream 2
  a.Free(stream1_chunk_a);                                  // free but assigned to stream1

  // stream2 can't reuse stream1's chunk
  auto* stream2_chunk_b = a.AllocOnStream(4096, &stream2);  // 4K chunk on stream 2
  EXPECT_NE(stream2_chunk_b, stream1_chunk_a);

  a.Free(stream2_chunk_a);  // free but assigned to stream2

  // it should pick the first chunk.
  auto* stream1_chunk_c = a.AllocOnStream(4096, &stream1);
  EXPECT_EQ(stream1_chunk_c, stream1_chunk_a);

  // it shouldn't pick stream2_chunk_a due to stream mismatch
  auto* stream1_chunk_d = a.AllocOnStream(4096, &stream1);
  EXPECT_NE(stream1_chunk_d, stream2_chunk_a);

  a.Free(stream2_chunk_b);  // still assigned to stream 2. should coalesce with stream1_chunk_a to create 8K buffer

  // test clean stream2
  a.ReleaseStreamBuffers(&stream2);  // all stream 2 buffers are now available

  // now it should pick stream2_chunk_a as it is no longer assigned to stream 2
  auto stream1_chunk_e = a.AllocOnStream(8192, &stream1);
  EXPECT_EQ(stream1_chunk_e, stream2_chunk_a);  // stream1_chunk_e and stream2_chunk_a are assigned to stream1

  a.Free(stream1_chunk_c);
  a.Free(stream1_chunk_d);

  // stream 2 wait on stream 1
  auto stream1_notification_a = stream1.CreateNotification(1);
  stream1_notification_a->ActivateAndUpdate();                     // stream 1 sync id 0 -> 1
  stream2.UpdateWithAwaitedNotification(*stream1_notification_a);  // stream 2 now has sync id info of stream1:1

  // stream 2 can now take stream 1 buffers with sync id of 0
  auto* stream2_chunk_c = a.AllocOnStream(4096, &stream2);
  EXPECT_EQ(stream2_chunk_c, stream1_chunk_c);  // stream2 took a buffer from stream1 with sync id 0

  // stream 2 can take the remaining free buffer from stream 1 with sync id of 0
  auto* stream2_chunk_d = a.AllocOnStream(4096, &stream2);
  EXPECT_EQ(stream2_chunk_d, stream1_chunk_d);  // stream2 took the other buffer from stream 1

  // new buffer required
  auto* stream1_chunk_f = a.AllocOnStream(4096, &stream1);  // new buffer on stream 1. sync id = 1
  a.Free(stream1_chunk_f);

  // new buffer required
  auto* stream2_chunk_e = a.AllocOnStream(4096, &stream2);  // new buffer on stream 2
  EXPECT_NE(stream2_chunk_e, stream1_chunk_f);

  // free 8K buffer on stream 1
  a.Free(stream1_chunk_e);

  // can use 8K stream1_chunk_e as it has sync id = 0 and stream 2 has sync id of 1 for stream 1
  auto* stream2_chunk_f = a.AllocOnStream(8192, &stream2);
  EXPECT_EQ(stream2_chunk_f, stream1_chunk_e);

  // remove assignment to stream 1 for free buffers. stream1_chunk_f will become available to stream 2
  a.ReleaseStreamBuffers(&stream1);  // stream1 buffers are new available

  auto* stream2_chunk_g = a.AllocOnStream(4096, &stream2);
  EXPECT_EQ(stream2_chunk_g, stream1_chunk_f);

  // cleanup
  a.Free(stream2_chunk_d);
  a.Free(stream2_chunk_e);
  a.Free(stream2_chunk_f);
}

TEST(StreamAwareArenaTest, ShrinkSkipsStreamTaggedChunks) {
  StreamAwareBFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30,
                        ArenaExtendStrategy::kSameAsRequested);
  OrtDevice tmp;
  StreamMock stream1(tmp), stream2(tmp);

  constexpr size_t k4M = 4 * 1024 * 1024;
  constexpr size_t k10M = 10 * 1024 * 1024;

  void* s1 = a.AllocOnStream(k4M, &stream1);
  void* s2 = a.AllocOnStream(k4M, &stream2);
  a.Free(s1);
  a.Free(s2);

  // Both regions have freed chunks that are still tagged to streams; Shrink must skip them.
  EXPECT_EQ(a.Shrink(), Status::OK());
  AllocatorStats stats;
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_arena_shrinkages, 0);
  EXPECT_EQ(stats.num_arena_extensions, 2);
  EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(2 * k4M));

  // Release stream1 only; stream2 remains tagged.
  a.ReleaseStreamBuffers(&stream1);

  // AllocShrinkBeforeExtend misses free bins, shrinks stream1's region, preserves stream2's region, then extends 10M.
  void* big = a.AllocShrinkBeforeExtend(k10M, &stream1);
  ASSERT_NE(big, nullptr);
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_arena_shrinkages, 1);
  EXPECT_EQ(stats.num_arena_extensions, 2);
  EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(k4M + k10M));

  // Once stream2 is released, its idle region can be shrunk while `big` stays live.
  a.ReleaseStreamBuffers(&stream2);
  EXPECT_EQ(a.Shrink(), Status::OK());
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_arena_shrinkages, 2);
  EXPECT_EQ(stats.num_arena_extensions, 1);
  EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(k10M));

  a.Free(big);
}
#endif

TEST(BFCArenaTest, TestAllocShrinkBeforeExtend) {
  constexpr size_t k4M = 4 * 1024 * 1024;
  constexpr size_t k10M = 10 * 1024 * 1024;

  // 1. kSameAsRequested: fragmented idle regions are shrunk before extending for a larger contiguous block,
  //    and subsequent steady-state reuse does not shrink.
  //    Cap the arena at k10M so the test proves ShrinkNoLock() precedes Extend(k10M) (otherwise 8M + 10M > 10M OOMs).
  {
    BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), k10M, ArenaExtendStrategy::kSameAsRequested);
    void* p1 = a.Alloc(k4M);
    void* p2 = a.Alloc(k4M);
    a.Free(p1);
    a.Free(p2);

    AllocatorStats stats;
    a.GetStats(&stats);
    EXPECT_EQ(stats.num_arena_extensions, 2);
    EXPECT_EQ(stats.num_arena_shrinkages, 0);
    EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(2 * k4M));

    void* slab = a.AllocShrinkBeforeExtend(k10M, nullptr);
    ASSERT_NE(slab, nullptr);
    a.GetStats(&stats);
    EXPECT_EQ(stats.num_arena_shrinkages, 2);
    EXPECT_EQ(stats.num_arena_extensions, 1);
    EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(k10M));

    // Steady-state reuse (Run 3+): slab fits in existing free bin -> no shrink, no extend.
    a.Free(slab);
    void* slab2 = a.AllocShrinkBeforeExtend(k10M, nullptr);
    EXPECT_EQ(slab2, slab);
    a.GetStats(&stats);
    EXPECT_EQ(stats.num_arena_shrinkages, 2);
    EXPECT_EQ(stats.num_arena_extensions, 1);
    EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(k10M));

    a.Free(slab2);
  }

  // 2. kNextPowerOfTwo: preserves live region 0 (e.g. weights), shrinks idle higher regions,
  //    extends exact requested size (without rounding up to next power of two), and does not inflate
  //    curr_region_allocation_bytes_ for subsequent normal allocations.
  {
    BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30, ArenaExtendStrategy::kNextPowerOfTwo,
               /*initial_chunk_size_bytes=*/1 * 1024 * 1024,
               BFCArena::DEFAULT_MAX_DEAD_BYTES_PER_CHUNK,
               /*initial_growth_chunk_size_bytes=*/2 * 1024 * 1024);
    void* weight = a.Alloc(512 * 1024);     // occupies region 0 (1M)
    void* act1 = a.Alloc(2 * 1024 * 1024);  // extends region 1 (2M)
    void* act2 = a.Alloc(4 * 1024 * 1024);  // extends region 2 (4M)
    a.Free(act1);
    a.Free(act2);

    AllocatorStats stats;
    a.GetStats(&stats);
    EXPECT_EQ(stats.num_arena_extensions, 3);
    EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>((1 + 2 + 4) * 1024 * 1024));

    // Request non-power-of-two 6M slab: should shrink 2M + 4M and extend exact 6M (not 8M).
    void* slab = a.AllocShrinkBeforeExtend(6 * 1024 * 1024, nullptr);
    ASSERT_NE(slab, nullptr);
    a.GetStats(&stats);
    EXPECT_EQ(stats.num_arena_shrinkages, 2);
    EXPECT_EQ(stats.num_arena_extensions, 2);  // region 0 (1M) + exact slab region (6M)
    EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>((1 + 6) * 1024 * 1024));

    // Subsequent regular 2M allocation (e.g. dynamic workspace) should extend by 2M, not 8M.
    void* ws = a.Alloc(2 * 1024 * 1024);
    ASSERT_NE(ws, nullptr);
    a.GetStats(&stats);
    EXPECT_EQ(stats.num_arena_extensions, 3);
    EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>((1 + 6 + 2) * 1024 * 1024));

    a.Free(ws);
    a.Free(slab);
    a.Free(weight);
  }
}

TEST(BFCArenaTest, TestAllocShrinkBeforeExtendPreservesInitialChunkWhenNoShrink) {
  constexpr int k8M = 8 * 1024 * 1024;
  constexpr int k2M = 2 * 1024 * 1024;
  constexpr size_t k1M = 1 * 1024 * 1024;
  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30, ArenaExtendStrategy::kNextPowerOfTwo,
             /*initial_chunk_size_bytes=*/k8M,
             BFCArena::DEFAULT_MAX_DEAD_BYTES_PER_CHUNK,
             /*initial_growth_chunk_size_bytes=*/k2M);

  // Exact-size extend on empty arena allocates 1M without clobbering initial_chunk_size_bytes (8M).
  void* p = a.AllocShrinkBeforeExtend(k1M, nullptr);
  ASSERT_NE(p, nullptr);
  AllocatorStats stats;
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_arena_shrinkages, 0);
  EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(k1M));

  // Next regular Alloc() still uses the preserved 8M initial chunk size (not 2M).
  void* p2 = a.Alloc(k1M);
  ASSERT_NE(p2, nullptr);
  a.GetStats(&stats);
  EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(k1M + k8M));

  a.Free(p2);
  a.Free(p);
}

TEST(BFCArenaTest, TestAllocShrinkBeforeExtendRespectsDisableAutoShrink) {
  constexpr size_t k4M = 4 * 1024 * 1024;
  constexpr size_t k10M = 10 * 1024 * 1024;

  BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1 << 30, ArenaExtendStrategy::kSameAsRequested);
  void* p1 = a.Alloc(k4M);
  void* p2 = a.Alloc(k4M);
  a.Free(p1);
  a.Free(p2);

  // Disable automatic shrinking (as graph-capture-enabled sessions do).
  a.DisableAutoShrink();

  // AllocShrinkBeforeExtend must not shrink the idle 4M regions before extending 10M.
  void* slab = a.AllocShrinkBeforeExtend(k10M, nullptr);
  ASSERT_NE(slab, nullptr);
  AllocatorStats stats;
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_arena_shrinkages, 0);
  EXPECT_EQ(stats.num_arena_extensions, 3);
  EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(2 * k4M + k10M));

  // Explicit Shrink() still reclaims idle regions.
  EXPECT_EQ(a.Shrink(), Status::OK());
  a.GetStats(&stats);
  EXPECT_EQ(stats.num_arena_shrinkages, 2);
  EXPECT_EQ(stats.num_arena_extensions, 1);
  EXPECT_EQ(stats.total_allocated_bytes, static_cast<int64_t>(k10M));

  a.Free(slab);
}

TEST(BFCArenaTest, TestExtendStrategy) {
  int64_t extend_delta_bytes = 0;
  {
    // Use kNextPowerOfTwo strategy with default extension limit: 1GB.
    BFCArena a(std::unique_ptr<IAllocator>(new CPUAllocator()), 1UL << 30, ArenaExtendStrategy::kNextPowerOfTwo);
    size_t block_size = 1 << 20;  // 1MB
    a.Alloc(block_size);
    AllocatorStats stats;
    a.GetStats(&stats);
    int64_t prev_allocated_bytes = stats.total_allocated_bytes;
    extend_delta_bytes = stats.total_allocated_bytes;
    ASSERT_EQ(extend_delta_bytes, static_cast<int64_t>(block_size));
    for (int i = 1; i < 256; ++i) {
      a.Alloc(block_size);
      a.GetStats(&stats);
      if (stats.total_allocated_bytes != prev_allocated_bytes) {
        int64_t new_delta_bytes = stats.total_allocated_bytes - prev_allocated_bytes;
        ASSERT_EQ(new_delta_bytes, 2 * extend_delta_bytes);
        extend_delta_bytes = new_delta_bytes;
        prev_allocated_bytes = stats.total_allocated_bytes;
      }
    }
  }
  int64_t extend_limit = 1 << 25;  // 32MB
  ASSERT_GT(extend_delta_bytes, extend_limit);
  extend_delta_bytes = 0;
  {
    // Use kNextPowerOfTwo strategy with much smaller extension limit: 32MB.
    OrtArenaCfg config(0, 0, -1, -1, -1, extend_limit);
    AllocatorCreationInfo device_info{
        [](OrtDevice::DeviceId) { return std::make_unique<CPUAllocator>(); },
        0, true, config};
    auto allocator = CreateAllocator(device_info);
    size_t block_size = 1 << 20;  // 1MB
    auto& a = *allocator;
    a.Alloc(block_size);
    AllocatorStats stats;
    a.GetStats(&stats);
    int64_t prev_allocated_bytes = stats.total_allocated_bytes;
    extend_delta_bytes = stats.total_allocated_bytes;
    ASSERT_EQ(extend_delta_bytes, static_cast<int64_t>(block_size));
    int reach_limit_count = 0;
    for (int i = 1; i < 256; ++i) {
      a.Alloc(block_size);
      a.GetStats(&stats);
      if (stats.total_allocated_bytes != prev_allocated_bytes) {
        int64_t new_delta_bytes = stats.total_allocated_bytes - prev_allocated_bytes;
        if (new_delta_bytes < extend_limit) {
          ASSERT_EQ(new_delta_bytes, 2 * extend_delta_bytes) << "index:" << i;
        } else {
          // The increasing of new chunk reaches the limit.
          ++reach_limit_count;
          ASSERT_EQ(new_delta_bytes, extend_limit);
        }
        extend_delta_bytes = new_delta_bytes;
        prev_allocated_bytes = stats.total_allocated_bytes;
      }
    }
    ASSERT_GT(reach_limit_count, 2);
    // It is OK to allocate more than extend_limit.
    ASSERT_NE(a.Alloc(block_size * 64), nullptr);
  }
  ASSERT_EQ(extend_delta_bytes, extend_limit);
}

}  // namespace test
}  // namespace onnxruntime
