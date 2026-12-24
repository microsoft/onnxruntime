// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// The spin pool reports errors with exceptions (std::invalid_argument, std::logic_error and a try/catch around worker
// start-up), so the header cannot be compiled without exception support and this whole file is excluded from such
// builds.
#ifndef ORT_NO_EXCEPTIONS

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

// Worker threads are observed through /proc and pthread_getname_np, which Android only declares from API level 26.
#if defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>

#include <filesystem>
#include <fstream>
#include <set>
#include <system_error>
#endif

#include "contrib_ops/cuda/moe/qmoe_spin_pool.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

namespace qmoe = contrib::cuda::qmoe;

namespace {

constexpr int kSpinUs = 50;

std::unique_ptr<qmoe::SpinPool> MakePool(int threads) {
  return std::make_unique<qmoe::SpinPool>(threads, kSpinUs);
}

int64_t SumWithPool(qmoe::SpinPool& pool, ptrdiff_t count) {
  std::atomic<int64_t> sum{0};
  auto add = [&sum](ptrdiff_t index) { sum.fetch_add(index, std::memory_order_relaxed); };
  pool.ParallelFor(count, add);
  return sum.load();
}

#if defined(__linux__) && !defined(__ANDROID__)
constexpr const char* kWorkerThreadName = "qmoe-spin";
using ThreadIds = std::set<std::filesystem::path>;

// Worker threads are only observable through /proc, so tests that need the real thread count are Linux-only.
ThreadIds GetThreadIdsNamed(const std::string& name) {
  ThreadIds ids;
  std::error_code ec;
  std::filesystem::directory_iterator end;
  for (std::filesystem::directory_iterator it("/proc/self/task", ec); !ec && it != end; it.increment(ec)) {
    std::ifstream comm(it->path() / "comm");
    std::string value;
    if (comm && std::getline(comm, value) && value == name) ids.insert(it->path().filename());
  }
  EXPECT_FALSE(ec) << "Failed to enumerate /proc/self/task: " << ec.message();
  return ids;
}

// A joined thread can linger in /proc and disappear after the baseline is sampled. Ignore baseline IDs, not a count.
bool WaitForThreadCount(const ThreadIds& baseline, size_t expected) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (;;) {
    auto ids = GetThreadIdsNamed(kWorkerThreadName);
    for (const auto& id : baseline) ids.erase(id);
    if (ids.size() == expected) return true;
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}
#endif

}  // namespace

TEST(QMoESpinPoolRegistryTest, BuildsEachThreadCountOnce) {
  qmoe::SpinPoolRegistry registry;
  int builds = 0;
  auto make = [&builds](int threads) {
    ++builds;
    return MakePool(threads);
  };

  qmoe::SpinPool& first = registry.GetOrCreate(2, make);
  qmoe::SpinPool& again = registry.GetOrCreate(2, make);
  qmoe::SpinPool& other = registry.GetOrCreate(3, make);

  EXPECT_EQ(&first, &again);
  EXPECT_NE(&first, &other);
  EXPECT_EQ(first.ThreadCount(), 2);
  EXPECT_EQ(other.ThreadCount(), 3);
  EXPECT_EQ(builds, 2);
  EXPECT_EQ(registry.PoolCount(), size_t{2});
  EXPECT_EQ(SumWithPool(first, 1000), 999 * 1000 / 2);
  EXPECT_EQ(SumWithPool(other, 1000), 999 * 1000 / 2);
}

TEST(QMoESpinPoolRegistryTest, FailedFactoryLeavesRegistryUnchanged) {
  qmoe::SpinPoolRegistry registry;
  auto throwing = [](int) -> std::unique_ptr<qmoe::SpinPool> { throw std::runtime_error("no pool"); };
  auto null_pool = [](int) -> std::unique_ptr<qmoe::SpinPool> { return nullptr; };

  EXPECT_THROW(registry.GetOrCreate(2, throwing), std::runtime_error);
  EXPECT_THROW(registry.GetOrCreate(2, null_pool), std::logic_error);
  EXPECT_EQ(registry.PoolCount(), size_t{0});

  qmoe::SpinPool& pool = registry.GetOrCreate(2, MakePool);
  EXPECT_EQ(registry.PoolCount(), size_t{1});
  EXPECT_EQ(SumWithPool(pool, 100), 99 * 100 / 2);
}

TEST(QMoESpinPoolRegistryTest, ShutdownOfEmptyRegistryIsANoOp) {
  qmoe::SpinPoolRegistry registry;
  registry.Shutdown();
  registry.Shutdown();
  EXPECT_EQ(registry.PoolCount(), size_t{0});
}

TEST(QMoESpinPoolRegistryTest, ShutdownIsIdempotentAndPoolsAreRebuiltOnDemand) {
  qmoe::SpinPoolRegistry registry;
  int builds = 0;
  auto make = [&builds](int threads) {
    ++builds;
    return MakePool(threads);
  };

  EXPECT_EQ(SumWithPool(registry.GetOrCreate(3, make), 500), 499 * 500 / 2);
  EXPECT_EQ(registry.PoolCount(), size_t{1});

  registry.Shutdown();
  registry.Shutdown();
  EXPECT_EQ(registry.PoolCount(), size_t{0});

  qmoe::SpinPool& rebuilt = registry.GetOrCreate(3, make);
  EXPECT_EQ(builds, 2);
  EXPECT_EQ(rebuilt.ThreadCount(), 3);
  EXPECT_EQ(SumWithPool(rebuilt, 500), 499 * 500 / 2);
}

TEST(QMoESpinPoolRegistryTest, ShutdownRightAfterWorkDoesNotHang) {
  qmoe::SpinPoolRegistry registry;
  for (int round = 0; round < 8; ++round) {
    qmoe::SpinPool& pool = registry.GetOrCreate(4, MakePool);
    EXPECT_EQ(SumWithPool(pool, 2000), 1999 * 2000 / 2);
    registry.Shutdown();
  }
  EXPECT_EQ(registry.PoolCount(), size_t{0});
}

#if defined(__linux__) && !defined(__ANDROID__)
TEST(QMoESpinPoolRegistryTest, NameCurrentThreadSetsTheCallingThreadName) {
  char name[16] = {};
  std::thread worker([&name] {
    qmoe::NameCurrentThread("qmoe-test-name");
    ASSERT_EQ(pthread_getname_np(pthread_self(), name, sizeof(name)), 0);
  });
  worker.join();
  EXPECT_STREQ(name, "qmoe-test-name");
}

TEST(QMoESpinPoolRegistryTest, ShutdownJoinsWorkerThreads) {
  const auto baseline = GetThreadIdsNamed(kWorkerThreadName);
  qmoe::SpinPoolRegistry registry;

  // A pool with N participants owns N - 1 worker threads; the caller is the remaining participant.
  qmoe::SpinPool& pool = registry.GetOrCreate(5, MakePool);
  ASSERT_TRUE(WaitForThreadCount(baseline, 4));
  EXPECT_EQ(SumWithPool(pool, 1000), 999 * 1000 / 2);

  registry.GetOrCreate(3, MakePool);
  ASSERT_TRUE(WaitForThreadCount(baseline, 4 + 2));

  registry.Shutdown();
  ASSERT_TRUE(WaitForThreadCount(baseline, 0));

  // The threads come back with the pools.
  qmoe::SpinPool& rebuilt = registry.GetOrCreate(5, MakePool);
  ASSERT_TRUE(WaitForThreadCount(baseline, 4));
  EXPECT_EQ(SumWithPool(rebuilt, 1000), 999 * 1000 / 2);

  registry.Shutdown();
  ASSERT_TRUE(WaitForThreadCount(baseline, 0));
}

TEST(QMoESpinPoolRegistryTest, ExitedBaselineThreadsDoNotAffectWorkerCount) {
  ThreadIds baseline;
  std::thread previous_worker([&baseline] {
    qmoe::NameCurrentThread(kWorkerThreadName);
    baseline = GetThreadIdsNamed(kWorkerThreadName);
  });
  previous_worker.join();
  ASSERT_FALSE(baseline.empty());

  qmoe::SpinPoolRegistry registry;
  auto& pool = registry.GetOrCreate(5, MakePool);
  ASSERT_TRUE(WaitForThreadCount(baseline, 4));
  EXPECT_EQ(SumWithPool(pool, 1000), 999 * 1000 / 2);
  registry.Shutdown();
  ASSERT_TRUE(WaitForThreadCount(baseline, 0));
}

TEST(QMoESpinPoolRegistryTest, DestroyingTheRegistryJoinsWorkerThreads) {
  const auto baseline = GetThreadIdsNamed(kWorkerThreadName);
  {
    qmoe::SpinPoolRegistry registry;
    registry.GetOrCreate(4, MakePool);
    ASSERT_TRUE(WaitForThreadCount(baseline, 3));
  }
  ASSERT_TRUE(WaitForThreadCount(baseline, 0));
}
#endif

#if defined(_WIN32)
TEST(QMoESpinPoolRegistryTest, NameCurrentThreadSetsTheCallingThreadDescription) {
  std::wstring name;
  std::thread worker([&name] {
    qmoe::NameCurrentThread("qmoe-test-name");
    PWSTR description = nullptr;
    if (SUCCEEDED(GetThreadDescription(GetCurrentThread(), &description))) {
      name = description;
      LocalFree(description);
    }
  });
  worker.join();
  EXPECT_EQ(name, L"qmoe-test-name");
}
#endif

}  // namespace test
}  // namespace onnxruntime

#endif  // !ORT_NO_EXCEPTIONS
