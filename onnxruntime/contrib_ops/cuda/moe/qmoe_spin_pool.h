// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_IX86))
#include <intrin.h>
#endif

// CPU pinning and NUMA discovery use the Linux scheduler and sysfs interfaces. Android also defines __linux__, but its
// CPU topology belongs to the platform scheduler (ORT's posix thread pool skips affinity there as well), so pools on
// Android run unpinned.
#if defined(__linux__) && !defined(__ANDROID__)
#define QMOE_SPIN_POOL_LINUX_AFFINITY 1
#endif

#if defined(__linux__)
#include <pthread.h>
#endif

#if defined(QMOE_SPIN_POOL_LINUX_AFFINITY)
#include <fstream>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace onnxruntime::contrib::cuda::qmoe {

#if defined(QMOE_SPIN_POOL_LINUX_AFFINITY)
inline void ParseLinuxCpuRangeList(const std::string& text, std::vector<int>* out) {
  size_t pos = 0;
  while (pos < text.size()) {
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == ',')) {
      ++pos;
    }
    if (pos >= text.size()) break;
    size_t end = pos;
    while (end < text.size() && text[end] != ',' && text[end] != '\n') ++end;
    const std::string token = text.substr(pos, end - pos);
    const size_t dash = token.find('-');
    try {
      if (dash == std::string::npos) {
        out->push_back(std::stoi(token));
      } else {
        const int lo = std::stoi(token.substr(0, dash));
        const int hi = std::stoi(token.substr(dash + 1));
        for (int v = lo; v <= hi; ++v) out->push_back(v);
      }
    } catch (...) {
    }
    pos = end + 1;
  }
}

inline std::vector<int> DiscoverLinuxMemoryNodes() {
  std::vector<int> nodes;
  std::ifstream in("/sys/devices/system/node/has_memory");
  if (!in) in.open("/sys/devices/system/node/online");
  if (in) {
    std::string line;
    std::getline(in, line);
    ParseLinuxCpuRangeList(line, &nodes);
  }
  return nodes;
}

inline std::vector<cpu_set_t> DiscoverAllowedNumaNodeCpuSets() {
  std::vector<cpu_set_t> node_sets;
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(cpu_set_t), &allowed) != 0) {
    return node_sets;
  }
  const std::vector<int> nodes = DiscoverLinuxMemoryNodes();
  for (int node : nodes) {
    std::ifstream in("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    if (!in) continue;
    std::string line;
    std::getline(in, line);
    std::vector<int> cpus;
    ParseLinuxCpuRangeList(line, &cpus);
    cpu_set_t mask;
    CPU_ZERO(&mask);
    int count = 0;
    for (int cpu : cpus) {
      if (cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &allowed)) {
        CPU_SET(cpu, &mask);
        ++count;
      }
    }
    if (count > 0) {
      node_sets.push_back(mask);
    }
  }
  return node_sets;
}

// Prefer one logical CPU per physical core, alternating NUMA nodes. SMT siblings
// are appended only after all permitted physical cores have been assigned.
inline std::vector<int> NumaBalancedCpuOrder(const std::vector<cpu_set_t>& node_sets) {
  std::vector<std::vector<int>> primary(node_sets.size()), siblings(node_sets.size());
  cpu_set_t seen;
  CPU_ZERO(&seen);
  for (size_t n = 0; n < node_sets.size(); ++n) {
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &node_sets[n])) continue;
      if (CPU_ISSET(cpu, &seen)) {
        siblings[n].push_back(cpu);
        continue;
      }
      primary[n].push_back(cpu);
      CPU_SET(cpu, &seen);
      std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
      std::string line;
      std::vector<int> same_core;
      if (std::getline(in, line)) ParseLinuxCpuRangeList(line, &same_core);
      for (int sibling : same_core)
        if (sibling >= 0 && sibling < CPU_SETSIZE) CPU_SET(sibling, &seen);
    }
  }
  std::vector<int> order;
  for (const auto* sets : {&primary, &siblings}) {
    for (size_t i = 0;; ++i) {
      bool any = false;
      for (const auto& cpus : *sets) {
        if (i < cpus.size()) {
          order.push_back(cpus[i]);
          any = true;
        }
      }
      if (!any) break;
    }
  }
  return order;
}

class ScopedCpuAffinity {
 public:
  explicit ScopedCpuAffinity(int cpu) noexcept {
    if (cpu < 0 || cpu >= CPU_SETSIZE || sched_getaffinity(0, sizeof(saved_), &saved_) != 0 ||
        !CPU_ISSET(cpu, &saved_)) return;
    if (CPU_COUNT(&saved_) == 1) return;
    cpu_set_t target;
    CPU_ZERO(&target);
    CPU_SET(cpu, &target);
    restore_ = sched_setaffinity(0, sizeof(target), &target) == 0;
  }
  ~ScopedCpuAffinity() {
    if (restore_) static_cast<void>(sched_setaffinity(0, sizeof(saved_), &saved_));
  }
  ScopedCpuAffinity(const ScopedCpuAffinity&) = delete;
  ScopedCpuAffinity& operator=(const ScopedCpuAffinity&) = delete;

 private:
  cpu_set_t saved_{};
  bool restore_{};
};
#elif defined(_WIN32)
inline bool IsWinEnvEnabled(const char* name, bool default_value) noexcept {
  char buf[16]{};
  const DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
  if (n == 0 || n >= sizeof(buf)) return default_value;
  return std::strcmp(buf, "0") != 0;
}

// Opts the calling CPU expert thread (spin worker, doorbell or prefill split worker) out of EcoQoS power throttling.
inline void ConfigureWindowsCpuExpertThread() noexcept {
#if defined(PROCESS_POWER_THROTTLING_CURRENT_VERSION) && defined(PROCESS_POWER_THROTTLING_EXECUTION_SPEED)
  static std::once_flag proc_once;
  std::call_once(proc_once, []() {
    PROCESS_POWER_THROTTLING_STATE ps{};
    ps.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ps.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    ps.StateMask = 0;
    static_cast<void>(SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &ps, sizeof(ps)));
  });
#endif
#if defined(THREAD_POWER_THROTTLING_CURRENT_VERSION) && defined(THREAD_POWER_THROTTLING_EXECUTION_SPEED)
  THREAD_POWER_THROTTLING_STATE ts{};
  ts.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
  ts.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
  ts.StateMask = 0;
  static_cast<void>(SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &ts, sizeof(ts)));
#endif
}

// Whether the CPU expert threads of the process run at THREAD_PRIORITY_HIGHEST, where other threads cannot preempt them
// on their cores. It is opt-in, since raised busy-waiting threads preempt the host application's normal-priority
// threads there: ORT_QMOE_CPU_THREAD_PRIORITY=highest, or a session that asks for it (RaiseWindowsCpuExpertThreads).
// The threads serve every session, so they stay raised once any session asked.
inline std::atomic<bool>& WindowsCpuExpertThreadsRaised() noexcept {
  static std::atomic<bool> raised{[] {
    char buf[16]{};
    const DWORD n = GetEnvironmentVariableA("ORT_QMOE_CPU_THREAD_PRIORITY", buf, static_cast<DWORD>(sizeof(buf)));
    return n > 0 && n < sizeof(buf) && _stricmp(buf, "highest") == 0;
  }()};
  return raised;
}

inline void RaiseWindowsCpuExpertThreads() noexcept {
  WindowsCpuExpertThreadsRaised().store(true, std::memory_order_relaxed);
}

// Raises the calling CPU expert thread once that is asked for; `raised` is the thread's state. The threads call it
// before each job, so a session created after they started still raises them.
inline void UpdateWindowsCpuExpertThreadPriority(bool& raised) noexcept {
  if (!raised && WindowsCpuExpertThreadsRaised().load(std::memory_order_relaxed)) {
    static_cast<void>(SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST));
    raised = true;
  }
}

inline std::vector<int> DiscoverWindowsBalancedCpuOrder(int* out_l3_domains = nullptr) {
  DWORD_PTR proc_mask = 0, sys_mask = 0;
  if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) || proc_mask == 0) {
    proc_mask = ~DWORD_PTR{0};
  }

  // Discover L3 cache domains (CCDs on AMD Ryzen / NUMA clusters) in processor group 0.
  std::vector<KAFFINITY> l3_masks;
  DWORD l3_bytes = 0;
  GetLogicalProcessorInformationEx(RelationCache, nullptr, &l3_bytes);
  if (l3_bytes > 0) {
    std::vector<uint8_t> buf(l3_bytes);
    if (GetLogicalProcessorInformationEx(
            RelationCache, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &l3_bytes)) {
      size_t offset = 0;
      while (offset < l3_bytes) {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
        if (info->Size == 0) break;
        if (info->Relationship == RelationCache && info->Cache.Level == 3 && info->Cache.GroupCount >= 1 &&
            info->Cache.GroupMasks[0].Group == 0) {
          const KAFFINITY m = info->Cache.GroupMasks[0].Mask & proc_mask;
          if (m != 0 && std::find(l3_masks.begin(), l3_masks.end(), m) == l3_masks.end()) {
            l3_masks.push_back(m);
          }
        }
        offset += info->Size;
      }
    }
  }
  if (l3_masks.empty()) {
    l3_masks.push_back(proc_mask);
  }
  if (out_l3_domains) *out_l3_domains = static_cast<int>(l3_masks.size());

  // Discover physical cores (RelationProcessorCore) and separate primary hardware threads from SMT siblings.
  struct CoreCandidate {
    int bit;
    BYTE efficiency_class;
  };
  std::vector<std::vector<CoreCandidate>> domain_primary_raw(l3_masks.size());
  std::vector<std::vector<int>> domain_primary(l3_masks.size());
  std::vector<std::vector<int>> domain_siblings(l3_masks.size());
  DWORD core_bytes = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &core_bytes);
  if (core_bytes > 0) {
    std::vector<uint8_t> buf(core_bytes);
    if (GetLogicalProcessorInformationEx(
            RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &core_bytes)) {
      size_t offset = 0;
      while (offset < core_bytes) {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
        if (info->Size == 0) break;
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount >= 1 &&
            info->Processor.GroupMask[0].Group == 0) {
          const KAFFINITY mask = info->Processor.GroupMask[0].Mask & proc_mask;
          if (mask != 0) {
            size_t dom = 0;
            for (size_t d = 0; d < l3_masks.size(); ++d) {
              if ((l3_masks[d] & mask) != 0) {
                dom = d;
                break;
              }
            }
            const BYTE eff = info->Processor.EfficiencyClass;
            bool first = true;
            for (int bit = 0; bit < static_cast<int>(sizeof(KAFFINITY) * 8); ++bit) {
              if ((mask & (KAFFINITY{1} << bit)) != 0) {
                if (first) {
                  domain_primary_raw[dom].push_back({bit, eff});
                  first = false;
                } else {
                  domain_siblings[dom].push_back(bit);
                }
              }
            }
          }
        }
        offset += info->Size;
      }
    }
  }

  // Reserve physical core 0 of domain 0 (used by the main CUDA/WaitCycle thread) for last among primary cores,
  // and place higher EfficiencyClass cores (Intel P-cores) ahead of lower EfficiencyClass cores (E-cores).
  for (size_t d = 0; d < domain_primary_raw.size(); ++d) {
    auto& raw = domain_primary_raw[d];
    const bool has_reserved_core0 = (d == 0 && raw.size() > 1);
    CoreCandidate reserved_core0{};
    if (has_reserved_core0) {
      reserved_core0 = raw.front();
      raw.erase(raw.begin());
    }
    std::stable_sort(raw.begin(), raw.end(), [](const CoreCandidate& a, const CoreCandidate& b) {
      return a.efficiency_class > b.efficiency_class;
    });
    domain_primary[d].reserve(raw.size() + (has_reserved_core0 ? 1u : 0u));
    for (const auto& c : raw) domain_primary[d].push_back(c.bit);
    if (has_reserved_core0) domain_primary[d].push_back(reserved_core0.bit);
  }

  std::vector<int> order;
  for (const auto* sets : {&domain_primary, &domain_siblings}) {
    for (size_t i = 0;; ++i) {
      bool any = false;
      for (const auto& cpus : *sets) {
        if (i < cpus.size()) {
          order.push_back(cpus[i]);
          any = true;
        }
      }
      if (!any) break;
    }
  }
  return order;
}
#endif

inline int DiscoverPhysicalCoreCount() {
#if defined(QMOE_SPIN_POOL_LINUX_AFFINITY)
  const auto node_sets = DiscoverAllowedNumaNodeCpuSets();
  cpu_set_t seen;
  CPU_ZERO(&seen);
  int physical_cores = 0;
  for (size_t n = 0; n < node_sets.size(); ++n) {
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &node_sets[n]) || CPU_ISSET(cpu, &seen)) continue;
      ++physical_cores;
      CPU_SET(cpu, &seen);
      std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
      std::string line;
      std::vector<int> same_core;
      if (std::getline(in, line)) ParseLinuxCpuRangeList(line, &same_core);
      for (int sibling : same_core) {
        if (sibling >= 0 && sibling < CPU_SETSIZE) CPU_SET(sibling, &seen);
      }
    }
  }
  if (physical_cores > 0) return physical_cores;
#elif defined(_WIN32)
  DWORD_PTR proc_mask = 0, sys_mask = 0;
  if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) || proc_mask == 0) {
    proc_mask = ~DWORD_PTR{0};
  }
  DWORD core_bytes = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &core_bytes);
  if (core_bytes > 0) {
    std::vector<uint8_t> buf(core_bytes);
    if (GetLogicalProcessorInformationEx(
            RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &core_bytes)) {
      int physical_cores = 0;
      size_t offset = 0;
      while (offset < core_bytes) {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
        if (info->Size == 0) break;
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount >= 1 &&
            info->Processor.GroupMask[0].Group == 0 && (info->Processor.GroupMask[0].Mask & proc_mask) != 0) {
          ++physical_cores;
        }
        offset += info->Size;
      }
      if (physical_cores > 0) {
        return (physical_cores >= 8) ? (physical_cores - 1) : physical_cores;
      }
    }
  }
#endif
  return std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 2);
}

inline size_t SpinPoolBatchSize(size_t count, size_t threads, size_t requested) {
  return std::min(requested, std::max(size_t{1}, count / threads));
}

// Names the calling thread so QMoE background threads can be told apart in debuggers and in
// /proc/<pid>/task/*/comm. Linux limits a name to 15 characters; best effort elsewhere.
inline void NameCurrentThread(const char* name) noexcept {
#if defined(__linux__)
  static_cast<void>(pthread_setname_np(pthread_self(), name));
#elif defined(_WIN32)
  // SetThreadDescription needs Windows 10 1607, so it is looked up; earlier systems keep the thread unnamed.
  using SetThreadDescriptionFn = HRESULT(WINAPI*)(HANDLE, PCWSTR);
  static const auto set_description = reinterpret_cast<SetThreadDescriptionFn>(
      GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription"));
  if (set_description == nullptr) return;
  wchar_t wide[32]{};
  for (size_t i = 0; i + 1 < std::size(wide) && name[i] != '\0'; ++i) wide[i] = static_cast<wchar_t>(name[i]);
  static_cast<void>(set_description(GetCurrentThread(), wide));
#else
  static_cast<void>(name);
#endif
}

// Unified bounded CPU expert service (v3 Section 8.3 / F9).
// Used by both synchronous and asynchronous (Option A stream callback) execution paths.
// Generation-tagged claims prevent late workers from executing a later job with stale metadata.
class SpinPool final {
 public:
  explicit SpinPool(int threads, int spin_us = 2000) : spin_us_(spin_us) {
    if (threads < 1) throw std::invalid_argument("QMoE pool threads must be positive.");
#if defined(QMOE_SPIN_POOL_LINUX_AFFINITY)
    const char* pin_env = std::getenv("ORT_QMOE_NUMA_PIN_WORKERS");
    const bool enable_pin = (pin_env == nullptr || std::strcmp(pin_env, "0") != 0);
    if (enable_pin) {
      node_masks_ = DiscoverAllowedNumaNodeCpuSets();
      worker_cpus_ = NumaBalancedCpuOrder(node_masks_);
    }
    numa_node_count_ = static_cast<int>(node_masks_.size());
    if (const char* log = std::getenv("ORT_QMOE_NUMA_DIAGNOSTICS"); log && std::strcmp(log, "0") != 0) {
      std::string cpus;
      for (int i = 0; i < threads; ++i) {
        if (i > 0) cpus += ',';
        cpus += std::to_string(CpuForWorker(i));
      }
      std::fprintf(stderr, "[QMoE NUMA] pool_threads=%d nodes=%d caller_then_worker_cpus=%s\n",
                   threads, numa_node_count_, cpus.c_str());
    }
#elif defined(_WIN32)
    const bool enable_pin = IsWinEnvEnabled("ORT_QMOE_NUMA_PIN_WORKERS", true);
    if (enable_pin) {
      worker_cpus_ = DiscoverWindowsBalancedCpuOrder(&numa_node_count_);
    }
    if (IsWinEnvEnabled("ORT_QMOE_NUMA_DIAGNOSTICS", false)) {
      std::string cpus;
      for (int i = 0; i < threads; ++i) {
        if (i > 0) cpus += ',';
        cpus += std::to_string(CpuForWorker(i));
      }
      std::fprintf(stderr, "[QMoE WinCCD] pool_threads=%d l3_domains=%d caller_then_worker_cpus=%s\n",
                   threads, numa_node_count_, cpus.c_str());
    }
#endif
    try {
      for (int worker = 1; worker < threads; ++worker) {
        workers_.emplace_back([this, worker] { Loop(worker); });
      }
    } catch (...) {
      stop_.store(true);
      {
        std::lock_guard<std::mutex> lock(sleep_mutex_);
        wake_.notify_all();
      }
      for (auto& worker : workers_) {
        if (worker.joinable()) worker.join();
      }
      throw;
    }
  }

  ~SpinPool() {
    stop_.store(true);
    {
      std::lock_guard<std::mutex> lock(sleep_mutex_);
      wake_.notify_all();
    }
    for (auto& worker : workers_) worker.join();
  }

  void SetSpinDurationUs(int spin_us) noexcept {
    spin_us_.store(std::max(0, spin_us), std::memory_order_relaxed);
  }

  int SpinDurationUs() const noexcept {
    return spin_us_.load(std::memory_order_relaxed);
  }

  int ThreadCount() const noexcept {
    return static_cast<int>(workers_.size()) + 1;
  }

  int NumaNodeCount() const noexcept {
    return numa_node_count_;
  }

  int PinnedWorkerCount() const noexcept {
    return pinned_workers_.load(std::memory_order_acquire);
  }

  int CpuForWorker(int worker) const noexcept {
#if defined(QMOE_SPIN_POOL_LINUX_AFFINITY) || defined(_WIN32)
    return worker >= 0 && static_cast<size_t>(worker) < worker_cpus_.size() ? worker_cpus_[worker] : -1;
#else
    (void)worker;
    return -1;
#endif
  }

  int AffinityFailures() const noexcept { return affinity_failures_.load(std::memory_order_acquire); }

  template <typename Function>
  void ParallelFor(ptrdiff_t count, Function& function, int batch = 1) {
    if (count < 0 || batch < 1 || batch > 16) throw std::invalid_argument("Invalid QMoE pool job/batch.");
    Run(static_cast<size_t>(count), [](void* data, size_t task) { (*static_cast<Function*>(data))(static_cast<ptrdiff_t>(task)); }, &function, static_cast<size_t>(batch));
  }

 private:
  static constexpr uint64_t kFieldBits = 20;
  static constexpr uint64_t kFieldMask = (uint64_t{1} << kFieldBits) - 1;

  static uint64_t Pack(uint64_t generation, uint64_t count, uint64_t next) {
    return (generation << (2 * kFieldBits)) | (count << kFieldBits) | next;
  }
  static bool HasWork(uint64_t ticket) { return (ticket & kFieldMask) < ((ticket >> kFieldBits) & kFieldMask); }

  void Run(size_t count, void (*function)(void*, size_t), void* data, size_t requested_batch) {
    if (count == 0) return;
#if defined(QMOE_SPIN_POOL_LINUX_AFFINITY)
    // The submitting thread participates as worker zero; restore arbitrary ORT
    // callers' affinity when the job ends instead of permanently pinning them.
    ScopedCpuAffinity caller_affinity(CpuForWorker(0));
#endif
    if (workers_.empty() || count > kFieldMask) {
      for (size_t task = 0; task < count; ++task) function(data, task);
      return;
    }
    std::lock_guard<std::mutex> serial(call_mutex_);
    function_ = function;
    data_ = data;
    batch_atomic_.store(SpinPoolBatchSize(count, workers_.size() + 1, requested_batch), std::memory_order_relaxed);
    completed_.store(0, std::memory_order_relaxed);
    ++generation_;
    ticket_.store(Pack(generation_, count, 0), std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lock(sleep_mutex_);
      wake_.notify_all();
    }
    RunTasks();
    while (completed_.load(std::memory_order_acquire) != count) Pause();
  }

  void RunTasks() {
    uint64_t ticket = ticket_.load(std::memory_order_acquire);
    while (HasWork(ticket)) {
      const uint64_t next = ticket & kFieldMask;
      const uint64_t count = (ticket >> kFieldBits) & kFieldMask;
      const uint64_t batch = std::min(count - next, batch_atomic_.load(std::memory_order_relaxed));
      if (ticket_.compare_exchange_weak(ticket, ticket + batch, std::memory_order_acq_rel, std::memory_order_acquire)) {
        for (uint64_t offset = 0; offset < batch; ++offset) function_(data_, static_cast<size_t>(next + offset));
        completed_.fetch_add(static_cast<size_t>(batch), std::memory_order_release);
        ticket = ticket_.load(std::memory_order_acquire);
      }
    }
  }

  static void Pause() {
#if defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#elif defined(__aarch64__) && defined(__GNUC__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
  }

  void Loop(int worker_idx) {
    NameCurrentThread("qmoe-spin");
#if defined(QMOE_SPIN_POOL_LINUX_AFFINITY)
    const int cpu = CpuForWorker(worker_idx);
    if (cpu >= 0) {
      cpu_set_t mask;
      CPU_ZERO(&mask);
      CPU_SET(cpu, &mask);
      if (sched_setaffinity(0, sizeof(mask), &mask) == 0) {
        pinned_workers_.fetch_add(1, std::memory_order_release);
      } else {
        affinity_failures_.fetch_add(1, std::memory_order_release);
      }
    }
#elif defined(_WIN32)
    ConfigureWindowsCpuExpertThread();
    bool raised_priority = false;
    const int cpu = CpuForWorker(worker_idx);
    if (cpu >= 0 && cpu < static_cast<int>(sizeof(DWORD_PTR) * 8)) {
      if (SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu) != 0) {
        pinned_workers_.fetch_add(1, std::memory_order_release);
      } else {
        affinity_failures_.fetch_add(1, std::memory_order_release);
      }
    }
#else
    (void)worker_idx;
#endif
    while (!stop_.load(std::memory_order_relaxed)) {
#if defined(_WIN32) && !defined(QMOE_SPIN_POOL_LINUX_AFFINITY)
      UpdateWindowsCpuExpertThreadPriority(raised_priority);
#endif
      RunTasks();
      auto idle_since = std::chrono::steady_clock::now();
      for (uint32_t spins = 1; !stop_.load(std::memory_order_relaxed); ++spins) {
        if (HasWork(ticket_.load(std::memory_order_acquire))) break;
        Pause();
        const int cur_spin_us = spin_us_.load(std::memory_order_relaxed);
        if ((spins & 0x3ff) == 0 &&
            std::chrono::steady_clock::now() - idle_since > std::chrono::microseconds(cur_spin_us)) {
          std::unique_lock<std::mutex> lock(sleep_mutex_);
          sleepers_.fetch_add(1, std::memory_order_seq_cst);
          wake_.wait(lock, [this] { return stop_.load() || HasWork(ticket_.load(std::memory_order_seq_cst)); });
          sleepers_.fetch_sub(1, std::memory_order_seq_cst);
          idle_since = std::chrono::steady_clock::now();
        }
      }
    }
  }

  std::atomic<int> spin_us_{2000};
  int numa_node_count_{0};
  std::atomic<int> pinned_workers_{0};
  std::atomic<int> affinity_failures_{0};
#if defined(QMOE_SPIN_POOL_LINUX_AFFINITY)
  std::vector<cpu_set_t> node_masks_;
  std::vector<int> worker_cpus_;
#elif defined(_WIN32)
  std::vector<int> worker_cpus_;
#endif
  std::vector<std::thread> workers_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> ticket_{0};
  std::atomic<size_t> completed_{0};
  std::atomic<int> sleepers_{0};
  std::atomic<uint64_t> batch_atomic_{1};
  std::mutex call_mutex_;
  std::mutex sleep_mutex_;
  std::condition_variable wake_;
  uint64_t generation_ = 0;
  void (*function_)(void*, size_t) = nullptr;
  void* data_ = nullptr;
};

// Pools shared by every QMoE kernel of the process, keyed by participant count. They are created on first use and
// stopped only by Shutdown(). Provider teardown calls it explicitly: a pool destroyed by a static destructor joins its
// workers while the Windows loader lock is held during FreeLibrary, and a thread cannot exit without that lock.
class SpinPoolRegistry final {
 public:
  // Returns the pool with `threads` participants, building it with `make(threads)` (which must return a non-null
  // std::unique_ptr<SpinPool>) when absent. A factory that throws leaves the registry unchanged.
  template <typename MakePool>
  SpinPool& GetOrCreate(int threads, MakePool&& make) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = pools_.find(threads);
    if (it == pools_.end()) {
      std::unique_ptr<SpinPool> pool = make(threads);
      if (!pool) throw std::logic_error("QMoE pool factory returned no pool.");
      it = pools_.emplace(threads, std::move(pool)).first;
    }
    return *it->second;
  }

  // The pool with `threads` participants, or nullptr when it has not been built.
  SpinPool* Find(int threads) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = pools_.find(threads);
    return it == pools_.end() ? nullptr : it->second.get();
  }

  // Stops and joins every pool; callers must guarantee that none is in use. Pools are rebuilt on demand afterwards.
  void Shutdown() noexcept {
    std::unordered_map<int, std::unique_ptr<SpinPool>> retired;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      retired.swap(pools_);
    }
    // Joined outside the lock so an exiting worker never contends with the registry mutex.
    retired.clear();
  }

  size_t PoolCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pools_.size();
  }

 private:
  mutable std::mutex mutex_;
  std::unordered_map<int, std::unique_ptr<SpinPool>> pools_;
};

// Host CPU budget group coordinating SpinPool spin policy across prefill/embedding/Engram and decode phases (v3 Section 8.3 / F9).
class CpuBudgetGroup final {
 public:
  enum class Phase : int {
    kDecode = 0,
    kPrefillOrAux = 1,
  };

  static CpuBudgetGroup& Default() {
    static CpuBudgetGroup instance;
    return instance;
  }

  void ConfigureDecodeSpinUs(int spin_us) noexcept {
    decode_spin_us_.store(std::max(0, spin_us), std::memory_order_relaxed);
  }

  void EnterPrefillOrAuxPhase(SpinPool* pool) noexcept {
    active_phase_.store(static_cast<int>(Phase::kPrefillOrAux), std::memory_order_release);
    if (pool) {
      pool->SetSpinDurationUs(0);
    }
  }

  void EnterDecodePhase(SpinPool* pool) noexcept {
    active_phase_.store(static_cast<int>(Phase::kDecode), std::memory_order_release);
    if (pool) {
      pool->SetSpinDurationUs(decode_spin_us_.load(std::memory_order_relaxed));
    }
  }

  Phase CurrentPhase() const noexcept {
    return static_cast<Phase>(active_phase_.load(std::memory_order_acquire));
  }

 private:
  std::atomic<int> decode_spin_us_{2000};
  std::atomic<int> active_phase_{static_cast<int>(Phase::kDecode)};
};

}  // namespace onnxruntime::contrib::cuda::qmoe

#undef QMOE_SPIN_POOL_LINUX_AFFINITY
