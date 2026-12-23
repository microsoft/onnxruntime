// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/common/spin_pause.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>

#if defined(_M_AMD64) || defined(_M_ARM64) || defined(_M_ARM64EC)
#include <intrin.h>
#endif

#if defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if defined(_M_AMD64) || defined(__x86_64__)
#include "core/common/cpuid_info.h"
#if defined(__WAITPKG__)
#include <x86intrin.h>
#endif
#endif

#if (defined(_M_AMD64) || defined(__x86_64__)) && \
    !defined(_M_ARM64EC) &&                       \
    !defined(__ANDROID__) &&                      \
    !defined(__APPLE__)
#define ORT_SPIN_PAUSE_X86_64
#if (defined(_WIN32) && !defined(__clang__)) || defined(__WAITPKG__)
#define ORT_SPIN_PAUSE_CAN_USE_TPAUSE
#endif
#endif

namespace onnxruntime {
namespace concurrency {

// Intrinsic to use in spin-loops
void SpinPause() {
#if defined(ORT_SPIN_PAUSE_X86_64)

  static const bool has_tpause = CPUIDInfo::GetCPUIDInfo().HasTPAUSE();
  if (has_tpause) {
#if defined(ORT_SPIN_PAUSE_CAN_USE_TPAUSE)
    // A longer deadline delays the wake-up of a spinning worker (5-15% slower inference after short idle gaps).
    static constexpr uint64_t kTPauseDeadlineTicks = 100;
    _tpause(0x0, __rdtsc() + kTPauseDeadlineTicks);
#else
    _mm_pause();
#endif
  } else {
    _mm_pause();
  }
#elif defined(_M_ARM64) || defined(_M_ARM64EC)
  // ARM64 hint that yields the pipeline without descheduling the thread.
  // MSVC intrinsic — GCC-style inline asm is not supported by MSVC.
  __yield();
#elif defined(__aarch64__)
  // ARM64 hint (GCC/Clang). Emitted as a non-inline asm statement so the
  // optimizer cannot elide it from the calibration loop.
  __asm__ __volatile__("yield" ::: "memory");
#elif defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  // Generic fallback: a compiler barrier. This prevents the optimizer from
  // collapsing the SpinPause() calls in the calibration loop into nothing.
  // It is intentionally much cheaper than std::this_thread::yield() so that
  // callers in worker spin loops do not pay scheduler overhead.
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

bool SpinPauseUsesTPause() {
#if defined(ORT_SPIN_PAUSE_CAN_USE_TPAUSE)
  static const bool uses_tpause = CPUIDInfo::GetCPUIDInfo().HasTPAUSE();
  return uses_tpause;
#else
  return false;
#endif
}

// Measure the average wall-clock cost of one SpinPause() call in nanoseconds.
// This is intentionally done once per process via function-local static init.
//
// Caveats (documented so callers set the right expectations):
//   * On heterogeneous architectures (Intel P/E cores, ARM big.LITTLE) the
//     calibration runs on whichever core first hits this function. Other
//     cores may see a different per-iteration cost, so any value derived
//     from this number is best-effort across worker threads.
//   * On platforms where SpinPause() has no architecture-specific pause
//     instruction we emit a compiler barrier instead, which means the
//     measured cost tracks loop + barrier overhead rather than the hardware
//     pause latency. This is still the correct quantity to use for scaling
//     an iteration count because the worker spin loop executes the same
//     SpinPause() call.
int CalibrateSpinPauseNs() {
  static const int ns_per_iter = []() {
    constexpr int kWarmupIters = 256;
    constexpr int kCalibrationIters = 1024;
    // Use a volatile sink so the optimizer cannot conclude SpinPause() is
    // side-effect-free and delete the calibration loops. This is belt-and-
    // suspenders on top of the fallback barrier inside SpinPause() above.
    [[maybe_unused]] volatile int sink = 0;
    for (int i = 0; i < kWarmupIters; i++) {
      SpinPause();
      sink = sink + 1;
    }
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalibrationIters; i++) {
      SpinPause();
      sink = sink + 1;
    }
    auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - start)
                          .count();
    return static_cast<int>(std::max<int64_t>(elapsed_ns / kCalibrationIters, 1));
  }();
  return ns_per_iter;
}

int ScaleSpinCountToPauseCost(int legacy_spin_count, double pause_ns, double spin_pause_ns) {
  if (legacy_spin_count <= 0 || !(pause_ns > 0.0) || !(spin_pause_ns > pause_ns)) {
    return legacy_spin_count;
  }
  const double scaled = static_cast<double>(legacy_spin_count) * (pause_ns / spin_pause_ns);
  return std::max(static_cast<int>(scaled + 0.5), 1);
}

#if defined(ORT_SPIN_PAUSE_CAN_USE_TPAUSE)
namespace {

void PauseInstruction() {
  _mm_pause();
}

// Mirrors the state an idle ThreadPoolTempl worker polls
struct SpinPollState {
  std::atomic<bool> done{false};
  std::atomic<int> status{0};
  std::atomic<unsigned> front{0};
  std::atomic<int> slot_state[2]{};
};

bool PollForWork(const SpinPollState& s) {
  if (s.done.load(std::memory_order_relaxed) || s.status.load(std::memory_order_relaxed) != 0) {
    return true;
  }
  const unsigned front = s.front.load(std::memory_order_relaxed);
  return s.slot_state[front & 1U].load(std::memory_order_relaxed) != 0;
}

// Time a full WorkerLoop spin iteration (three polls plus the wait call)
double MeasureSpinIterationNs(void (*fn)(), const SpinPollState& state, int iters) {
  void (*volatile call)() = fn;
  int found = 0;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; i++) {
    found += PollForWork(state);
    found += PollForWork(state);
    call();
    found += PollForWork(state);
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  [[maybe_unused]] volatile int sink = found;
  return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()) / iters;
}

}  // namespace
#endif

int DefaultSpinCount() {
  static const int spin_count = []() {
#if defined(ORT_SPIN_PAUSE_CAN_USE_TPAUSE)
    if (SpinPauseUsesTPause()) {
      constexpr auto kWarmup = std::chrono::microseconds(200);
      constexpr int kTrials = 3;
      constexpr int kPauseIters = 2048;
      constexpr int kSpinPauseIters = 256;
      constexpr double kHybridPauseWindowScale = 1.5;

      const SpinPollState state;
      const auto warmup_end = std::chrono::steady_clock::now() + kWarmup;
      while (std::chrono::steady_clock::now() < warmup_end) {
        MeasureSpinIterationNs(&PauseInstruction, state, kSpinPauseIters);
      }

      // Alternate PAUSE and TPAUSE runs so frequency changes affect both equally, and keep the
      // fastest of each.
      double pause_ns = std::numeric_limits<double>::infinity();
      double spin_pause_ns = std::numeric_limits<double>::infinity();
      for (int t = 0; t < kTrials; t++) {
        pause_ns = std::min(pause_ns, MeasureSpinIterationNs(&PauseInstruction, state, kPauseIters));
        spin_pause_ns = std::min(spin_pause_ns, MeasureSpinIterationNs(&SpinPause, state, kSpinPauseIters));
      }

      // Size window for PAUSE on E-Cores
      if (CPUIDInfo::GetCPUIDInfo().IsHybrid()) {
        pause_ns *= kHybridPauseWindowScale;
      }

      return ScaleSpinCountToPauseCost(kLegacyDefaultSpinCount, pause_ns, spin_pause_ns);
    }
#endif
    return kLegacyDefaultSpinCount;
  }();
  return spin_count;
}

}  // namespace concurrency
}  // namespace onnxruntime
