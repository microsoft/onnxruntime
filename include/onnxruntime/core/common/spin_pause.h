// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

namespace onnxruntime {
namespace concurrency {

// Default worker spin budget, in PAUSE instructions.
static constexpr int kLegacyDefaultSpinCount = 1 << 20;

// Intrinsic to use in spin-loops
void SpinPause();

// True when SpinPause() waits with TPAUSE rather than PAUSE on CPU.
bool SpinPauseUsesTPause();

// Measure the average duration of a single SpinPause() call in nanoseconds.
// Runs exactly once per process (thread-safe via function-local static init).
// Used to convert a user-specified spin duration in microseconds into an
// iteration count, avoiding clock reads in the hot spin loop.
int CalibrateSpinPauseNs();

// Number of SpinPause() calls that last as long as kLegacyDefaultSpinCount PAUSE instructions.
// Calibrated once per process when SpinPause() uses TPAUSE; otherwise kLegacyDefaultSpinCount.
int DefaultSpinCount();

// Converts a budget of PAUSE instructions to the number of SpinPause() calls that fill the same time.
// Exposed for testing.
int ScaleSpinCountToPauseCost(int legacy_spin_count, double pause_ns, double spin_pause_ns);

}  // namespace concurrency
}  // namespace onnxruntime
