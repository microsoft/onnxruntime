// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Result ring bound by the caller of a Run for com.microsoft::SpeculativePrefixCommit.
//
// The operator publishes records to a host-visible ring. The ring is identified by the run config entry
// ep.cuda.speculative_result_ring: "<address>:<bytes>", both decimal, where address is the 8-byte aligned device
// address of the ring allocation and bytes is its size. The address and record count that the graph passes in the
// `ptrs` input must describe a ring that lies entirely within this allocation; otherwise the request is muted and the
// ring is not written. Without the entry no ring writes are performed.
//
// The entry applies to the Run on the thread that runs it. A CUDA graph captured by that Run keeps the bound range,
// so the caller keeps the allocation valid for as long as it may replay the graph.
#pragma once

#include <charconv>
#include <cstdint>
#include <string>
#include <system_error>

namespace onnxruntime::cuda {

inline constexpr const char* kSpeculativeResultRingRunConfig = "ep.cuda.speculative_result_ring";

struct SpeculativeResultRing {
  int64_t address{0};
  int64_t bytes{0};
};

// Parses "<address>:<bytes>". Returns false and sets `error` when the value is malformed.
inline bool ParseSpeculativeResultRing(const std::string& value, SpeculativeResultRing& out, std::string& error) {
  const char* const first = value.data();
  const char* const last = first + value.size();
  int64_t address = 0;
  int64_t bytes = 0;
  const auto address_result = std::from_chars(first, last, address);
  bool ok = address_result.ec == std::errc() && address_result.ptr != last && *address_result.ptr == ':';
  if (ok) {
    const auto bytes_result = std::from_chars(address_result.ptr + 1, last, bytes);
    ok = bytes_result.ec == std::errc() && bytes_result.ptr == last;
  }
  ok = ok && address > 0 && address % static_cast<int64_t>(alignof(int64_t)) == 0 && bytes > 0 &&
       bytes <= INT64_MAX - address;
  if (!ok) {
    error = std::string("Run config entry '") + kSpeculativeResultRingRunConfig +
            "' must be '<address>:<bytes>' with a positive 8-byte aligned decimal device address and a positive "
            "decimal size, got '" +
            value + "'.";
    return false;
  }
  out.address = address;
  out.bytes = bytes;
  return true;
}

// The ring bound by the Run executing on the calling thread; zero when none. The execution provider sets it when a Run
// starts and clears it when a Run starts or ends.
inline SpeculativeResultRing& ThreadSpeculativeResultRing() noexcept {
  thread_local SpeculativeResultRing ring{};
  return ring;
}

}  // namespace onnxruntime::cuda
