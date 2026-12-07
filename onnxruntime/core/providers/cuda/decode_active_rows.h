// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Active rows of a captured decode verify window.
//
// A speculative decoder verifies a fixed window of draft rows with one captured CUDA graph, but may decide before each
// replay that only the first rows can be accepted. The Run that captures the window passes the run config entry
// ep.cuda.decode_active_rows_ptr: the device address, in decimal, of an int64 word that holds that row count. The
// GatedDeltaNet, PackedSparseAttentionIndexer, DynamicSparseAttention, MoEPacked and QMoE offload kernels captured by
// that Run read the word on every replay and skip the later rows; a value that is not in [1, rows) keeps every row. The
// rows after the active count are left unspecified, except where an op documents otherwise.
//
// The entry applies only to the capturing Run on the thread that runs it, so other sessions, other Runs and eager Runs
// of the same session compute every row. The captured graphs keep reading the word, so the caller keeps it valid for
// as long as it may replay them, like any buffer bound to those graphs.
#pragma once

#include <cuda_runtime_api.h>

#include <charconv>
#include <cstdint>
#include <string>
#include <system_error>

namespace onnxruntime::cuda {

inline constexpr const char* kDecodeActiveRowsRunConfig = "ep.cuda.decode_active_rows_ptr";

// Parses the entry: a decimal address of an 8-byte aligned word, or 0 for none. Returns false and sets `error` when
// the value is malformed.
inline bool ParseDecodeActiveRowsAddress(const std::string& value, const int64_t*& out, std::string& error) {
  uintptr_t address = 0;
  const char* const first = value.data();
  const char* const last = first + value.size();
  const auto result = std::from_chars(first, last, address);
  if (value.empty() || result.ec != std::errc() || result.ptr != last || address % alignof(int64_t) != 0) {
    error = std::string("Run config entry '") + kDecodeActiveRowsRunConfig +
            "' must be the decimal address of an 8-byte aligned int64 device word, got '" + value + "'.";
    return false;
  }
  out = reinterpret_cast<const int64_t*>(address);
  return true;
}

// The word of the Run that is capturing a CUDA graph on the calling thread, or null. The execution provider sets it
// when a Run that carries the entry begins to capture, and clears it when a Run starts or ends.
inline const int64_t*& ThreadCaptureDecodeActiveRows() noexcept {
  thread_local const int64_t* word = nullptr;
  return word;
}

// The word for a kernel launched on `stream`: null unless the calling thread's Run is capturing `stream`.
inline const int64_t* CapturedDecodeActiveRows(cudaStream_t stream) noexcept {
  const int64_t* word = ThreadCaptureDecodeActiveRows();
  if (word == nullptr || stream == nullptr) return nullptr;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return nullptr;
  }
  return capture == cudaStreamCaptureStatusActive ? word : nullptr;
}

}  // namespace onnxruntime::cuda
