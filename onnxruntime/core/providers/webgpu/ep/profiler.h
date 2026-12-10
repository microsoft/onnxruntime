// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <chrono>

#include <gsl/util>

#include "ep/api.h"
#include "ep/common.h"
#include "core/providers/webgpu/webgpu_profiler.h"

namespace onnxruntime::webgpu::ep {

class Profiler final : public OrtEpProfilerImpl {
 public:
  explicit Profiler(WebGpuProfiler& impl) : OrtEpProfilerImpl{}, impl_{impl} {
    ort_version_supported = ORT_API_VERSION;
    Release = ReleaseImpl;
    StartProfiling = StartProfilingImpl;
    EndProfiling = EndProfilingImpl;
  }

  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(Profiler);

 private:
  static void ORT_API_CALL ReleaseImpl(OrtEpProfilerImpl* this_ptr) noexcept {
    auto* self = static_cast<Profiler*>(this_ptr);
    if (self->active_) {
      self->impl_.AbortProfiling();
    }
    delete self;
  }

  static OrtStatus* ORT_API_CALL StartProfilingImpl(
      OrtEpProfilerImpl* this_ptr, int64_t ep_profiling_start_offset_ns) noexcept {
    EXCEPTION_TO_RETURNED_STATUS_BEGIN
    auto& self = *static_cast<Profiler*>(this_ptr);
    self.start_time_ = TimePoint::clock::now() -
                       std::chrono::duration_cast<TimePoint::duration>(
                           std::chrono::nanoseconds(ep_profiling_start_offset_ns));
    self.active_ = true;
    const auto status = self.impl_.StartProfiling(self.start_time_);
    if (!status.IsOK()) {
      self.impl_.AbortProfiling();
      self.active_ = false;
      return onnxruntime::ep::Api().ort.CreateStatus(static_cast<OrtErrorCode>(status.Code()),
                                                     status.ErrorMessage().c_str());
    }
    return nullptr;
    EXCEPTION_TO_RETURNED_STATUS_END
  }

  static OrtStatus* ORT_API_CALL EndProfilingImpl(
      OrtEpProfilerImpl* this_ptr, OrtProfilingEventsContainer* events_container) noexcept {
    EXCEPTION_TO_RETURNED_STATUS_BEGIN
    auto& self = *static_cast<Profiler*>(this_ptr);
    if (!self.active_) {
      return nullptr;
    }
    auto stop = gsl::finally([&]() {
      self.impl_.AbortProfiling();
      self.active_ = false;
    });
    profiling::Events records;
    self.impl_.EndProfiling(self.start_time_, records);
    if (records.empty()) {
      return nullptr;
    }

    InlinedVector<Ort::ProfilingEvent> events;
    events.reserve(records.size());
    for (const auto& record : records) {
      InlinedVector<const char*> keys;
      InlinedVector<const char*> values;
      keys.reserve(record.args.size());
      values.reserve(record.args.size());
      for (const auto& [key, value] : record.args) {
        keys.push_back(key.c_str());
        values.push_back(value.c_str());
      }
      events.emplace_back(static_cast<OrtProfilingEventCategory>(record.cat),
                          record.pid, record.tid, record.name.c_str(), record.ts, record.dur,
                          keys.data(), values.data(), keys.size());
    }

    InlinedVector<const OrtProfilingEvent*> event_ptrs;
    event_ptrs.reserve(events.size());
    for (const auto& event : events) {
      event_ptrs.push_back(event);
    }
    return onnxruntime::ep::Api().ep.ProfilingEventsContainer_AddEvents(
        events_container, event_ptrs.data(), event_ptrs.size());
    EXCEPTION_TO_RETURNED_STATUS_END
  }

  // Session and run profiling are mutually exclusive. Both wrappers drive the
  // EP-owned profiler so inference and graph replay observe its active state.
  WebGpuProfiler& impl_;
  bool active_{false};
  TimePoint start_time_{};
};

}  // namespace onnxruntime::webgpu::ep
