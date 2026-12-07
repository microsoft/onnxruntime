// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#if !defined(ORT_EP_API_ADAPTER_HEADER_INCLUDED)
#error "This header should not be included directly. Include ep/adapters.h instead."
#endif

#include "core/common/status.h"

namespace onnxruntime::ep::adapter {

// Create and release any OrtStatus that crosses the ORT/plugin EP boundary through the host's OrtApi.
// A plugin can link its own copy of the internal helpers, which may use a different allocator.
inline Ort::Status InternalStatusToOrtStatus(const Status& internal_status) {
  return internal_status.IsOK()
             ? Ort::Status{nullptr}
             : Ort::Status{internal_status.ErrorMessage().c_str(), static_cast<OrtErrorCode>(internal_status.Code())};
}

inline Status OrtStatusToInternalStatus(const Ort::Status& ort_status) {
  return ort_status.IsOK()
             ? Status::OK()
             : Status{common::StatusCategory::ONNXRUNTIME,
                      static_cast<int>(ort_status.GetErrorCode()), ort_status.GetErrorMessage()};
}

}  // namespace onnxruntime::ep::adapter
