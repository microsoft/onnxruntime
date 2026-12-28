// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#if !defined(ORT_EP_API_ADAPTER_HEADER_INCLUDED)
#error "This header should not be included directly. Include ep/adapters.h instead."
#endif

#include "core/common/status.h"

// Helpers for converting between `OrtStatus` and `onnxruntime::Status` using public ORT APIs.
//
// IMPORTANT: Plugin EP code, including code shared with ORT, must use the public ORT API to create and release any
// `OrtStatus` that crosses the ORT/plugin boundary.

namespace onnxruntime::ep::adapter {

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
