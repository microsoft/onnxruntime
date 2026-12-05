// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <string>

#include "core/platform/telemetry_strings.h"
namespace onnxruntime::telemetry_internal {

// These PAL-populated fields are not needed by ORT. ext.os.locale is not populated by this SDK path.
inline constexpr std::array<const char*, 4> kSuppressedCommonContextFields{
    "AppInfo.Language",
    "UserInfo.Language",
    "UserInfo.TimeZone",
    "M365aInfo.EnrolledTenantId",
};

inline constexpr std::array<const char*, 3> kProcessInfoOnlyNetworkContextFields{
    "DeviceInfo.NetworkCost",
    "DeviceInfo.NetworkProvider",
    "DeviceInfo.NetworkType",
};

// ext.sdk.* is populated by a separate decorator. Keep it intact because epoch/sequence are
// per-event SDK ordering metadata and the public SDK has no field-level suppression control.

template <typename SemanticContext>
void SuppressUnneededCommonContext(SemanticContext& context) {
  for (const char* field : kSuppressedCommonContextFields) {
    context.SetCommonField(field, std::string{});
  }
}

template <typename SemanticContext>
void SetApplicationNameFromProcessName(SemanticContext& context, const std::string& process_name) {
  if (!process_name.empty()) {
    context.SetCommonField("AppInfo.Name", telemetry_detail::BoundedTelemetryString(process_name));
  }
}

// Identifies what a generic host (python, node, java, dotnet) runs, plus the owning OS service, on
// every event so that per-app breakdowns of any event do not depend on joining to ProcessInfo.
template <typename SemanticContext>
void SetHostIdentityContext(SemanticContext& context, const std::string& entry_point_kind,
                            const std::string& entry_point_name, const std::string& service_names) {
  if (!entry_point_kind.empty()) {
    context.SetCommonField("hostEntryPointKind", telemetry_detail::BoundedTelemetryString(entry_point_kind));
    if (!entry_point_name.empty()) {
      context.SetCommonField("hostEntryPoint", telemetry_detail::BoundedTelemetryString(entry_point_name));
    }
  }
  if (!service_names.empty()) {
    context.SetCommonField("serviceNames", telemetry_detail::BoundedTelemetryString(service_names));
  }
}

template <typename SemanticContext>
void SuppressNetworkContext(SemanticContext& context) {
  for (const char* field : kProcessInfoOnlyNetworkContextFields) {
    context.SetCommonField(field, std::string{});
  }
}

}  // namespace onnxruntime::telemetry_internal
