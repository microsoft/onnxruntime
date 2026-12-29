// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>
#include <gsl/gsl>
#include <memory>
#include <string_view>
#include <vector>
#include "core/common/common.h"
#include "core/session/onnxruntime_c_api.h"

onnxruntime::common::Status CopyStringToOutputArg(std::string_view str, const char* err_msg, char* out, size_t* size);

struct OrtSessionOptions;
struct OrtStatus;
struct OrtPrepackedWeightsContainer;
struct OrtDevice;
namespace onnxruntime {
class InferenceSession;
class ModelCompilationOptions;
}  // namespace onnxruntime

#if !defined(ORT_MINIMAL_BUILD)
namespace onnxruntime {
class Environment;
class EpLibrary;
class EpFactoryInternal;
class IExecutionProvider;
class ModelPackageComponentContext;
struct IExecutionProviderFactory;
struct SessionOptions;
struct VariantSelectionEpInfo;
}  // namespace onnxruntime
#endif  // !defined(ORT_MINIMAL_BUILD)

OrtStatus* CreateSessionAndLoadModel(_In_ const OrtSessionOptions* options,
                                     _In_ const OrtEnv* env,
                                     _In_opt_z_ const ORTCHAR_T* model_path,
                                     _In_opt_ const void* model_data,
                                     size_t model_data_length,
                                     std::unique_ptr<onnxruntime::InferenceSession>& sess);

OrtStatus* InitializeSession(_In_ const OrtSessionOptions* options,
                             _In_ onnxruntime::InferenceSession& sess,
                             _Inout_opt_ OrtPrepackedWeightsContainer* prepacked_weights_container = nullptr);

#if !defined(ORT_MINIMAL_BUILD)
namespace onnxruntime {

/// <summary>
/// Compiles an ONNX model into a model with EPContext nodes. Each EPContext node represents a subgraph compiled for
/// a specific execution provider.
/// </summary>
/// <param name="env">A reference to the Environment instance.</param>
/// <param name="model_compile_options">An object specifying the compilation options.</param>
/// <returns>A Status indicating an error or success.</returns>
Status CompileModel(const Environment& env, const ModelCompilationOptions& model_compile_options);

// load a library that is added using RegisterExecutionProviderLibrary.
// infer whether it's a provider bridge library or plugin library
Status LoadPluginOrProviderBridge(const std::string& registration_name,
                                  const ORTCHAR_T* library_path,
                                  std::unique_ptr<EpLibrary>& ep_library,
                                  std::vector<EpFactoryInternal*>& internal_factories);

// Creates an IExecutionProviderFactory instance for a list of OrtEpDevices that all refer to the same EP.
Status CreateIExecutionProviderFactoryForEpDevices(const Environment& env,
                                                   gsl::span<const OrtEpDevice* const> ep_devices,
                                                   /*output*/ std::unique_ptr<IExecutionProviderFactory>& out);

// Adds provider options to the OrtSessionOptions configuration.
Status AddEpOptionsToSessionOptions(gsl::span<const OrtEpDevice* const> ep_devices,
                                    gsl::span<const char* const> ep_options_keys,
                                    gsl::span<const char* const> ep_options_vals,
                                    SessionOptions& session_options);

// Adss EP specific custom domains to the OrtSessionOptions configuration.
Status AddEpCustomDomainsToSessionOptions(gsl::span<const OrtEpDevice* const> ep_devices,
                                          OrtSessionOptions& ort_session_options);

// Builds VariantSelectionEpInfo entries from already-created IExecutionProvider instances.
// Same logic used by the standard CreateSession path for model package workflows; exposed so
// the model package API can pre-resolve EP selection (see ModelPackageOptions::ResolveEpSelection).
//
/// Constraints (matching the standard path):
//   - One entry per non-null provider, in provider order, which determines EP priority for variant selection.
//   - All devices in an entry belong to the same EP.
//   - provider_factories is either empty or holds the factory that created each provider, in the same order.
//     If factories are provided, each output entry keeps a shared pointer to its provider's factory.
Status GetVariantSelectionEpInfo(gsl::span<const std::unique_ptr<IExecutionProvider>> provider_list,
                                 gsl::span<const std::shared_ptr<IExecutionProviderFactory>> provider_factories,
                                 std::vector<VariantSelectionEpInfo>& ep_infos);

// Logs available environment EP devices and the EPs captured for variant selection. Informational only.
Status PrintAvailableAndSelectedEpInfos(const Environment& env,
                                        std::vector<VariantSelectionEpInfo>& ep_infos);

// Returns the OrtEpDevice for a session input or output that is consumed or produced by a node assigned to the EP
// `ep_type`, or nullptr if there is none.
//   - `ep` is the session's execution provider for `ep_type`.
//   - `environment_ep_devices` are the environment's OrtEpDevice instances. They are used, filtered by EP name, if
//     `ep` was created without selected OrtEpDevice instances.
//   - `value_location` is the planned location of the value.
// Prefers the OrtEpDevice whose memory is on the value's device, then the one whose memory is on the EP's default
// device, then the first one. Plain CPU memory (no vendor) does not identify a device, so it is not matched.
const OrtEpDevice* GetEpDeviceForSessionValue(const IExecutionProvider* ep, std::string_view ep_type,
                                              gsl::span<const OrtEpDevice* const> environment_ep_devices,
                                              const OrtDevice& value_location);

// Create session for model package workflow.
OrtStatus* CreateSessionForModelPackage(
    _In_ const OrtSessionOptions* options,
    const onnxruntime::Environment& env,
    const std::filesystem::path& selected_model_path,
    onnxruntime::ModelPackageComponentContext& model_package_context,
    std::unique_ptr<onnxruntime::InferenceSession>& sess);

}  // namespace onnxruntime
#endif  // !defined(ORT_MINIMAL_BUILD)
