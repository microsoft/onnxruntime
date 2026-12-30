// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/session/plugin_ep/ep_plugin_provider_interfaces.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <condition_variable>
#include <functional>
#include <gsl/gsl>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>
#include "core/framework/allocator.h"
#include "core/framework/compute_capability.h"
#include "core/framework/ep_context_options.h"
#include "core/framework/error_code_helper.h"
#include "core/framework/external_data_loader.h"
#include "core/framework/external_data_loader_thread_pool.h"
#include "core/framework/plugin_data_transfer.h"
#include "core/framework/plugin_ep_stream.h"
#include "core/framework/tensor_external_data_info.h"
#include "core/framework/resource_accountant.h"
#include "core/framework/tensor.h"
#include "core/common/inlined_containers.h"
#include <limits>

#include "core/graph/constants.h"
#include "core/graph/ep_api_types.h"
#include "core/graph/model_editor_api_types.h"
#include "core/session/abi_devices.h"
#include "core/session/abi_ep_types.h"
#include "core/session/abi_key_value_pairs.h"
#include "core/session/abi_logger.h"
#include "core/session/abi_session_options_impl.h"
#include "core/session/allocator_adapters.h"
#include "core/session/plugin_ep/ep_allocator_utils.h"
#include "core/session/plugin_ep/ep_kernel_registration.h"
#include "core/session/plugin_ep/ep_event_profiling.h"
#include "core/session/ort_apis.h"
#include "core/session/onnxruntime_ep_device_ep_metadata_keys.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "core/platform/env.h"
#include "core/providers/partitioning_utils.h"

namespace onnxruntime {

namespace {
// Parses a value of the "weightless_supported_modes" or "weightless_support" EP metadata entry `key`.
// Returns std::nullopt for values this version of ORT does not recognize. "weightless_support" only allows the values
// defined in version 1.29, so "all_or_external_only" is only recognized in "weightless_supported_modes".
std::optional<OrtWeightlessSupport> ParseWeightlessSupportEpMetadata(std::string_view key, const std::string& value) {
  if (value == "none") {
    return OrtWeightlessSupport_NONE;
  }
  if (value == "external_only") {
    return OrtWeightlessSupport_EXTERNAL_ONLY;
  }
  if (value == "all") {
    return OrtWeightlessSupport_ALL;
  }
  if (value == "all_or_external_only" && key == kOrtEpDevice_EpMetadataKey_WeightlessSupportedModes) {
    return OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY;
  }

  return std::nullopt;
}

// Returns the EP metadata spelling of an OrtWeightlessSupport value, for messages.
std::string WeightlessSupportToString(OrtWeightlessSupport support) {
  switch (support) {
    case OrtWeightlessSupport_NONE:
      return "none";
    case OrtWeightlessSupport_EXTERNAL_ONLY:
      return "external_only";
    case OrtWeightlessSupport_ALL:
      return "all";
    case OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY:
      return "all_or_external_only";
    default:
      return "unknown (" + std::to_string(static_cast<int>(support)) + ")";
  }
}

// Returns true if an EP that reports `support` supports the weightless mode `mode` requested by the app.
// Unrecognized values of `support` support no mode.
bool WeightlessSupportIncludesMode(OrtWeightlessSupport support, OrtWeightlessSupport mode) {
  switch (support) {
    case OrtWeightlessSupport_EXTERNAL_ONLY:
      return mode == OrtWeightlessSupport_EXTERNAL_ONLY;
    case OrtWeightlessSupport_ALL:
      return mode == OrtWeightlessSupport_ALL;
    case OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY:
      return mode == OrtWeightlessSupport_EXTERNAL_ONLY || mode == OrtWeightlessSupport_ALL;
    default:
      return false;
  }
}

std::string DescribeEpDevice(const OrtEpDevice& ep_device) {
  return ep_device.device != nullptr ? ep_device.device->ToString() : std::string("unknown device");
}

// The weightless support an OrtEpDevice reports in its EP metadata.
struct EpDeviceWeightlessSupport {
  std::string description;                      // The metadata entry, for messages.
  std::optional<OrtWeightlessSupport> support;  // std::nullopt if the value is not recognized.
};

// Gets the weightless support an OrtEpDevice reports in its EP metadata. "weightless_supported_modes" takes
// precedence over "weightless_support". If neither is present, the EP does not support weightless mode on the device.
EpDeviceWeightlessSupport GetEpDeviceWeightlessSupport(const OrtEpDevice& ep_device) {
  const auto& ep_metadata = ep_device.ep_metadata.Entries();
  for (const char* key : {kOrtEpDevice_EpMetadataKey_WeightlessSupportedModes,
                          kOrtEpDevice_EpMetadataKey_WeightlessSupport}) {
    auto it = ep_metadata.find(key);
    if (it != ep_metadata.end()) {
      return {MakeString("EP metadata '", key, "' = '", it->second, "'"),
              ParseWeightlessSupportEpMetadata(key, it->second)};
    }
  }

  return {"no weightless EP metadata", OrtWeightlessSupport_NONE};
}

// Returns a description of the mismatch if the value returned by OrtEp::GetWeightlessSupport() does not match the
// weightless EP metadata of the EP's devices, or an empty string if it matches. An EP instance created for several
// devices supports the modes that all of them support, so the value is compared with the weightless support common to
// all the devices (e.g., "external_only" for one device that reports "all_or_external_only" and another one that
// reports "external_only"). If a device reports a value that is not recognized, there is no common support to match.
std::string GetWeightlessSupportEpMetadataMismatch(gsl::span<const OrtEpDevice* const> ep_devices,
                                                   OrtWeightlessSupport support) {
  if (ep_devices.empty()) {
    return {};
  }

  bool all_recognized = true;
  bool supports_external_only = true;
  bool supports_all = true;
  std::ostringstream devices_metadata;
  for (const OrtEpDevice* ep_device : ep_devices) {
    const EpDeviceWeightlessSupport device_support = GetEpDeviceWeightlessSupport(*ep_device);
    devices_metadata << " " << device_support.description << " for " << DescribeEpDevice(*ep_device) << ";";
    if (!device_support.support.has_value()) {
      all_recognized = false;
      continue;
    }

    const OrtWeightlessSupport device_modes = *device_support.support;
    supports_external_only &= WeightlessSupportIncludesMode(device_modes, OrtWeightlessSupport_EXTERNAL_ONLY);
    supports_all &= WeightlessSupportIncludesMode(device_modes, OrtWeightlessSupport_ALL);
  }

  if (!all_recognized) {
    return MakeString("GetWeightlessSupport() returns '", WeightlessSupportToString(support),
                      "', but the EP metadata of the EP's devices includes values that are not recognized:",
                      devices_metadata.str());
  }

  OrtWeightlessSupport common_support = OrtWeightlessSupport_NONE;
  if (supports_external_only && supports_all) {
    common_support = OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY;
  } else if (supports_external_only) {
    common_support = OrtWeightlessSupport_EXTERNAL_ONLY;
  } else if (supports_all) {
    common_support = OrtWeightlessSupport_ALL;
  }
  if (common_support == support) {
    return {};
  }

  return MakeString("GetWeightlessSupport() returns '", WeightlessSupportToString(support),
                    "', but the EP metadata of the EP's devices supports '", WeightlessSupportToString(common_support),
                    "' in common:", devices_metadata.str());
}

// Returns true if every EP device reports "external_only" in the older "weightless_support" EP metadata entry. EPs keep
// reporting the value from before version 1.32 in that entry, so it describes their behavior for the deprecated
// "ep.enable_weightless" option, which does not select a mode.
bool AllEpDevicesReportLegacyExternalOnlyWeightlessSupport(gsl::span<const OrtEpDevice* const> ep_devices) {
  if (ep_devices.empty()) {
    return false;
  }

  for (const OrtEpDevice* ep_device : ep_devices) {
    const auto& ep_metadata = ep_device->ep_metadata.Entries();
    auto it = ep_metadata.find(kOrtEpDevice_EpMetadataKey_WeightlessSupport);
    if (it == ep_metadata.end() || it->second != "external_only") {
      return false;
    }
  }

  return true;
}

// The constant initializers consumed by a fused node, by how the EP obtains their data.
struct FusedNodeConstantInitializers {
  // Inputs of the fused node (drop_constant_initializers = false): ORT provides them, and copies them into a generated
  // EPContext model. Number of the ones stored inside the source model, and the name of one of them (for messages).
  size_t num_provided_internal = 0;
  std::string provided_internal_example;
  // Not inputs of the fused node (drop_constant_initializers = true): the EP obtains the data itself, either by copying
  // it or, in weightless mode, by keeping references to it.
  bool dropped_internal = false;  // Stored inside the source model.
  bool dropped_external = false;  // Stored in the source model's external data files.
};

FusedNodeConstantInitializers GetFusedNodeConstantInitializers(
    const IExecutionProvider::FusedNodeAndGraph& node_and_graph) {
  const GraphViewer& graph_viewer = node_and_graph.filtered_graph;
  const Graph& fused_graph = graph_viewer.GetGraph();
  const Node& fused_node = node_and_graph.fused_node;

  InlinedHashSet<std::string_view> fused_node_inputs;
  for (const NodeArg* input : fused_node.InputDefs()) {
    fused_node_inputs.insert(input->Name());
  }

  FusedNodeConstantInitializers result;
  // Initializers are identified by their TensorProto rather than by name: an outer-scope initializer can be consumed
  // in several graphs, and a subgraph can shadow the name of an outer-scope value.
  InlinedHashSet<const ONNX_NAMESPACE::TensorProto*> visited;
  auto process_value = [&](const NodeArg* value, const Graph& graph) {
    if (!value->Exists()) {
      return;
    }

    const std::string& name = value->Name();
    const ONNX_NAMESPACE::TensorProto* initializer = graph.GetConstantInitializer(name, /*check_outer_scope*/ true);
    if (initializer == nullptr || !visited.insert(initializer).second) {
      return;
    }

    std::unique_ptr<ExternalDataInfo> external_data_info;
    const bool is_external = graph.GetExternalInitializerInfo(name, external_data_info, /*check_outer_scope*/ true);
    // Only values of the graph that contains the fused node can be inputs of the fused node. Initializers defined
    // inside a subgraph are always obtained by the EP.
    if (&graph == &fused_graph && fused_node_inputs.count(name) != 0) {
      if (!is_external) {
        if (result.num_provided_internal == 0) {
          result.provided_internal_example = name;
        }
        ++result.num_provided_internal;
      }
    } else if (is_external) {
      result.dropped_external = true;
    } else {
      result.dropped_internal = true;
    }
  };

  // Processes the inputs of a node and, recursively, the nodes and outputs of its subgraphs. If the EP compiles a
  // control flow node (e.g., If or Loop), the initializers defined inside its subgraphs are not inputs of any node in
  // the fused region, but the compiled node still depends on them. A subgraph output can be an initializer itself,
  // e.g., an If branch without nodes that returns a branch-local initializer.
  std::function<void(const Node&, const Graph&)> process_node = [&](const Node& node, const Graph& graph) {
    for (const NodeArg* input : node.InputDefs()) {
      process_value(input, graph);
    }
    for (const NodeArg* input : node.ImplicitInputDefs()) {
      process_value(input, graph);
    }
    for (gsl::not_null<const Graph*> subgraph : node.GetSubgraphs()) {
      for (const Node& subgraph_node : subgraph->Nodes()) {
        process_node(subgraph_node, *subgraph);
      }
      for (const NodeArg* output : subgraph->GetOutputs()) {
        process_value(output, *subgraph);
      }
    }
  };

  for (const Node& node : graph_viewer.Nodes()) {
    process_node(node, fused_graph);
  }

  return result;
}

// Called before the EP is created when the app selects a weightless mode with "ep.enable_weightless_mode".
// Checks the mode against the weightless support every EP device reports in its EP metadata, and sets the deprecated
// "ep.enable_weightless" option to match the mode (and, for OrtWeightlessSupport_NONE, clears the older
// "ep.enable_weightless_ep_context_nodes" option), since EPs built for earlier versions only know those options.
// `ep_session_options` is set to a copy of `session_options` if the deprecated option must change.
Status PrepareWeightlessSessionOptions(const OrtSessionOptions& session_options,
                                       gsl::span<const OrtEpDevice* const> ep_devices, const char* ep_name,
                                       /*out*/ std::optional<OrtSessionOptions>& ep_session_options) {
  const ConfigOptions& config_options = session_options.value.config_options;
  const std::optional<std::string> weightless_mode_entry =
      config_options.GetConfigEntry(kOrtSessionOptionEpEnableWeightlessMode);
  if (!weightless_mode_entry.has_value()) {
    // Keep the behavior of the deprecated option.
    return Status::OK();
  }

  // An explicitly empty value is invalid.
  const std::string& weightless_mode_str = *weightless_mode_entry;
  OrtWeightlessSupport weightless_mode = OrtWeightlessSupport_NONE;
  ORT_RETURN_IF_ERROR(epctx::ParseWeightlessMode(weightless_mode_str, weightless_mode));

  if (weightless_mode != OrtWeightlessSupport_NONE) {
    for (const OrtEpDevice* ep_device : ep_devices) {
      const EpDeviceWeightlessSupport device_support = GetEpDeviceWeightlessSupport(*ep_device);
      if (!device_support.support.has_value() ||
          !WeightlessSupportIncludesMode(*device_support.support, weightless_mode)) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, EP_FAIL, "Weightless mode '", WeightlessSupportToString(weightless_mode),
                               "' requested (", kOrtSessionOptionEpEnableWeightlessMode, "=", weightless_mode_str,
                               ") but EP '", ep_name, "' does not support it on ", DescribeEpDevice(*ep_device),
                               " (", device_support.description,
                               device_support.support.has_value() ? "" : ", which is not recognized", ").");
      }
    }
  }

  // Deprecated options to set for the EP.
  InlinedVector<std::pair<const char*, const char*>> deprecated_options;

  // The EP sees "ep.enable_weightless" set explicitly, also if the app didn't set it.
  const char* enable_weightless_value = weightless_mode != OrtWeightlessSupport_NONE ? "1" : "0";
  const std::optional<std::string> enable_weightless =
      config_options.GetConfigEntry(kOrtSessionOptionEpEnableWeightless);
  if (!enable_weightless.has_value() || *enable_weightless != enable_weightless_value) {
    deprecated_options.emplace_back(kOrtSessionOptionEpEnableWeightless, enable_weightless_value);
  }

  // An explicit OrtWeightlessSupport_NONE also disables the older "ep.enable_weightless_ep_context_nodes" option, so
  // that EPs that only know that option don't generate weightless EPContext nodes. The option is not set for the
  // other modes: EPs built for version 1.29 or later read "ep.enable_weightless", which was set above.
  if (weightless_mode == OrtWeightlessSupport_NONE) {
    const std::optional<std::string> enable_weightless_ep_context_nodes =
        config_options.GetConfigEntry(kOrtSessionOptionEpEnableWeightlessEpContextNodes);
    if (enable_weightless_ep_context_nodes.has_value() && *enable_weightless_ep_context_nodes != "0") {
      deprecated_options.emplace_back(kOrtSessionOptionEpEnableWeightlessEpContextNodes, "0");
    }
  }

  if (!deprecated_options.empty()) {
    ep_session_options.emplace(session_options);
    for (const auto& [key, value] : deprecated_options) {
      // Set the entry directly to avoid the warning ConfigOptions::AddConfigEntry() logs when overwriting an entry.
      ep_session_options->value.config_options.configurations[key] = value;
    }
  }

  return Status::OK();
}
}  // namespace

//
// PluginExecutionProviderFactory
//

PluginExecutionProviderFactory::PluginExecutionProviderFactory(OrtEpFactory& ep_factory,
                                                               gsl::span<const OrtEpDevice* const> ep_devices)
    : ep_factory_{ep_factory},
      devices_{ep_devices.begin(), ep_devices.end()} {
  hardware_devices_.reserve(ep_devices.size());
  ep_metadata_.reserve(ep_devices.size());

  for (const auto* ep_device : ep_devices) {
    hardware_devices_.push_back(ep_device->device);
    ep_metadata_.push_back(&ep_device->ep_metadata);
  }
}

std::unique_ptr<IExecutionProvider>
PluginExecutionProviderFactory::CreateProvider(const OrtSessionOptions& session_options,
                                               const OrtLogger& session_logger) {
  std::unique_ptr<PluginExecutionProvider> plugin_ep;
  Status status = CreatePluginExecutionProvider(session_options, session_logger, plugin_ep);

  if (!status.IsOK()) {
    // Preserve the status code (e.g., ORT_INVALID_ARGUMENT or ORT_EP_FAIL) for the caller.
    ORT_THROW_FROM_STATUS(status);
  }

  return plugin_ep;
}

// Do some basic checks on `ort_ep` to detect obvious issues early on.
static Status SanityCheckOrtEp(const OrtEp& ort_ep) {
  // Plugin EPs were first introduced in ORT 1.22, so we expect at least this API version.
  constexpr auto kMinAllowedOrtVersionSupported = 22;

  ORT_RETURN_IF_NOT(ort_ep.ort_version_supported >= kMinAllowedOrtVersionSupported,
                    "OrtEp has invalid ort_version_supported=", ort_ep.ort_version_supported,
                    " (expected at least ", kMinAllowedOrtVersionSupported, ").");

  ORT_RETURN_IF_NOT(ort_ep.GetName != nullptr, "OrtEp has null GetName function pointer.");

  ORT_RETURN_IF_NOT(ort_ep.GetName(&ort_ep) != nullptr, "OrtEp's GetName function returned null.");

  return Status::OK();
}

Status PluginExecutionProviderFactory::CreatePluginExecutionProvider(
    const OrtSessionOptions& session_options,
    const OrtLogger& logger,
    /*out*/ std::unique_ptr<PluginExecutionProvider>& plugin_ep) {
  plugin_ep = nullptr;
  OrtEp* ort_ep_raw = nullptr;

  // The EP sees `ep_session_options`, which may differ from `session_options` in the deprecated weightless option.
  std::optional<OrtSessionOptions> weightless_session_options;
  ORT_RETURN_IF_ERROR(PrepareWeightlessSessionOptions(session_options, devices_, ep_factory_.GetName(&ep_factory_),
                                                      weightless_session_options));
  const OrtSessionOptions& ep_session_options =
      weightless_session_options.has_value() ? *weightless_session_options : session_options;

  ORT_RETURN_IF_ERROR(ToStatusAndRelease(ep_factory_.CreateEp(&ep_factory_, hardware_devices_.data(),
                                                              ep_metadata_.data(), hardware_devices_.size(),
                                                              &ep_session_options, &logger, &ort_ep_raw)));
  ORT_RETURN_IF(ort_ep_raw == nullptr, "OrtEpFactory::CreateEp() for '", ep_factory_.GetName(&ep_factory_),
                "' returned a NULL OrtEp instance");

  auto ort_ep = UniqueOrtEp(ort_ep_raw, OrtEpDeleter(ep_factory_));

  ORT_RETURN_IF_ERROR(SanityCheckOrtEp(*ort_ep));

  std::shared_ptr<KernelRegistry> kernel_registry;
  ORT_RETURN_IF_ERROR(GetPluginEpKernelRegistry(*ort_ep, kernel_registry));

  plugin_ep = std::make_unique<PluginExecutionProvider>(std::move(ort_ep),
                                                        ep_session_options, ep_factory_, devices_,
                                                        kernel_registry,
                                                        *logger.ToInternal());
  return Status::OK();
}

/// <summary>
/// Functor used to generate a Metadef name for a subgraph supported by a plugin EP.
/// The generated name is a concatenation of a prefix (i.e., the EP name) with
/// the model's hash and a unique ID.
/// </summary>
struct PluginEpMetaDefNameFunctor {
  explicit PluginEpMetaDefNameFunctor(const ModelMetadefIdGenerator& generator,
                                      const GraphViewer& graph_viewer,
                                      const std::string& prefix)
      : generator_(generator), graph_viewer_(graph_viewer), prefix_(prefix) {}

  std::string operator()() {
    uint64_t model_hash = 0;
    int id = generator_.GenerateId(graph_viewer_, model_hash);
    return MakeString(prefix_, "_", model_hash, "_", id);
  }

  const ModelMetadefIdGenerator& generator_;
  const GraphViewer& graph_viewer_;
  const std::string& prefix_;
};

//
// PluginExecutionProvider
//

namespace {
struct LivePluginEpCounts {
  std::mutex mutex;
  std::unordered_map<const OrtEpFactory*, size_t> counts;
};

// Intentionally leaked: PluginExecutionProvider instances may be destroyed during static destruction.
LivePluginEpCounts& GetLivePluginEpCounts() {
  static auto* counts = new LivePluginEpCounts();
  return *counts;
}
}  // namespace

size_t GetNumLivePluginExecutionProviders(const OrtEpFactory& ep_factory) {
  auto& live = GetLivePluginEpCounts();
  std::lock_guard<std::mutex> lock{live.mutex};
  auto it = live.counts.find(&ep_factory);
  return it == live.counts.end() ? 0 : it->second;
}

PluginExecutionProvider::LiveInstanceToken::LiveInstanceToken(const OrtEpFactory& factory) : ep_factory(factory) {
  auto& live = GetLivePluginEpCounts();
  std::lock_guard<std::mutex> lock{live.mutex};
  ++live.counts[&ep_factory];
}

PluginExecutionProvider::LiveInstanceToken::~LiveInstanceToken() {
  auto& live = GetLivePluginEpCounts();
  std::lock_guard<std::mutex> lock{live.mutex};
  auto it = live.counts.find(&ep_factory);
  if (it != live.counts.end() && --it->second == 0) {
    live.counts.erase(it);
  }
}

static OrtDevice GetOrtDeviceForPluginEp(const OrtEp& ep, gsl::span<const OrtEpDevice* const> ep_devices) {
  // Resolve the EP's default device. If the EP implements GetDefaultMemoryDevice, use its
  // answer directly. Otherwise fall back to the first OrtEpDevice's default memory info.

  ORT_ENFORCE(!ep_devices.empty());  // Should not be possible to create an EP without OrtEpDevices.

  if (ep.ort_version_supported >= 27 && ep.GetDefaultMemoryDevice != nullptr) {
    const OrtMemoryDevice* memory_device = nullptr;
    Ort::ThrowOnError(ep.GetDefaultMemoryDevice(&ep, &memory_device));
    if (memory_device != nullptr) {
      return *static_cast<const OrtDevice*>(memory_device);
    }
  }

  // If there's no explicit default memory device, choose the first default memory info.
  const OrtMemoryInfo* device_memory_info = ep_devices[0]->device_memory_info;

  return device_memory_info != nullptr ? device_memory_info->device : OrtDevice();
}

static const Node* FindFirstNodeAssignedToOtherEP(const std::string& ep_type,
                                                  gsl::span<const EpNode* const> ep_nodes) {
  auto node_iter = std::find_if(ep_nodes.begin(), ep_nodes.end(),
                                [&ep_type](const EpNode* node) -> bool {
                                  const auto& node_ep_type = node->GetInternalNode().GetExecutionProviderType();
                                  return !node_ep_type.empty() && node_ep_type != ep_type;
                                });

  return node_iter != ep_nodes.end() ? &(*node_iter)->GetInternalNode() : nullptr;
}

PluginExecutionProvider::PluginExecutionProvider(UniqueOrtEp ep, const OrtSessionOptions& session_options,
                                                 OrtEpFactory& ep_factory,
                                                 gsl::span<const OrtEpDevice* const> ep_devices,
                                                 std::shared_ptr<KernelRegistry> kernel_registry,
                                                 const logging::Logger& logger)
    : IExecutionProvider(ep->GetName(ep.get()), GetOrtDeviceForPluginEp(*ep, ep_devices),
                         std::vector<const OrtEpDevice*>(ep_devices.begin(), ep_devices.end()), logger),
      live_instance_token_(ep_factory),
      ort_ep_(std::move(ep)),
      ep_factory_(ep_factory),
      ep_devices_(ep_devices.begin(), ep_devices.end()),
      kernel_registry_(std::move(kernel_registry)) {
  const epctx::ModelGenOptions ep_context_gen_options = session_options.value.GetEpContextGenerationOptions();
  generate_ep_ctx_model_ = ep_context_gen_options.enable;
  has_initializer_location_func_ = ep_context_gen_options.TryGetInitializerHandler() != nullptr;

  // Record the weightless mode requested by the app. Validation is deferred to Compile().
  weightless_mode_ = session_options.value.config_options.GetConfigEntry(kOrtSessionOptionEpEnableWeightlessMode);
  legacy_weightless_requested_ =
      session_options.value.config_options.GetConfigOrDefault(kOrtSessionOptionEpEnableWeightless, "0") != "0";

  // Extract EP-scoped session config entries.
  // Arena options go to session_arena_options_; the rest go to provider_options_.
  {
    const std::string ep_name = ort_ep_->GetName(ort_ep_.get());
    const std::string ep_prefix = OrtSessionOptions::GetProviderOptionPrefix(ep_name.c_str());
    const std::string arena_prefix = ep_prefix + "arena.";
    const bool extract_arena = ep_factory_.CreateAllocator && !ort_ep_->CreateAllocator;

    for (const auto& [key, value] : session_options.value.config_options.GetConfigOptionsMap()) {
      if (key.compare(0, ep_prefix.size(), ep_prefix) != 0) {
        continue;
      }

      const std::string bare_key = key.substr(ep_prefix.size());
      if (key.compare(0, arena_prefix.size(), arena_prefix) == 0) {
        if (extract_arena) {
          if (!session_arena_options_) {
            session_arena_options_.emplace();
          }
          session_arena_options_->Add(bare_key.c_str(), value.c_str());
        }
        continue;
      }

#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)
      // Also map standard CUDA EP arena option names (e.g. "arena_extend_strategy") into session_arena_options_.
      if (extract_arena) {
        const char* mapped_arena_key = nullptr;
        if (bare_key == "arena_extend_strategy") {
          mapped_arena_key = "arena.extend_strategy";
        } else if (bare_key == "initial_chunk_size_bytes") {
          mapped_arena_key = "arena.initial_chunk_size_bytes";
        } else if (bare_key == "max_dead_bytes_per_chunk") {
          mapped_arena_key = "arena.max_dead_bytes_per_chunk";
        } else if (bare_key == "initial_growth_chunk_size_bytes") {
          mapped_arena_key = "arena.initial_growth_chunk_size_bytes";
        } else if (bare_key == "max_power_of_two_extend_bytes") {
          mapped_arena_key = "arena.max_power_of_two_extend_bytes";
        } else if (bare_key == "max_mem") {
          mapped_arena_key = "arena.max_mem";
        }
        if (mapped_arena_key != nullptr) {
          if (!session_arena_options_) {
            session_arena_options_.emplace();
          }
          session_arena_options_->Add(mapped_arena_key, value.c_str());
        }
      }
#endif

      // Store the bare option name (strip the EP-specific prefix) for GetProviderOptions().
      provider_options_[bare_key] = value;
    }

#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)
    // The per-session device memory limit is a session-level key rather than an EP-scoped option. Hand it to the CUDA
    // plugin EP's allocator factory so an allocator request that no pending session account owns still gets the limit.
    if (extract_arena && ep_name == kCudaExecutionProvider) {
      if (const auto device_mem_limit = session_options.value.config_options.GetConfigEntry(
              kOrtSessionOptionsMoeOffloadGpuDeviceMemLimit)) {
        if (!session_arena_options_) {
          session_arena_options_.emplace();
        }
        session_arena_options_->Add("gpu_device_mem_limit", device_mem_limit->c_str());
      }
    }
#endif

#if !defined(ORT_MINIMAL_BUILD)
    // Preserve the CUDA plugin EP's "ep.cudaexecutionprovider.*" and flat session-config aliases for external data
    // loader options when the canonical "ep.cuda.*" key is not present.
    if (ep_name == kCudaExecutionProvider) {
      constexpr std::array<std::string_view, 3> kCudaExternalDataLoaderOptionKeys{
          "external_data_loader_reading_threads",
          "external_data_loader_pinned_memory_bytes",
          "external_data_loader_chunk_bytes",
      };
      for (const std::string_view bare_key : kCudaExternalDataLoaderOptionKeys) {
        const std::string key_str{bare_key};
        if (provider_options_.find(key_str) != provider_options_.end()) {
          continue;
        }
        if (const auto scoped_alias =
                session_options.value.config_options.GetConfigEntry("ep.cudaexecutionprovider." + key_str)) {
          provider_options_[key_str] = *scoped_alias;
        } else if (const auto flat_alias = session_options.value.config_options.GetConfigEntry(key_str)) {
          provider_options_[key_str] = *flat_alias;
        }
      }
    }
#endif
  }

  for (const auto* ep_device : ep_devices_) {
    if (ep_device->device_memory_info != nullptr) {
      allocator_mem_infos_.push_back(ep_device->device_memory_info);
    }

    if (ep_device->host_accessible_memory_info != nullptr) {
      allocator_mem_infos_.push_back(ep_device->host_accessible_memory_info);
    }

    if (ep_device->read_only_device_memory_info != nullptr) {
      allocator_mem_infos_.push_back(ep_device->read_only_device_memory_info);
    }
  }
}

PluginExecutionProvider::~PluginExecutionProvider() {
  if (ort_ep_ && !api_node_compute_infos_.empty() && ort_ep_->ReleaseNodeComputeInfos != nullptr) {
    ort_ep_->ReleaseNodeComputeInfos(ort_ep_.get(), api_node_compute_infos_.data(),
                                     api_node_compute_infos_.size());
  }
}

const logging::Logger& PluginExecutionProvider::GetEpLoggerOrDefault() const {
  return GetLogger() != nullptr ? *GetLogger() : logging::LoggingManager::DefaultLogger();
}

std::shared_ptr<KernelRegistry> PluginExecutionProvider::GetKernelRegistry() const {
  return kernel_registry_;
}

std::vector<std::unique_ptr<ComputeCapability>>
PluginExecutionProvider::GetCapability(const onnxruntime::GraphViewer& graph_viewer,
                                       const IKernelLookup& kernel_lookup,
                                       const GraphOptimizerRegistry& graph_optimizer_registry,
                                       IResourceAccountant* resource_accountant) const {
  ORT_UNUSED_PARAMETER(graph_optimizer_registry);  // TODO: Add support

  const logging::Logger& logger = GetEpLoggerOrDefault();

  // Early exit if a previous GetCapability pass already signaled stop (e.g., budget exhausted).
  // The framework calls GetCapability multiple times (e.g., after layout transformation),
  // and each EP is responsible for checking the stop flag.
  if (resource_accountant != nullptr && resource_accountant->IsStopIssued()) {
    LOGS(logger, WARNING) << Type() << " returning due to stop already set";
    return {};
  }

  std::unique_ptr<EpGraph> ep_graph = nullptr;
  if (Status status = EpGraph::Create(graph_viewer, ep_graph, true); !status.IsOK()) {
    LOGS(logger, ERROR) << "Failed to create OrtGraph for " << Type() << ": " << status.ToString();
    return {};
  }

  OrtEpGraphSupportInfo api_graph_support_info(*ep_graph, kernel_lookup);
  api_graph_support_info.resource_accountant = resource_accountant;
  Status status = ToStatusAndRelease(ort_ep_->GetCapability(ort_ep_.get(), ep_graph->ToExternal(), &api_graph_support_info));

  if (!status.IsOK()) {
    LOGS(logger, ERROR) << "OrtEp::GetCapability() for " << Type() << " failed with error: " << status.ToString();
    return {};
  }

  std::vector<std::unique_ptr<ComputeCapability>> result;
  result.reserve(api_graph_support_info.node_groupings.size());
  if (api_graph_support_info.node_groupings.empty()) {
    return {};
  }

  // Host-side resource budget enforcement.
  // The host computes costs and enforces the budget uniformly for all node grouping kinds.
  // Plugin EPs only propose supported nodes; the host decides which to accept.

  // If an accountant exists but has no explicit threshold (i.e., the session option didn't specify a memory limit),
  // ask the EP for the available device resource (e.g., free GPU memory) and use that as the threshold.
  // This mirrors the in-tree CUDA EP behavior that calls cudaMemGetInfo as a fallback.
  if (resource_accountant != nullptr && !resource_accountant->GetThreshold().has_value() &&
      ort_ep_->ort_version_supported >= 26 && ort_ep_->GetAvailableResource != nullptr) {
    OrtResourceCount available{};
    if (auto* ort_status = ort_ep_->GetAvailableResource(ort_ep_.get(), &available); ort_status == nullptr) {
      if (available.kind == OrtResourceCountKind_TotalBytes) {
        const auto bytes = available.value.total_bytes;
        // Clamp to size_t max on 32-bit builds instead of throwing via narrow<>.
        const size_t clamped = (bytes > std::numeric_limits<size_t>::max())
                                   ? std::numeric_limits<size_t>::max()
                                   : static_cast<size_t>(bytes);
        resource_accountant->SetThreshold(ResourceCount{clamped});
        LOGS(logger, VERBOSE) << Type() << " set resource threshold from device: "
                              << clamped << " bytes"
                              << (clamped != bytes ? " (clamped from " + std::to_string(bytes) + " bytes)" : "");
      } else if (available.kind != OrtResourceCountKind_None) {
        LOGS(logger, WARNING) << Type() << " GetAvailableResource returned unsupported kind: "
                              << static_cast<int>(available.kind);
      }
    } else {
      // Log warning and continue without a device-derived threshold
      auto status_releaser = Status(ToStatusAndRelease(ort_status));
      LOGS(logger, WARNING) << Type() << " GetAvailableResource failed: " << status_releaser.ToString();
    }
  }

  const bool has_budget = resource_accountant != nullptr && resource_accountant->GetThreshold().has_value();
  ResourceCount consumed = resource_accountant != nullptr
                               ? resource_accountant->GetConsumedAmount()
                               : ResourceCount{};
  ResourceCount budget = has_budget ? *resource_accountant->GetThreshold() : ResourceCount{};

  // Create ComputeCapability instances from OrtEpGraphSupportInfo::NodeGrouping instances.
  for (const OrtEpGraphSupportInfo::NodeGrouping& node_grouping : api_graph_support_info.node_groupings) {
    // Skip this node grouping if any node has already been assigned to another EP.
    if (const Node* node_for_other_ep = FindFirstNodeAssignedToOtherEP(Type(), node_grouping.nodes);
        node_for_other_ep != nullptr) {
      LOGS(logger, WARNING) << "OrtEp::GetCapability() specified nodes that cannot be assigned to " << Type() << ". "
                            << "Found one or more nodes that were already assigned to a different EP named '"
                            << node_for_other_ep->GetExecutionProviderType() << "'. Ex: "
                            << node_for_other_ep->OpType() << " node with name '"
                            << node_for_other_ep->Name() << "'.";
      continue;
    }

    // Plugin accounting cannot receive Level-1 estimates yet. Reject the whole
    // group rather than use generic or profiled costs for an unproven GQA bound.
    if (resource_accountant != nullptr && Type() == kCudaExecutionProvider) {
      const auto unproven_gqa = std::find_if(
          node_grouping.nodes.begin(), node_grouping.nodes.end(), [](const EpNode* ep_node) {
            const Node& node = ep_node->GetInternalNode();
            return node.GetExecutionProviderType().empty() &&
                   node.OpType() == "GroupQueryAttention" && node.Domain() == kMSDomain;
          });
      if (unproven_gqa != node_grouping.nodes.end()) {
        LOGS(logger, WARNING)
            << Type() << " declining capacity-aware assignment for GroupQueryAttention node "
            << (*unproven_gqa)->GetInternalNode().Name()
            << " because the plugin accounting path has no proven route-aware workspace estimate.";
        continue;
      }
    }

    if (node_grouping.kind == OrtEpGraphSupportInfo::NodeGroupingKind::kSingleAssignedNode) {
      if (node_grouping.nodes.size() != 1) {
        LOGS(logger, ERROR) << "OrtEp::GetCapability() for " << Type() << " did not specify exactly one valid node "
                            << "when calling EpGraphSupportInfo_AddSingleNode().";
        return {};
      }

      const Node& internal_node = node_grouping.nodes[0]->GetInternalNode();
      const NodeIndex node_index = internal_node.Index();

      // Node already assigned from a previous pass (e.g., before layout transformation
      // or after function inlining). Its cost was already committed — skip re-computation to avoid
      // double-charging the output-size component.
      // FindFirstNodeAssignedToOtherEP already filtered out nodes assigned to a different EP,
      // so a non-empty EP type here means it was assigned to this EP.
      const bool previously_assigned = !internal_node.GetExecutionProviderType().empty();

      auto indexed_sub_graph = std::make_unique<IndexedSubGraph>();
      indexed_sub_graph->nodes.push_back(node_index);

      // Host-side budget enforcement for single nodes.
      if (resource_accountant != nullptr && !previously_assigned) {
        ResourceCount cost = resource_accountant->ComputeResourceCount(internal_node);
        ResourceCount would_be_consumed = AddResourceCounts(consumed, cost);

        LOGS(logger, VERBOSE) << Type() << " node: " << internal_node.Name()
                              << " (" << internal_node.OpType() << ")"
                              << " cost: " << FormatResourceCount(cost)
                              << " would_be_consumed: " << FormatResourceCount(would_be_consumed)
                              << " budget: " << FormatResourceCount(budget);

        if (has_budget && ResourceCountExceeds(would_be_consumed, budget)) {
          LOGS(logger, WARNING) << Type() << " halting assignment due to budget at node: "
                                << internal_node.Name();
          resource_accountant->SetStopAssignment();
          break;  // stop processing further groupings
        }

        consumed = would_be_consumed;
        indexed_sub_graph->SetAccountant(resource_accountant);
        indexed_sub_graph->AppendNodeCost(cost);
      }

      result.push_back(std::make_unique<ComputeCapability>(std::move(indexed_sub_graph)));
    } else if (node_grouping.kind == OrtEpGraphSupportInfo::NodeGroupingKind::kFusedNode) {
      if (node_grouping.nodes.empty()) {
        LOGS(logger, ERROR) << "OrtEp::GetCapability() for " << Type() << " set an empty array of nodes "
                            << "when specifying supported nodes.";
        return {};
      }

      std::unordered_set<const Node*> node_set;
      node_set.reserve(node_grouping.nodes.size());

      for (const EpNode* ep_node : node_grouping.nodes) {
        node_set.insert(&ep_node->GetInternalNode());
      }

      // We now require the OrtEp to only provide individual groups of supported nodes that each maps to exactly
      // one ComputeCapability. Calling utils::CreateSupportedPartitions() may create multiple ComputeCapability
      // instances, and if so, log an error and return.
      //
      // TODO(adrianlizarraga): Do not use the heavy-weight CreateSupportedPartitions just to check if the user
      // provided a single partition. Use utils::MakeCapability() and create a new helper to check that there are no
      // unsupported nodes in any path between supported nodes.
      auto metadef_gen_functor = PluginEpMetaDefNameFunctor(metadef_id_generator_, graph_viewer, this->Type());
      std::vector<std::unique_ptr<ComputeCapability>> capabilities = utils::CreateSupportedPartitions(
          graph_viewer, node_set, /*stop_ops*/ {}, std::move(metadef_gen_functor),
          this->Type(), this->Type(), /*node_unit_map*/ nullptr,
          node_grouping.fusion_options.drop_constant_initializers);

      if (capabilities.size() != 1) {
        LOGS(logger, ERROR) << "OrtEp::GetCapability() for " << Type() << " set nodes that cannot be fused together. "
                            << "Please ensure that the nodes provided to EpGraphSupportInfo_AddNodesToFuse() do not "
                            << "have an unsupported node in any path between two of the supported nodes.";
        return {};
      }

      // Log an error if the nodes in node_set do not match the nodes in capabilities[0].
      // TODO(adrianlizarraga): This check can be removed when we stop using utils::CreateSupportedPartitions() above.
      std::vector<NodeIndex>& capability_node_indices = capabilities[0]->sub_graph->nodes;
      InlinedHashSet<NodeIndex> capability_node_indices_set(capability_node_indices.begin(),
                                                            capability_node_indices.end());

      if (node_set.size() != capability_node_indices_set.size()) {
        LOGS(logger, ERROR) << "OrtEp::GetCapability() for " << Type()
                            << " set nodes that cannot all be fused together.";
        return {};
      }

      // Host-side budget enforcement for fused capabilities.
      // Compute per-component-node costs from the accountant and check total against budget.
      // Skip cost computation for nodes already assigned to this EP from a previous pass
      // to avoid double-charging the output-size component.
      if (resource_accountant != nullptr) {
        auto* fused_sub_graph = capabilities[0]->sub_graph.get();
        fused_sub_graph->SetAccountant(resource_accountant);

        ResourceCount group_cost{};
        InlinedVector<ResourceCount> node_costs;
        node_costs.reserve(fused_sub_graph->nodes.size());

        for (NodeIndex idx : fused_sub_graph->nodes) {
          const Node* node = graph_viewer.GetNode(idx);
          const bool node_already_assigned =
              node != nullptr && !node->GetExecutionProviderType().empty();
          ResourceCount cost = (node != nullptr && !node_already_assigned)
                                   ? resource_accountant->ComputeResourceCount(*node)
                                   : ResourceCount{};
          group_cost = AddResourceCounts(group_cost, cost);
          node_costs.push_back(cost);
        }

        ResourceCount would_be_consumed = AddResourceCounts(consumed, group_cost);

        if (has_budget) {
          LOGS(logger, VERBOSE) << Type() << " fused group cost: " << FormatResourceCount(group_cost)
                                << " would_be_consumed: " << FormatResourceCount(would_be_consumed)
                                << " budget: " << FormatResourceCount(budget);

          if (ResourceCountExceeds(would_be_consumed, budget)) {
            LOGS(logger, WARNING) << Type() << " halting assignment: fused group exceeds budget.";
            resource_accountant->SetStopAssignment();
            break;  // stop processing further groupings
          }
        }

        consumed = would_be_consumed;

        for (const auto& cost : node_costs) {
          fused_sub_graph->AppendNodeCost(cost);
        }
      }

      result.push_back(std::move(capabilities[0]));
    } else {
      LOGS(logger, ERROR) << "PluginExecutionProvider::GetCapability() has invalid NodeGroupingKind: "
                          << static_cast<int>(node_grouping.kind);
      return {};
    }
  }

  return result;
}

// Out-of-line destructor: EpNode and EpValueInfo must be complete types
// when unique_ptr members are destroyed (required by libc++).
PluginExecutionProvider::FusedNodeState::~FusedNodeState() = default;

Status PluginExecutionProvider::FusedNodeState::AddFusedNode(const Node& fused_node, /*out*/ EpNode*& added_ep_node) {
  std::unique_ptr<EpNode> unique_ep_fused_node = nullptr;
  ORT_RETURN_IF_ERROR(EpNode::Create(fused_node, /*parent graph*/ nullptr, this->value_infos, unique_ep_fused_node));
  this->nodes.push_back(std::move(unique_ep_fused_node));
  added_ep_node = this->nodes.back().get();
  return Status::OK();
}

/// <summary>
/// Converts the EPContext nodes provided by the plugin EP (OrtNode instances) to onnxruntime::Node instances.
/// Note that the EP plugin uses the model editor API to create the OrtNode instances.
/// </summary>
/// <param name="ep_name">Name of the plugin EP.</param>
/// <param name="fused_nodes">fused nodes provided by ORT.</param>
/// <param name="plugin_ep_context_nodes">EPContext nodes provided by the plugin EP.</param>
/// <param name="result_nodes">Output parameter set to the resulting array of EPContext nodes.</param>
/// <param name="result_node_args">Output parameter that stores the NodeArgs used by the EPContext nodes.</param>
/// <returns>A status indicating success or an error.</returns>
static Status ConvertEpContextNodes(const std::string& ep_name, const std::vector<IExecutionProvider::FusedNodeAndGraph>& fused_nodes, const std::vector<OrtNode*> plugin_ep_context_nodes,
                                    /*out*/ std::vector<std::unique_ptr<Node>>& result_nodes,
                                    /*out*/ std::vector<std::unique_ptr<NodeArg>>& result_node_args) {
#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD) || defined(ORT_MINIMAL_BUILD_CUSTOM_OPS)
  if (plugin_ep_context_nodes.empty()) {
    return Status::OK();  // No EPContext nodes.
  }

  std::vector<std::unique_ptr<Node>> ep_context_nodes_holder;
  std::vector<std::unique_ptr<NodeArg>> ep_context_node_args_holder;

  ep_context_nodes_holder.reserve(plugin_ep_context_nodes.size());
  int index = -1;
  for (const OrtNode* ort_node : plugin_ep_context_nodes) {
    ++index;
    auto& fused_node_filtered_graph = fused_nodes[index].filtered_graph;
    ORT_RETURN_IF_NOT(ort_node != nullptr, ep_name, ": OrtEp::Compile() returned a NULL EPContext node.");

    const ModelEditorNode* editor_node = ModelEditorNode::ToInternal(ort_node);
    ORT_RETURN_IF_NOT(editor_node != nullptr, ep_name, ": OrtEp::Compile() returned OrtNode objects ",
                      "that were not created with OrtModelEditorApi.");

    // Create NodeArg for each input/output.
    std::vector<NodeArg*> input_node_args;
    std::vector<NodeArg*> output_node_args;

    input_node_args.reserve(editor_node->input_names.size());
    output_node_args.reserve(editor_node->output_names.size());

    for (const std::string& input_name : editor_node->input_names) {
      auto node_arg_on_fused_graph = fused_node_filtered_graph.get().GetNodeArg(input_name);
      const ONNX_NAMESPACE::TypeProto* p_arg_type = node_arg_on_fused_graph ? node_arg_on_fused_graph->TypeAsProto() : nullptr;
      auto node_arg = std::make_unique<NodeArg>(input_name, p_arg_type);  // Graph.Resolve() cannot set type because EP Context OP does not have proper shape inference function available.
      input_node_args.push_back(node_arg.get());
      ep_context_node_args_holder.push_back(std::move(node_arg));
    }

    for (const std::string& output_name : editor_node->output_names) {
      auto node_arg_on_fused_graph = fused_node_filtered_graph.get().GetNodeArg(output_name);
      const ONNX_NAMESPACE::TypeProto* p_arg_type = node_arg_on_fused_graph ? node_arg_on_fused_graph->TypeAsProto() : nullptr;
      auto node_arg = std::make_unique<NodeArg>(output_name, p_arg_type);  // Graph.Resolve() cannot set type because EP Context OP does not have proper shape inference function available.
      output_node_args.push_back(node_arg.get());
      ep_context_node_args_holder.push_back(std::move(node_arg));
    }

    // Create a name -> attribute map.
    NodeAttributes attributes;
    attributes.reserve(editor_node->attributes.size());

    for (const ONNX_NAMESPACE::AttributeProto& attr : editor_node->attributes) {
      attributes.emplace(attr.name(), attr);
    }

    // Create Node
    auto internal_node = std::make_unique<Node>(editor_node->node_name,
                                                editor_node->operator_name,
                                                "EPContext node for " + ep_name,
                                                input_node_args,
                                                output_node_args,
                                                &attributes,
                                                editor_node->domain_name);

    ep_context_nodes_holder.push_back(std::move(internal_node));
  }

  result_nodes = std::move(ep_context_nodes_holder);
  result_node_args = std::move(ep_context_node_args_holder);

  return Status::OK();
#else
  ORT_UNUSED_PARAMETER(ep_name);
  ORT_UNUSED_PARAMETER(plugin_ep_context_nodes);
  ORT_UNUSED_PARAMETER(result_nodes);
  ORT_UNUSED_PARAMETER(result_node_args);
  return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "Creating EPContext models is not supported in this build");
#endif  // !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD) || defined(ORT_MINIMAL_BUILD_CUSTOM_OPS)
}

Status PluginExecutionProvider::Compile(const std::vector<FusedNodeAndGraph>& fused_nodes_and_graphs,
                                        std::vector<NodeComputeInfo>& node_compute_infos) {
  ORT_RETURN_IF(ort_ep_->Compile == nullptr, "OrtEp for ", Type(), " did not provide a valid Compile() function");
  ORT_RETURN_IF(ort_ep_->ReleaseNodeComputeInfos == nullptr, "OrtEp for ", Type(),
                " did not provide a valid ReleaseNodeComputeInfos() function");

  // Determine the weightless mode requested by the app. "ep.enable_weightless_mode" takes precedence over the
  // deprecated "ep.enable_weightless" option, which ORT set to match it before creating the EP.
  bool weightless_requested = false;
  std::optional<OrtWeightlessSupport> requested_mode;  // std::nullopt: any mode (deprecated option).
  std::string requested_option;
  if (weightless_mode_.has_value()) {
    OrtWeightlessSupport mode = OrtWeightlessSupport_NONE;
    ORT_RETURN_IF_ERROR(epctx::ParseWeightlessMode(*weightless_mode_, mode));
    weightless_requested = mode != OrtWeightlessSupport_NONE;
    requested_mode = mode;
    requested_option = std::string(kOrtSessionOptionEpEnableWeightlessMode) + "=" + *weightless_mode_;
  } else if (legacy_weightless_requested_) {
    weightless_requested = true;
    requested_option = std::string(kOrtSessionOptionEpEnableWeightless) + "=1";
  }

  // Validate EP weightless support if the app requested it. The value returned by GetWeightlessSupport() is only
  // available for EPs built for version 1.29 or later.
  std::optional<OrtWeightlessSupport> ep_weightless_support;
  if (weightless_requested) {
    if (ort_ep_->ort_version_supported >= 29) {
      if (ort_ep_->GetWeightlessSupport == nullptr) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                               "Weightless mode requested (", requested_option, ") but EP '", Type(),
                               "' does not implement GetWeightlessSupport.");
      }

      // The EP reports all the weightless modes it supports, e.g. OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY, or
      // OrtWeightlessSupport_NONE if it does not support weightless mode at all.
      OrtWeightlessSupport support = OrtWeightlessSupport_NONE;
      auto* ort_status = ort_ep_->GetWeightlessSupport(ort_ep_.get(), &support);
      if (ort_status != nullptr) {
        return ToStatusAndRelease(ort_status);
      }
      ep_weightless_support = support;

      // The value must match the weightless EP metadata, which the app may have used to choose the mode.
      // A mismatch is an EP bug. It is only a warning because the requested mode may still be supported.
      const std::string metadata_mismatch = GetWeightlessSupportEpMetadataMismatch(ep_devices_, support);
      if (!metadata_mismatch.empty()) {
        LOGS(GetEpLoggerOrDefault(), WARNING) << "EP '" << Type() << "': " << metadata_mismatch;
      }

      // The deprecated option accepts any mode, as in earlier versions.
      const bool supported = requested_mode.has_value() ? WeightlessSupportIncludesMode(support, *requested_mode)
                                                        : support != OrtWeightlessSupport_NONE;
      if (!supported) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, EP_FAIL,
                               "Weightless mode requested (", requested_option, ") but EP '", Type(),
                               "' does not support it on this device. Supported weightless modes: '",
                               WeightlessSupportToString(support), "'.", metadata_mismatch.empty() ? "" : " ",
                               metadata_mismatch);
      }
    } else {
      LOGS(GetEpLoggerOrDefault(), INFO) << "Weightless mode requested (" << requested_option << ") but EP '"
                                         << Type() << "' was compiled with API version "
                                         << ort_ep_->ort_version_supported
                                         << " which predates GetWeightlessSupport (version 29). "
                                         << "ORT cannot verify EP weightless support. "
                                         << "The EP may still handle weightless via its own provider options.";
    }
  }

  // When generating an EPContext model in weightless mode, determine the external data the model depends on because of
  // how this EP obtains the initializer data, and warn if internal initializers are copied into the model in
  // OrtWeightlessSupport_ALL mode. This is done for all EPs, including EPs built for a version without
  // GetWeightlessSupport(), which may still handle weightless mode via their own provider options.
  if (generate_ep_ctx_model_ && weightless_requested) {
    // The deprecated option does not select a mode, so derive it from what the EP reports: the value returned by
    // GetWeightlessSupport() if it is a single mode, otherwise (e.g., OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY, or
    // an EP built for a version without GetWeightlessSupport()) the older "weightless_support" EP metadata, which
    // keeps the EP's behavior from before version 1.32. Without a clear answer, assume all initializers, which may
    // list more dependencies than needed but none fewer.
    OrtWeightlessSupport mode = OrtWeightlessSupport_ALL;
    if (requested_mode.has_value()) {
      mode = *requested_mode;
    } else if (ep_weightless_support == OrtWeightlessSupport_EXTERNAL_ONLY ||
               (ep_weightless_support != OrtWeightlessSupport_ALL &&
                AllEpDevicesReportLegacyExternalOnlyWeightlessSupport(ep_devices_))) {
      mode = OrtWeightlessSupport_EXTERNAL_ONLY;
    }

    size_t num_copied_internal_initializers = 0;
    std::string copied_internal_initializer_example;
    for (const FusedNodeAndGraph& node_and_graph : fused_nodes_and_graphs) {
      FusedNodeConstantInitializers initializers = GetFusedNodeConstantInitializers(node_and_graph);

      // For the initializers it obtains itself, the EP copies the internal ones in
      // OrtWeightlessSupport_EXTERNAL_ONLY mode and keeps references to the others: to the source model for
      // internal initializers, and to the source model's external data files for external ones.
      ep_context_external_dependencies_.source_model |=
          mode == OrtWeightlessSupport_ALL && initializers.dropped_internal;
      ep_context_external_dependencies_.external_weights |= initializers.dropped_external;

      if (num_copied_internal_initializers == 0) {
        copied_internal_initializer_example = std::move(initializers.provided_internal_example);
      }
      num_copied_internal_initializers += initializers.num_provided_internal;
    }

    // ORT copies the internal initializers it provides into the EPContext model, unless the app stores them
    // elsewhere with an initializer location function. Copies can't be shared by several model variants.
    if (mode == OrtWeightlessSupport_ALL && num_copied_internal_initializers != 0 &&
        !has_initializer_location_func_) {
      LOGS(GetEpLoggerOrDefault(), WARNING)
          << "Weightless mode requested (" << requested_option << ") but EP '" << Type()
          << "' lets ORT provide the constant initializers of the compiled nodes (drop_constant_initializers is "
          << "false), and " << num_copied_internal_initializers << " of them (e.g., '"
          << copied_internal_initializer_example << "') are stored inside the source model. ORT copies them "
          << "into the EPContext model because no initializer location function "
          << "(ModelCompilationOptions_SetOutputModelGetInitializerLocationFunc) is set, so if a package "
          << "contains several model variants, these initializers can't be shared between them.";
    }
  }

  const logging::Logger& logger = GetEpLoggerOrDefault();
  const size_t num_graphs = fused_nodes_and_graphs.size();
  std::vector<std::unique_ptr<EpGraph>> api_graphs_holder;
  std::vector<const OrtGraph*> api_graphs;
  std::vector<OrtNodeComputeInfo*> api_node_compute_infos(num_graphs, nullptr);
  std::vector<const OrtNode*> api_fused_nodes;

  // Push a new FusedNodeState to store the EpNode instances that we'll create to wrap the original fused nodes.
  // Fused nodes must be valid throughout model inference because they may be cached in NodeComputeInfo instances.
  fused_node_states_.push_back(FusedNodeState());
  FusedNodeState& fused_node_state = fused_node_states_.back();

  fused_node_state.nodes.reserve(num_graphs);
  api_graphs_holder.reserve(num_graphs);
  api_graphs.reserve(num_graphs);
  api_fused_nodes.reserve(num_graphs);
  api_node_compute_infos_.reserve(api_node_compute_infos_.size() + num_graphs);

  // Wrap GraphViewers into OrtGraphs and fused Nodes into OrtNodes.
  for (const FusedNodeAndGraph& node_and_graph : fused_nodes_and_graphs) {
    const GraphViewer& graph_viewer = node_and_graph.filtered_graph;
    const Node& fused_node = node_and_graph.fused_node;

    std::unique_ptr<EpGraph> ep_graph = nullptr;
    ORT_RETURN_IF_ERROR(EpGraph::Create(graph_viewer, ep_graph));
    api_graphs.push_back(ep_graph->ToExternal());
    api_graphs_holder.push_back(std::move(ep_graph));

    EpNode* ep_fused_node = nullptr;
    ORT_RETURN_IF_ERROR(fused_node_state.AddFusedNode(fused_node, ep_fused_node));
    api_fused_nodes.push_back(ep_fused_node->ToExternal());
  }

  // Provide an output buffer for the plugin EP to store EPContext nodes if it needs to (i.e., enabled in session options).
  std::vector<std::unique_ptr<OrtNode, decltype(&OrtApis::ReleaseNode)>> plugin_ep_context_nodes_holder;
  std::vector<OrtNode*> plugin_ep_context_nodes;
  plugin_ep_context_nodes_holder.reserve(num_graphs);
  plugin_ep_context_nodes.resize(num_graphs, nullptr);

  Status compile_status = ToStatusAndRelease(ort_ep_->Compile(ort_ep_.get(), api_graphs.data(), api_fused_nodes.data(),
                                                              num_graphs, api_node_compute_infos.data(),
                                                              plugin_ep_context_nodes.data()));

  // Store any EPContext nodes provided by the plugin EP in std::unique_ptr so that they are always properly released.
  for (OrtNode* ort_node : plugin_ep_context_nodes) {
    auto unique_ort_node = std::unique_ptr<OrtNode, decltype(&OrtApis::ReleaseNode)>(ort_node, OrtApis::ReleaseNode);
    plugin_ep_context_nodes_holder.push_back(std::move(unique_ort_node));
  }

  // Save OrtNodeComputeInfo created by OrtEp instance. They're freed when this IExecutionProvider
  // is destroyed.
  for (size_t i = 0; i < num_graphs; i++) {
    if (api_node_compute_infos[i] != nullptr) {
      api_node_compute_infos_.push_back(api_node_compute_infos[i]);
    }
  }

  ORT_RETURN_IF_ERROR(compile_status);

  // Initialize node_compute_infos as wrappers to api_node_compute_infos.
  for (size_t i = 0; i < num_graphs; i++) {
    OrtNodeComputeInfo* api_node_compute_info = api_node_compute_infos[i];
    ORT_RETURN_IF(api_node_compute_info == nullptr, "OrtEp::Compile() did not set a valid OrtNodeComputeInfo ",
                  "instance for graph at index ", i);

    NodeComputeInfo compute_info;
    compute_info.create_state_func = [api_node_compute_info, &logger](ComputeContext* context,
                                                                      FunctionState* compute_state) -> int {
      Status status = ToStatusAndRelease(
          api_node_compute_info->CreateState(api_node_compute_info,
                                             reinterpret_cast<OrtNodeComputeContext*>(context),
                                             compute_state));
      const bool success = status.IsOK();
      if (!success) {
        LOGS(logger, ERROR) << "OrtNodeComputeInfo::CreateState() failed with error: "
                            << status.ErrorMessage();
      }

      return success ? 0 : 1;
    };

    compute_info.release_state_func = [api_node_compute_info](FunctionState compute_state) -> void {
      api_node_compute_info->ReleaseState(api_node_compute_info, compute_state);
    };

    compute_info.compute_func = [api_node_compute_info](FunctionState compute_state,
                                                        const OrtApi* /*c_api*/,
                                                        OrtKernelContext* kernel_context) -> Status {
      ORT_RETURN_IF_ERROR(ToStatusAndRelease((api_node_compute_info->Compute(api_node_compute_info, compute_state,
                                                                             kernel_context))));
      return Status::OK();
    };

    node_compute_infos.push_back(std::move(compute_info));
  }

  // Convert the EPContext nodes provided by the plugin EP into onnxruntime::Node instances.
  // We store the converted Node and NodeArg instances as members to ensure they can be returned to the ORT graph
  // partitioner via a call to IExecutionProvider::GetEpContextNodes().
  if (generate_ep_ctx_model_) {
    ORT_RETURN_IF_ERROR(ConvertEpContextNodes(Type(), fused_nodes_and_graphs, plugin_ep_context_nodes,
                                              /*out*/ ep_context_nodes_, /*out*/ ep_context_node_args_));
  }

  return Status::OK();
}

IExecutionProvider::EpContextExternalDependencies PluginExecutionProvider::GetEpContextExternalDependencies() const {
  return ep_context_external_dependencies_;
}

const InlinedVector<const Node*> PluginExecutionProvider::GetEpContextNodes() const {
  InlinedVector<const Node*> result;

  for (const std::unique_ptr<Node>& node : ep_context_nodes_) {
    result.push_back(node.get());
  }

  return result;
}

Status PluginExecutionProvider::GetEpContextDataCallbackSupport(uint32_t& supported_flags) const {
  supported_flags = OrtEpContextDataCallbackSupportFlags_NONE;
  if (ort_ep_->ort_version_supported < 31 || ort_ep_->GetEpContextDataCallbackSupport == nullptr) {
    return Status::OK();
  }

  OrtStatus* ort_status = ort_ep_->GetEpContextDataCallbackSupport(ort_ep_.get(), &supported_flags);
  ORT_RETURN_IF_ERROR(ToStatusAndRelease(ort_status));

  constexpr uint32_t known_flags = OrtEpContextDataCallbackSupportFlags_READ | OrtEpContextDataCallbackSupportFlags_WRITE;
  ORT_RETURN_IF(supported_flags & ~known_flags, "OrtEp for ", Type(),
                " returned unknown EPContext data support flags: ", supported_flags, ".");
  return Status::OK();
}

namespace {

struct DataLayoutMapping {
  DataLayout data_layout;
  OrtEpDataLayout api_data_layout;
};

// Maps enum values between `onnxruntime::DataLayout` and `OrtEpDataLayout`.
constexpr std::array kDataLayoutMappings{
    DataLayoutMapping{DataLayout::NCHW, OrtEpDataLayout::OrtEpDataLayout_NCHW},
    DataLayoutMapping{DataLayout::NHWC, OrtEpDataLayout::OrtEpDataLayout_NHWC},
};

}  // namespace

DataLayout PluginExecutionProvider::GetPreferredLayout() const {
  if (ort_ep_->GetPreferredDataLayout == nullptr) {
    return Base::GetPreferredLayout();
  }

  OrtEpDataLayout api_data_layout{};

  ORT_THROW_IF_ERROR(ToStatusAndRelease(ort_ep_->GetPreferredDataLayout(ort_ep_.get(), &api_data_layout)));

  const auto data_layout_mapping = std::find_if(kDataLayoutMappings.begin(), kDataLayoutMappings.end(),
                                                [api_data_layout](const DataLayoutMapping& mapping) {
                                                  return mapping.api_data_layout == api_data_layout;
                                                });

  ORT_ENFORCE(data_layout_mapping != kDataLayoutMappings.end(),
              "OrtEp::GetPreferredDataLayout() returned an invalid data layout: ", static_cast<int>(api_data_layout));

  return data_layout_mapping->data_layout;
}

std::optional<bool> PluginExecutionProvider::ShouldConvertDataLayoutForOp(std::string_view node_domain,
                                                                          std::string_view node_op_type,
                                                                          DataLayout target_data_layout) const {
  if (ort_ep_->ShouldConvertDataLayoutForOp == nullptr) {
    return Base::ShouldConvertDataLayoutForOp(node_domain, node_op_type, target_data_layout);
  }

  const auto data_layout_mapping = std::find_if(kDataLayoutMappings.begin(), kDataLayoutMappings.end(),
                                                [target_data_layout](const DataLayoutMapping& mapping) {
                                                  return mapping.data_layout == target_data_layout;
                                                });

  ORT_ENFORCE(data_layout_mapping != kDataLayoutMappings.end(),
              "Unable to map target_data_layout (", static_cast<int>(target_data_layout), ") to OrtEpDataLayout.");

  // Ensure domain and op type strings are null-terminated.
  const std::string node_domain_str{node_domain}, node_op_type_str{node_op_type};
  int should_convert = -1;

  ORT_THROW_IF_ERROR(ToStatusAndRelease(
      ort_ep_->ShouldConvertDataLayoutForOp(ort_ep_.get(),
                                            node_domain_str.c_str(), node_op_type_str.c_str(),
                                            data_layout_mapping->api_data_layout,
                                            &should_convert)));

  if (should_convert > 0) {
    return true;
  } else if (should_convert == 0) {
    return false;
  } else {
    return std::nullopt;
  }
}

bool PluginExecutionProvider::ConcurrentRunSupported() const {
  if (ort_ep_->ort_version_supported < 24 || ort_ep_->IsConcurrentRunSupported == nullptr) {
    return true;
  }

  bool is_supported = false;
  ORT_THROW_IF_ERROR(ToStatusAndRelease(ort_ep_->IsConcurrentRunSupported(ort_ep_.get(), &is_supported)));

  return is_supported;
}

#if !defined(ORT_MINIMAL_BUILD)
bool PluginExecutionProvider::SupportsMoeOffload() const {
  if (Type() == kCudaExecutionProvider) {
    const std::string test_sm = Env::Default().GetEnvironmentVar("ORT_QMOE_TEST_DEVICE_SM");
    if (!test_sm.empty()) {
      char* end = nullptr;
      const long parsed_sm = std::strtol(test_sm.c_str(), &end, 10);
      if (end != test_sm.c_str() && *end == '\0') {
        return parsed_sm >= 80;
      }
    }
    for (const OrtEpDevice* ep_device : ep_devices_) {
      if (ep_device == nullptr) continue;
      const auto& entries = ep_device->ep_metadata.Entries();
      auto it = entries.find("cuda_compute_capability");
      if (it != entries.end() && !it->second.empty()) {
        char* end = nullptr;
        const long major = std::strtol(it->second.c_str(), &end, 10);
        if (end != it->second.c_str() && major < 8) {
          return false;
        }
      }
    }
  }
  return true;
}
#endif  // !defined(ORT_MINIMAL_BUILD)

Status PluginExecutionProvider::OnRunStart(const RunOptions& run_options) {
  if (ort_ep_->OnRunStart == nullptr) {
    return Base::OnRunStart(run_options);
  }

  return ToStatusAndRelease(ort_ep_->OnRunStart(ort_ep_.get(), &run_options));
}

Status PluginExecutionProvider::OnRunEnd(bool sync_stream, const RunOptions& run_options) {
  if (ort_ep_->OnRunEnd == nullptr) {
    return Base::OnRunEnd(sync_stream, run_options);
  }

  return ToStatusAndRelease(ort_ep_->OnRunEnd(ort_ep_.get(), &run_options, sync_stream));
}

Status PluginExecutionProvider::OnSessionInitializationEnd() {
  if (ort_ep_->ort_version_supported < 27 || ort_ep_->OnSessionInitializationEnd == nullptr) {
    return Base::OnSessionInitializationEnd();
  }
  return ToStatusAndRelease(ort_ep_->OnSessionInitializationEnd(ort_ep_.get()));
}

Status PluginExecutionProvider::Sync() const {
  if (ort_ep_->ort_version_supported < 25 || ort_ep_->Sync == nullptr) {
    return Base::Sync();
  }
  return ToStatusAndRelease(ort_ep_->Sync(ort_ep_.get()));
}

Status PluginExecutionProvider::SetEpDynamicOptions(gsl::span<const char* const> keys,
                                                    gsl::span<const char* const> values) {
  if (ort_ep_->SetDynamicOptions == nullptr) {
    return Base::SetEpDynamicOptions(keys, values);
  }

  ORT_RETURN_IF_NOT(keys.size() == values.size(),
                    "The number of keys (", keys.size(), ") and number of values (", values.size(),
                    ") must be the same.");

  return ToStatusAndRelease(ort_ep_->SetDynamicOptions(ort_ep_.get(), keys.data(), values.data(), keys.size()));
}
std::unique_ptr<onnxruntime::IDataTransfer> PluginExecutionProvider::GetDataTransfer() const {
  OrtDataTransferImpl* data_transfer_impl = nullptr;

  if (ep_factory_.CreateDataTransfer != nullptr) {
    OrtStatus* status = ep_factory_.CreateDataTransfer(&ep_factory_, &data_transfer_impl);
    plugin_ep::OrtDataTransferImplUniquePtr owned_impl{data_transfer_impl};
    if (status != nullptr) {
      ORT_THROW("Error creating data transfer: ", ToStatusAndRelease(status).ToString());
    }

    if (owned_impl != nullptr) {
      return std::make_unique<plugin_ep::DataTransfer>(std::move(owned_impl));
    }
  }

  return {};
}

namespace {

#if !defined(ORT_MINIMAL_BUILD) && !defined(__wasm__)
class PluginExternalDataLoader final : public IExternalDataLoader {
 public:
  PluginExternalDataLoader(OrtEp* ort_ep,
                           OrtEpFactory& ep_factory,
                           const OrtMemoryInfo& target_device_memory_info,
                           const OrtMemoryInfo& host_accessible_memory_info,
                           std::unique_ptr<plugin_ep::DataTransfer> data_transfer,
                           size_t reading_thread_count,
                           size_t pinned_memory_bytes,
                           size_t chunk_bytes,
                           bool reading_threads_explicit,
                           bool pinned_memory_bytes_explicit,
                           bool chunk_bytes_explicit,
                           const logging::Logger& logger)
      : ort_ep_(ort_ep),
        ep_factory_(ep_factory),
        target_device_memory_info_(target_device_memory_info),
        host_accessible_memory_info_(host_accessible_memory_info),
        data_transfer_(std::move(data_transfer)),
        reading_thread_count_(reading_thread_count),
        batch_reading_thread_count_(ResolveExternalDataBatchThreadCount(reading_thread_count, reading_threads_explicit)),
        pinned_memory_bytes_(pinned_memory_bytes),
        chunk_bytes_(chunk_bytes),
        min_size_bytes_(ExternalDataLoaderOptions::kDefaultMinSizeBytes),
        reading_threads_explicit_(reading_threads_explicit),
        pinned_memory_bytes_explicit_(pinned_memory_bytes_explicit),
        chunk_bytes_explicit_(chunk_bytes_explicit),
        logger_(logger) {}

  ~PluginExternalDataLoader() override {
    reader_pool_.reset();
    ReleaseResources();
  }

  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(PluginExternalDataLoader);

  bool CanLoad(const OrtMemoryInfo& target_memory_info) const override {
    const OrtDevice& device = target_memory_info.device;
    const OrtDevice& expected = target_device_memory_info_.device;
    return device.Type() == expected.Type() &&
           device.MemType() == expected.MemType() &&
           device.Vendor() == expected.Vendor() &&
           device.Id() == expected.Id();
  }

  bool IsEnabled() const noexcept override {
    std::lock_guard<std::mutex> lock(mutex_);
    return reading_thread_count_ > 0;
  }

  common::Status Configure(const ExternalDataLoaderOptions& options) const override {
    std::lock_guard<std::mutex> lock(mutex_);
    bool changed = false;
    if (options.reading_threads.has_value() && !reading_threads_explicit_) {
      ORT_RETURN_IF_ERROR(ExternalDataLoaderOptions::ValidateReadingThreads(
          *options.reading_threads, kOrtSessionOptionsExternalDataLoaderThreads));
      reading_thread_count_ = *options.reading_threads;
      batch_reading_thread_count_ = *options.reading_threads;
      reading_threads_explicit_ = true;
      changed = true;
    } else if (options.auto_reading_threads.has_value() && !reading_threads_explicit_) {
      ORT_RETURN_IF_ERROR(ExternalDataLoaderOptions::ValidateReadingThreads(
          *options.auto_reading_threads, kOrtSessionOptionsExternalDataLoaderThreads));
      if (reading_thread_count_ != *options.auto_reading_threads ||
          batch_reading_thread_count_ != *options.auto_reading_threads) {
        reading_thread_count_ = *options.auto_reading_threads;
        batch_reading_thread_count_ = *options.auto_reading_threads;
        changed = true;
      }
    }
    if (options.pinned_memory_bytes.has_value() && !pinned_memory_bytes_explicit_) {
      ORT_RETURN_IF_ERROR(ExternalDataLoaderOptions::ValidatePinnedMemoryBytes(
          *options.pinned_memory_bytes, kOrtSessionOptionsExternalDataLoaderPinnedMemoryBytes));
      pinned_memory_bytes_ = *options.pinned_memory_bytes;
      pinned_memory_bytes_explicit_ = true;
      changed = true;
    }
    if (options.chunk_bytes.has_value() && !chunk_bytes_explicit_) {
      ORT_RETURN_IF_ERROR(ExternalDataLoaderOptions::ValidateChunkBytes(
          *options.chunk_bytes, kOrtSessionOptionsExternalDataLoaderChunkBytes));
      chunk_bytes_ = *options.chunk_bytes;
      chunk_bytes_explicit_ = true;
    }
    if (options.min_size_bytes.has_value()) {
      ORT_RETURN_IF_ERROR(ExternalDataLoaderOptions::ValidateMinSizeBytes(
          *options.min_size_bytes, kOrtSessionOptionsExternalDataLoaderMinSizeBytes));
      min_size_bytes_ = *options.min_size_bytes;
    }
    if (changed && buffers_[0] != nullptr) {
      ReleaseResources();
    }
    return Status::OK();
  }

  common::Status BeginLoad() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    in_batch_load_ = true;
    pending_tasks_.clear();
    pending_bytes_ = 0;
    flushed_bytes_ = 0;
    expected_total_bytes_ = 0;
    return Status::OK();
  }

  void EndLoad() const noexcept override {
    std::lock_guard<std::mutex> lock(mutex_);
    in_batch_load_ = false;
    pending_tasks_.clear();
    pending_bytes_ = 0;
    flushed_bytes_ = 0;
    expected_total_bytes_ = 0;
  }

  void SetExpectedLoadBytes(size_t total_bytes) const override {
    std::lock_guard<std::mutex> lock(mutex_);
    expected_total_bytes_ = total_bytes;
  }

  common::Status FinalizeLoad(const std::function<bool()>& is_canceled) const override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_tasks_.empty()) {
      return Status::OK();
    }

    auto tasks = std::move(pending_tasks_);
    const size_t total_pending_bytes = pending_bytes_;
    // Gate on the whole transaction so early flushes (e.g. to bound open files) don't force the pageable path.
    flushed_bytes_ += total_pending_bytes;
    const size_t gate_bytes = std::max(flushed_bytes_, expected_total_bytes_);
    pending_tasks_.clear();
    pending_bytes_ = 0;

    const auto load_all_pageable = [&]() -> common::Status {
      for (const auto& task : tasks) {
        if (is_canceled && is_canceled()) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, MODEL_LOAD_CANCELED,
                                 "Saving session state weights is canceled due to user request.");
        }
        ORT_RETURN_IF_ERROR(LoadTaskWithPageableBuffer(task));
      }
      return Status::OK();
    };

    if (reading_thread_count_ == 0 || gate_bytes < min_size_bytes_) {
      return load_all_pageable();
    }

    if (!EnsureResources().IsOK()) {
      return load_all_pageable();
    }

    return ExecuteTasks(tasks, /*allow_small_parallel=*/true, is_canceled);
  }

  common::Status LoadTensor(const RandomAccessFile& file,
                            FileOffsetType data_offset,
                            SafeInt<size_t> data_length,
                            Tensor& tensor) const override {
    ORT_RETURN_IF_NOT(CanLoad(tensor.Location()), "Unsupported tensor location: ",
                      tensor.Location().ToString());
    ORT_RETURN_IF(tensor.IsDataTypeString(),
                  "String external initializers cannot be loaded into device memory.");

    const size_t length = data_length;
    ORT_RETURN_IF_NOT(length == tensor.SizeInBytes(), "External data length does not match tensor size.");

    uint64_t file_length = 0;
    ORT_RETURN_IF_ERROR(file.GetLength(file_length));
    const SafeInt<FileOffsetType> end_offset = SafeInt<FileOffsetType>(data_offset) + length;
    ORT_RETURN_IF(data_offset < 0 || end_offset > file_length,
                  "External data range is outside the file.");
    if (length == 0) {
      return Status::OK();
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const ExternalDataLoadTask task{
        &file,
        data_offset,
        static_cast<uint8_t*>(tensor.MutableDataRaw()),
        length,
        tensor.DataType()->Size(),
        tensor.IsDataType<bool>()};

    if (in_batch_load_) {
      pending_tasks_.push_back(task);
      pending_bytes_ += length;
      return Status::OK();
    }

    if (reading_thread_count_ == 0) {
      return LoadTaskWithPageableBuffer(task);
    }

    const auto resource_status = EnsureResources();
    if (!resource_status.IsOK()) {
      return LoadTaskWithPageableBuffer(task);
    }

    return ExecuteTasks(gsl::span<const ExternalDataLoadTask>(&task, 1), /*allow_small_parallel=*/false, {});
  }

 private:
  common::Status EnsureDataTransfer() const {
    ORT_RETURN_IF(!data_transfer_, "Plugin external data loader has no data transfer.");
    return Status::OK();
  }

  common::Status EnsureResources() const {
    if (buffers_[0] != nullptr) {
      return Status::OK();
    }

    ORT_RETURN_IF_ERROR(EnsureDataTransfer());

    if (!pinned_allocator_) {
      ORT_RETURN_IF_ERROR(ep_allocator_utils::CreateAndWrapEpAllocator(
          ort_ep_, ep_factory_, host_accessible_memory_info_, /*allocator_options=*/nullptr, pinned_allocator_));
      ORT_RETURN_IF(!pinned_allocator_, "Failed to create host-accessible allocator for plugin external data loader.");
    }

    const size_t single_buffer_size = pinned_memory_bytes_ / 2;
    for (size_t i = 0; i < buffers_.size(); ++i) {
      ORT_TRY {
        buffers_[i] = pinned_allocator_->Reserve(single_buffer_size);
      }
      ORT_CATCH(...) {
        buffers_[i] = nullptr;
      }
      if (buffers_[i] == nullptr) {
        ReleaseResources();
        return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Failed to allocate pinned buffer for external data loader.");
      }
    }

    const size_t max_threads = std::max(reading_thread_count_, batch_reading_thread_count_);
    const size_t stream_count = 2 * std::max<size_t>(1, max_threads);
    streams_.reserve(stream_count);
    const OrtMemoryDevice* memory_device = static_cast<const OrtMemoryDevice*>(&target_device_memory_info_.device);
    OrtKeyValuePairs stream_options;
    stream_options.Add("copy_only", "1");

    for (size_t i = 0; i < stream_count; ++i) {
      OrtSyncStreamImpl* stream_impl = nullptr;
      OrtStatus* ort_status =
          ep_factory_.CreateSyncStreamForDevice != nullptr
              ? ep_factory_.CreateSyncStreamForDevice(&ep_factory_, memory_device, &stream_options, &stream_impl)
              : (ort_ep_->CreateSyncStreamForDevice != nullptr
                     ? ort_ep_->CreateSyncStreamForDevice(ort_ep_, memory_device, &stream_impl)
                     : nullptr);
      if (ort_status != nullptr || stream_impl == nullptr) {
        auto st = ort_status != nullptr
                      ? ToStatusAndRelease(ort_status)
                      : ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Failed to create sync stream for external data loader.");
        ReleaseResources();
        return st;
      }
      streams_.push_back(
          std::make_unique<plugin_ep::Stream>(target_device_memory_info_.device, *stream_impl, *logger_.ToExternal()));
    }

    return Status::OK();
  }

  void ReleaseResources() const noexcept {
    for (auto& stream : streams_) {
      if (stream) {
        ORT_IGNORE_RETURN_VALUE(stream->FlushStatus());
        stream.reset();
      }
    }
    streams_.clear();

    if (pinned_allocator_) {
      for (auto& buffer : buffers_) {
        if (buffer != nullptr) {
          pinned_allocator_->Free(buffer);
          buffer = nullptr;
        }
      }
    }
  }

  common::Status CopyChunkAsync(void* dst_device, void* src_pinned, size_t bytes, plugin_ep::Stream& stream) const {
    const auto* uint8_type = DataTypeImpl::GetType<uint8_t>();
    const TensorShape shape{static_cast<int64_t>(bytes)};
    Tensor src_tensor(uint8_type, shape, src_pinned, host_accessible_memory_info_);
    Tensor dst_tensor(uint8_type, shape, dst_device, target_device_memory_info_);
    return data_transfer_->CopyTensorAsync(src_tensor, dst_tensor, stream);
  }

  common::Status LoadTaskWithPageableBuffer(const ExternalDataLoadTask& task) const {
    ORT_RETURN_IF_ERROR(EnsureDataTransfer());
    const size_t single_buffer_size = pinned_memory_bytes_ / 2;
    InlinedVector<uint8_t> buffer(std::min(single_buffer_size, task.length));
    const auto* uint8_type = DataTypeImpl::GetType<uint8_t>();
    const OrtMemoryInfo cpu_mem_info(CPU, OrtAllocatorType::OrtDeviceAllocator);

    for (size_t offset = 0; offset < task.length;) {
      const size_t chunk_size = std::min(buffer.size(), task.length - offset);
      ORT_RETURN_IF_ERROR(
          task.file->Read(task.file_offset + static_cast<FileOffsetType>(offset),
                          gsl::span<char>{reinterpret_cast<char*>(buffer.data()), chunk_size}));

      TransformExternalDataStagingBuffer(buffer.data(), chunk_size, task.is_bool, task.element_size);

      const TensorShape shape{static_cast<int64_t>(chunk_size)};
      Tensor src_tensor(uint8_type, shape, buffer.data(), cpu_mem_info);
      Tensor dst_tensor(uint8_type, shape, task.destination + offset, target_device_memory_info_);
      ORT_RETURN_IF_ERROR(data_transfer_->CopyTensor(src_tensor, dst_tensor));
      offset += chunk_size;
    }

    return Status::OK();
  }

  common::Status ExecuteTasks(gsl::span<const ExternalDataLoadTask> tasks,
                              bool allow_small_parallel,
                              const std::function<bool()>& is_canceled) const {
    const size_t single_buffer_size = pinned_memory_bytes_ / 2;
    return ExecuteExternalDataLoadTasks(
        tasks,
        allow_small_parallel,
        reading_thread_count_,
        batch_reading_thread_count_,
        single_buffer_size,
        chunk_bytes_,
        buffers_,
        reader_pool_,
        is_canceled,
        [](size_t /*worker_id*/) -> common::Status {
          return Status::OK();
        },
        [this](size_t stream_index) -> common::Status {
          return streams_[stream_index]->FlushStatus();
        },
        [this](void* dst_device, void* src_pinned, size_t bytes, size_t stream_index) -> common::Status {
          return CopyChunkAsync(dst_device, src_pinned, bytes, *streams_[stream_index]);
        });
  }

  OrtEp* ort_ep_;
  OrtEpFactory& ep_factory_;
  const OrtMemoryInfo target_device_memory_info_;
  const OrtMemoryInfo host_accessible_memory_info_;
  mutable std::unique_ptr<plugin_ep::DataTransfer> data_transfer_;
  mutable size_t reading_thread_count_;
  mutable size_t batch_reading_thread_count_;
  mutable size_t pinned_memory_bytes_;
  mutable size_t chunk_bytes_;
  mutable size_t min_size_bytes_;
  mutable bool reading_threads_explicit_{false};
  mutable bool pinned_memory_bytes_explicit_{false};
  mutable bool chunk_bytes_explicit_{false};
  const logging::Logger& logger_;
  mutable std::mutex mutex_;
  mutable AllocatorPtr pinned_allocator_;
  mutable std::array<void*, 2> buffers_{};
  mutable std::vector<std::unique_ptr<plugin_ep::Stream>> streams_;
  mutable std::unique_ptr<ExternalDataLoaderThreadPool> reader_pool_;
  mutable bool in_batch_load_{false};
  mutable std::vector<ExternalDataLoadTask> pending_tasks_;
  mutable size_t pending_bytes_{0};
  mutable size_t flushed_bytes_{0};
  mutable size_t expected_total_bytes_{0};
};
#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(__wasm__)

#if defined(__wasm__)
class WasmWebGpuPluginExternalDataLoader final : public IExternalDataLoader {
 public:
  bool CanLoad(const OrtMemoryInfo& target_memory_info) const override {
    return target_memory_info.device.Type() == OrtDevice::GPU &&
           target_memory_info.name == WEBGPU_BUFFER;
  }

  bool SupportsDataType(int32_t tensor_data_type) const override {
    // Fall back to CPU staging for BOOL so NormalizeBoolTensorIfNeeded normalizes non-{0, 1} bytes.
    return tensor_data_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
  }

  Status LoadTensor(const Env& env,
                    const std::filesystem::path& data_file_path,
                    FileOffsetType data_offset,
                    SafeInt<size_t> data_length,
                    Tensor& tensor) const override {
    const size_t byte_size = static_cast<size_t>(data_length);
#if defined(ORT_WASM_JSPI)
    // JSPI passes offset and length as IEEE-754 doubles, supporting >4 GiB Blobs up to Number.MAX_SAFE_INTEGER.
    constexpr uint64_t kMaxJsSafeInteger = (uint64_t{1} << 53) - 1;
    if (data_offset < 0 ||
        static_cast<uint64_t>(data_offset) > kMaxJsSafeInteger ||
        byte_size > kMaxJsSafeInteger - static_cast<uint64_t>(data_offset)) {
      return ORT_MAKE_STATUS(
          ONNXRUNTIME, INVALID_ARGUMENT,
          "External initializer offset and size exceed the safe JavaScript integer range.");
    }
#else
    // Match the 32-bit Wasm initializer limit before non-JSPI builds narrow offsets to int32_t.
    constexpr uint64_t kWasmOffsetLimit = uint64_t{1} << 32;
    if (data_offset < 0 ||
        static_cast<uint64_t>(data_offset) >= kWasmOffsetLimit ||
        byte_size >= kWasmOffsetLimit - static_cast<uint64_t>(data_offset)) {
      return ORT_MAKE_STATUS(
          ONNXRUNTIME, INVALID_ARGUMENT,
          "External initializer offset and size are out of bounds or cannot be read in full (>4GB).");
    }
#endif

    if (tensor.Location().device.Type() != OrtDevice::GPU ||
        tensor.Location().name != WEBGPU_BUFFER) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Unsupported tensor location: ", tensor.Location().ToString());
    }

    return LoadWebAssemblyExternalData(env, data_file_path, data_offset, data_length,
                                       ExternalDataLoadType::WEBGPU_BUFFER, tensor.MutableDataRaw());
  }
};
#endif  // defined(__wasm__)

}  // namespace

std::unique_ptr<onnxruntime::IExternalDataLoader> PluginExecutionProvider::GetExternalDataLoader() const {
#if defined(ORT_MINIMAL_BUILD)
  return nullptr;
#elif defined(__wasm__)
  // Mirror the built-in Wasm WebGPU EP direct-upload path for the static WebGPU plugin until
  // external data loading is negotiated through the plugin EP API.
  if (Type() == kWebGpuExecutionProvider) {
    return std::make_unique<WasmWebGpuPluginExternalDataLoader>();
  }
  return nullptr;
#else
  // PluginExternalDataLoader slices destination tensors via raw byte-pointer arithmetic and uses CUDA-specific
  // copy_only stream options, so restrict automatic registration to the CUDA plugin EP until those capabilities
  // are explicitly negotiated through the plugin EP API.
  if (Type() != kCudaExecutionProvider) {
    return nullptr;
  }

  if (ep_factory_.CreateDataTransfer == nullptr ||
      ep_factory_.IsStreamAware == nullptr || !ep_factory_.IsStreamAware(&ep_factory_) ||
      (ep_factory_.CreateSyncStreamForDevice == nullptr && ort_ep_->CreateSyncStreamForDevice == nullptr) ||
      (ep_factory_.CreateAllocator == nullptr && ort_ep_->CreateAllocator == nullptr)) {
    return nullptr;
  }

  const OrtEpDevice* target_ep_device = nullptr;
  for (const auto* ep_device : ep_devices_) {
    if (ep_device != nullptr &&
        ep_device->device_memory_info != nullptr &&
        ep_device->host_accessible_memory_info != nullptr &&
        ep_device->device_memory_info->device.Type() == OrtDevice::GPU &&
        ep_device->device_memory_info->device.Vendor() == OrtDevice::VendorIds::NVIDIA &&
        !ep_device->device_memory_info->device.UsesCpuMemory()) {
      target_ep_device = ep_device;
      break;
    }
  }
  if (target_ep_device == nullptr) {
    return nullptr;
  }

  // The loader claims initializers, so only enable it when the plugin can actually perform the transfers it needs:
  // pinned host to device for the pipelined path and pageable CPU to device for the fallback path.
  OrtDataTransferImpl* data_transfer_impl = nullptr;
  if (OrtStatus* status = ep_factory_.CreateDataTransfer(&ep_factory_, &data_transfer_impl); status != nullptr) {
    LOGS(GetEpLoggerOrDefault(), WARNING) << "Plugin EP external data loader disabled: CreateDataTransfer failed: "
                                          << ToStatusAndRelease(status).ErrorMessage();
    return nullptr;
  }
  plugin_ep::OrtDataTransferImplUniquePtr owned_data_transfer_impl{data_transfer_impl};
  if (owned_data_transfer_impl == nullptr || owned_data_transfer_impl->Release == nullptr ||
      owned_data_transfer_impl->CanCopy == nullptr || owned_data_transfer_impl->CopyTensors == nullptr) {
    return nullptr;
  }
  auto data_transfer = std::make_unique<plugin_ep::DataTransfer>(std::move(owned_data_transfer_impl));
  const OrtDevice& target_device = target_ep_device->device_memory_info->device;
  if (!data_transfer->CanCopy(target_ep_device->host_accessible_memory_info->device, target_device) ||
      !data_transfer->CanCopy(OrtDevice(), target_device)) {
    return nullptr;
  }

  size_t reading_threads = ExternalDataLoaderOptions::GetDefaultReadingThreads();
  bool reading_threads_explicit = false;
  if (auto it = provider_options_.find("external_data_loader_reading_threads");
      it != provider_options_.end()) {
    size_t parsed = 0;
    if (ExternalDataLoaderOptions::ParseReadingThreads(
            it->second, "external_data_loader_reading_threads", parsed)
            .IsOK()) {
      reading_threads = parsed;
      reading_threads_explicit = true;
    }
  }

  size_t pinned_memory_bytes = ExternalDataLoaderOptions::kDefaultPinnedMemoryBytes;
  bool pinned_memory_bytes_explicit = false;
  if (auto it = provider_options_.find("external_data_loader_pinned_memory_bytes");
      it != provider_options_.end()) {
    size_t parsed = 0;
    if (ExternalDataLoaderOptions::ParsePinnedMemoryBytes(
            it->second, "external_data_loader_pinned_memory_bytes", parsed)
            .IsOK()) {
      pinned_memory_bytes = parsed;
      pinned_memory_bytes_explicit = true;
    }
  }

  size_t chunk_bytes = ExternalDataLoaderOptions::kDefaultChunkBytes;
  bool chunk_bytes_explicit = false;
  if (auto it = provider_options_.find("external_data_loader_chunk_bytes");
      it != provider_options_.end()) {
    size_t parsed = 0;
    if (ExternalDataLoaderOptions::ParseChunkBytes(
            it->second, "external_data_loader_chunk_bytes", parsed)
            .IsOK()) {
      chunk_bytes = parsed;
      chunk_bytes_explicit = true;
    }
  }

  if (reading_threads == 0) {
    return nullptr;
  }

  return std::make_unique<PluginExternalDataLoader>(
      ort_ep_.get(), ep_factory_,
      *target_ep_device->device_memory_info,
      *target_ep_device->host_accessible_memory_info,
      std::move(data_transfer),
      reading_threads,
      pinned_memory_bytes,
      chunk_bytes,
      reading_threads_explicit,
      pinned_memory_bytes_explicit,
      chunk_bytes_explicit,
      GetEpLoggerOrDefault());
#endif
}

std::vector<AllocatorPtr> PluginExecutionProvider::CreatePreferredAllocators() {
  std::vector<AllocatorPtr> allocators;
  allocators.reserve(allocator_mem_infos_.size());

#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)
  // Identify the OrtEp the allocators are created for so a factory shared by several sessions can bind each allocator
  // to the right session state instead of guessing from device-wide queues.
  OrtKeyValuePairs allocator_options_storage;
  if (session_arena_options_) {
    allocator_options_storage = *session_arena_options_;
  }
  allocator_options_storage.Add("ep_instance_id",
                                std::to_string(reinterpret_cast<uintptr_t>(ort_ep_.get())).c_str());
  const OrtKeyValuePairs* allocator_options = &allocator_options_storage;
#else
  const OrtKeyValuePairs* allocator_options = session_arena_options_ ? &*session_arena_options_ : nullptr;
#endif

  auto* ep_factory = &ep_factory_;

  for (const auto* memory_info : allocator_mem_infos_) {
    AllocatorPtr alloc_ptr;
    ORT_THROW_IF_ERROR(ep_allocator_utils::CreateAndWrapEpAllocator(ort_ep_.get(), *ep_factory, *memory_info,
                                                                    allocator_options, alloc_ptr));
    if (alloc_ptr != nullptr) {
      allocators.push_back(std::move(alloc_ptr));
    }
  }

  return allocators;
}

void PluginExecutionProvider::RegisterStreamHandlers(IStreamCommandHandleRegistry& registry,
                                                     AllocatorMap& /*allocators*/) const {
  if (ep_factory_.IsStreamAware == nullptr || !ep_factory_.IsStreamAware(&ep_factory_)) {
    return;
  }

  for (const auto* mem_info : allocator_mem_infos_) {
    if (mem_info->device.UsesCpuMemory()) {
      // CPU memory does not need a stream
      continue;
    }

    if (!ort_ep_->CreateSyncStreamForDevice && !ep_factory_.CreateSyncStreamForDevice) {
      ORT_THROW("The OrtEpFactory is stream aware, but did not provide CreateSyncStreamForDevice.");
    }

    auto device_type = mem_info->device.Type();

    registry.RegisterCreateStreamFn(
        device_type,
        [this](const OrtDevice& device) {
          OrtSyncStreamImpl* stream = nullptr;
          const OrtMemoryDevice* memory_device = static_cast<const OrtMemoryDevice*>(&device);

          // prefer OrtEp function if available, otherwise fall back to using the OrtEpFactory implementation.
          OrtStatus* status = ort_ep_->CreateSyncStreamForDevice
                                  ? ort_ep_->CreateSyncStreamForDevice(ort_ep_.get(), memory_device, &stream)
                                  : ep_factory_.CreateSyncStreamForDevice(&ep_factory_, memory_device,
                                                                          /*stream_options*/ nullptr, &stream);

          ORT_ENFORCE(status == nullptr && stream != nullptr,
                      "Error creating sync stream for device: ", ToStatusAndRelease(status).ToString());
          return std::make_unique<plugin_ep::Stream>(device, *stream, *GetLogger()->ToExternal());
        });

    registry.RegisterWaitFn(device_type, device_type, plugin_ep::Notification::WaitNotificationOnDevice);
    registry.RegisterWaitFn(device_type, OrtDevice::CPU, plugin_ep::Notification::WaitNotificationOnHost);
  }
}

std::string PluginExecutionProvider::GetCompiledModelCompatibilityInfo(const onnxruntime::GraphViewer& graph_viewer) const {
  if (ort_ep_->GetCompiledModelCompatibilityInfo == nullptr) {
    // Plugin EP did not provide an implementation of this function, so we call a default implementation.
    return Base::GetCompiledModelCompatibilityInfo(graph_viewer);
  }
  std::unique_ptr<EpGraph> ep_graph = nullptr;
  auto ort_status = EpGraph::Create(graph_viewer, ep_graph);
  if (!ort_status.IsOK()) {
    LOGS(GetEpLoggerOrDefault(), ERROR) << "Failed to create EpGraph: " << ort_status.ToString();
    return {};
  }
  // Call EP plugin's OrtEp::GenerateCompiledModelCompatibilityInfo() function.
  std::string compatibility_info_string;
  compatibility_info_string = ort_ep_->GetCompiledModelCompatibilityInfo(ort_ep_.get(), ep_graph.get());
  return compatibility_info_string;
}

Status PluginExecutionProvider::ValidateCompiledModelCompatibilityInfo(const std::string& compatibility_info,
                                                                       OrtCompiledModelCompatibility& model_compatibility) const {
  if (ep_factory_.ValidateCompiledModelCompatibilityInfo == nullptr) {
    // Plugin EP did not provide an implementation of this function, so we call a default implementation.
    return Base::ValidateCompiledModelCompatibilityInfo(compatibility_info, model_compatibility);
  }
  // Delegate to the EP factory's validation method, passing hardware devices derived from our ep_devices_
  std::vector<const OrtHardwareDevice*> hardware_devices;
  hardware_devices.reserve(ep_devices_.size());
  for (const auto* ep_device : ep_devices_) {
    hardware_devices.push_back(ep_device->device);
  }
  ORT_RETURN_IF_ERROR(ToStatusAndRelease(ep_factory_.ValidateCompiledModelCompatibilityInfo(&ep_factory_,
                                                                                            hardware_devices.data(),
                                                                                            hardware_devices.size(),
                                                                                            compatibility_info.c_str(),
                                                                                            &model_compatibility)));
  return Status::OK();
}

const OrtEp* PluginExecutionProvider::GetOrtEp() const {
  return ort_ep_.get();
}

std::unique_ptr<profiling::EpProfiler> PluginExecutionProvider::GetProfiler() {
  if (ort_ep_->ort_version_supported < 25 || ort_ep_->CreateProfiler == nullptr) {
    return {};
  }

  const logging::Logger& logger = GetEpLoggerOrDefault();
  OrtEpProfilerImpl* profiler_impl = nullptr;
  Status status = ToStatusAndRelease(ort_ep_->CreateProfiler(ort_ep_.get(), &profiler_impl));

  if (!status.IsOK()) {
    LOGS(logger, ERROR) << "OrtEp::CreateProfiler for " << Type() << " returned an error status: "
                        << status.ErrorMessage();
    return {};
  }

  if (profiler_impl == nullptr) {
    return {};  // plugin EP doesn't have a profiler
  }

  std::unique_ptr<PluginEpProfiler> ep_profiler;
  status = PluginEpProfiler::Create(*profiler_impl, logger, Type(), /*out*/ ep_profiler);
  if (!status.IsOK()) {
    LOGS(logger, ERROR) << status.ErrorMessage();
    return {};
  }

  return ep_profiler;
}

ProviderOptions PluginExecutionProvider::GetProviderOptions() const {
  return provider_options_;
}

bool PluginExecutionProvider::IsGraphCaptureEnabled() const {
  if (ort_ep_->ort_version_supported < 26 || ort_ep_->IsGraphCaptureEnabled == nullptr) {
    return false;
  }

  if (!ort_ep_->IsGraphCaptureEnabled(ort_ep_.get())) {
    return false;
  }

  // Validate that the EP also implements IsGraphCaptured and ReplayGraph. Without these,
  // ORT-managed graph capture/replay cannot function correctly.
  if (ort_ep_->IsGraphCaptured == nullptr || ort_ep_->ReplayGraph == nullptr) {
    std::string missing;
    if (ort_ep_->IsGraphCaptured == nullptr) missing += "OrtEp::IsGraphCaptured ";
    if (ort_ep_->ReplayGraph == nullptr) missing += "OrtEp::ReplayGraph";
    LOGS(GetEpLoggerOrDefault(), WARNING)
        << Type() << " returned true from OrtEp::IsGraphCaptureEnabled but did not implement "
        << missing << ". ORT will not use this EP for graph capture/replay.";
    return false;
  }

  return true;
}

bool PluginExecutionProvider::IsGraphCaptured(int graph_annotation_id) const {
  if (ort_ep_->ort_version_supported < 26 || ort_ep_->IsGraphCaptured == nullptr) {
    return false;
  }
  return ort_ep_->IsGraphCaptured(ort_ep_.get(), graph_annotation_id);
}

Status PluginExecutionProvider::ReplayGraph(int graph_annotation_id, bool sync) {
  if (ort_ep_->ort_version_supported < 26 || ort_ep_->ReplayGraph == nullptr) {
    return Base::ReplayGraph(graph_annotation_id, sync);
  }
  ORT_RETURN_IF_ERROR(ToStatusAndRelease(ort_ep_->ReplayGraph(ort_ep_.get(), graph_annotation_id)));
  if (sync) {
    ORT_RETURN_IF_ERROR(Sync());
  }
  return Status::OK();
}

Status PluginExecutionProvider::ReleaseCapturedGraph(int graph_annotation_id) {
  // For plugin EPs that don't implement ReleaseCapturedGraph (version < 27 or null function pointer),
  // fall back to the base class no-op implementation. This is intentional: the request is silently
  // ignored since the plugin EP doesn't support explicit graph resource release.
  if (ort_ep_->ort_version_supported < 27 || ort_ep_->ReleaseCapturedGraph == nullptr) {
    return Base::ReleaseCapturedGraph(graph_annotation_id);
  }
  return ToStatusAndRelease(ort_ep_->ReleaseCapturedGraph(ort_ep_.get(), graph_annotation_id));
}

OrtGraphCaptureNodeAssignmentPolicy PluginExecutionProvider::GetGraphCaptureNodeAssignmentPolicy() const {
  if (ort_ep_->ort_version_supported < 26 || ort_ep_->GetGraphCaptureNodeAssignmentPolicy == nullptr) {
    return OrtGraphCaptureNodeAssignmentPolicy_ALL_NODES_ON_EP;
  }

  return ort_ep_->GetGraphCaptureNodeAssignmentPolicy(ort_ep_.get());
}

}  // namespace onnxruntime
