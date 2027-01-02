// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#ifndef SHARED_PROVIDER
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "core/common/logging/logging.h"
#include "core/common/status.h"
#include "core/framework/data_transfer.h"
#include "core/framework/external_data_loader.h"
#include "core/framework/tensor.h"

namespace onnxruntime {
class GraphViewer;
struct ComputeCapability;
class KernelRegistry;
struct KernelCreateInfo;
class Node;
class GraphOptimizerRegistry;
}  // namespace onnxruntime
#else
#include <memory>
#endif

#include "core/common/basic_types.h"
#include "core/common/profiler_common.h"
#include "core/framework/allocator_utils.h"
#include "core/framework/func_api.h"
#include "core/framework/provider_options.h"
#include "core/framework/framework_provider_common.h"
#include "core/framework/stream_handles.h"
#include "core/framework/tuning_context.h"
#include "core/session/onnxruntime_c_api.h"

struct OrtEpDevice;
struct OrtRunOptions;

namespace onnxruntime {

class IResourceAccountant;

/**
   Logical device representation.
*/

// if we are export the fused function to dll, the function will still in the same binary as onnxruntime
// use std function to give execution provider some chance to capture some state.
using CreateFunctionStateFunc = std::function<int(ComputeContext*, FunctionState*)>;
using ComputeFunc = std::function<Status(FunctionState, const OrtApi*, OrtKernelContext*)>;
using DestroyFunctionStateFunc = std::function<void(FunctionState)>;

struct NodeComputeInfo {
  CreateFunctionStateFunc create_state_func;
  ComputeFunc compute_func;
  DestroyFunctionStateFunc release_state_func;
};

using RunOptions = ::OrtRunOptions;

enum class DataLayout {
  NCHW,
  NHWC,

  // NCHW is the default ONNX standard data layout. So default to it.
  Default = NCHW,
};

// Segregated optional-capability mix-in interfaces. See execution_provider_capabilities.h.
class IGraphCaptureCapability;
class ITuningCapability;
class IDataLayoutCapability;
class ICompileCapability;

class IExecutionProvider {
 protected:
  IExecutionProvider(const std::string& type)
      : IExecutionProvider(type, OrtDevice()) {}

  IExecutionProvider(const std::string& type, OrtDevice device)
      : default_device_(device), type_{type} {
  }

  IExecutionProvider(const std::string& type, OrtDevice device, const logging::Logger& logger)
      : default_device_(device), type_{type}, logger_{&logger} {
  }

  IExecutionProvider(const std::string& type, OrtDevice device,
                     std::vector<const OrtEpDevice*> ep_devices, const logging::Logger& logger)
      : default_device_(device), ep_devices_{ep_devices}, type_{type}, logger_{&logger} {
  }

  /*
     default device for this ExecutionProvider
  */
  const OrtDevice default_device_;

 private:
  /*
     The OrtEpDevice instances selected for this execution provider. The EP may use only some of these devices,
     or choose a different device through its own options. Set by the constructor for plugin EPs and by
     SetEpDevices for EPs created through an internal OrtEpFactory.
  */
  std::vector<const OrtEpDevice*> ep_devices_;

 public:
  virtual ~IExecutionProvider() = default;

  /**
   * Returns a data transfer object that implements methods to copy to and
   * from this device.
   * If no copy is required for the successful operation of this provider,
   * return a nullptr.
   */
  virtual std::unique_ptr<onnxruntime::IDataTransfer> GetDataTransfer() const {
    return nullptr;
  }

  /**
   * Returns an external data loader object that implements methods to load data from external sources.
   *
   * By default, framework will handle external data loading by loading the data into CPU memory and then copying
   * it to the target device if required. So in most cases, it's not necessary to override this method. Specifically,
   * in WebAssembly build, because the memory is limited and Web platform supports loading data from external sources
   * directly into GPU memory, this method is overridden to provide a custom external data loader to avoid the extra
   * CPU memory usage.
   *
   * The session requests a fresh loader for each graph initialization attempt. It owns the returned loader and
   * destroys it after initializing the main graph and its subgraphs, including on failure. The loader is not
   * retained for inference, and must finish any outstanding work before its destruction completes.
   */
  virtual std::unique_ptr<onnxruntime::IExternalDataLoader> GetExternalDataLoader() const {
    return nullptr;
  }

  /**
   * Interface for performing kernel lookup within kernel registries.
   * Abstracts away lower-level details about kernel registries and kernel matching.
   */
  class IKernelLookup {
   public:
    /**
     * Given `node`, try to find a matching kernel for this EP.
     * The return value is non-null if and only if a matching kernel was found.
     */
    virtual const KernelCreateInfo* LookUpKernel(const Node& node) const = 0;

   protected:
    ~IKernelLookup() = default;
  };

  /**
     Get execution provider's capability for the specified <graph>.
     Return a bunch of IndexedSubGraphs <*this> execution provider can run if
     the sub-graph contains only one node or can fuse to run if the sub-graph
     contains more than one node. The node indexes contained in sub-graphs may
     have overlap, and it's ONNXRuntime's responsibility to do the partition
     and decide whether a node will be assigned to <*this> execution provider.
     For kernels registered in a kernel registry, `kernel_lookup` must be used
     to find a matching kernel for this EP.

     The graph_optimizer_registry is designed for enabling L2+ graph optimizations tailored for EPs.
     These optimizations are applied after the graph partitioner assigns ComputeCapability to the EP
     and before EP's "Compile" or fusion.

     Steps to use graph_optimizer_registry and create the optimization ComputeCapability:
     1. Lookup Optimizer: The EP calls provider bridge API to lookup pre-defined optimizer by name and get selection function.
        - Example: g_host->GetOptimizerByName(optimizer_name, graph_optimizer_registry, selection_func)
     2. Run Selection Function: The EP executes the selection function to obtain the selection ComputeCapability.
        - ComputeCapability.optimize_func would be set by the optimizer to the function that does the optimization.
     3. Create Optimization ComputeCapability: The EP uses the selection ComputeCapability to create the optimization ComputeCapability.
     4. Return ComputeCapability: The EP returns the final ComputeCapability, with nodes_to_optimize set to the optimization ComputeCapability.

     Note: For more detailed implementations of using graph_optimizer_registry, please refer to TensorRT EP.
  */
  virtual std::vector<std::unique_ptr<ComputeCapability>>
  GetCapability(const onnxruntime::GraphViewer& graph_viewer,
                const IKernelLookup& kernel_lookup,
                const GraphOptimizerRegistry& graph_optimizer_registry,
                IResourceAccountant* resource_accountant = nullptr) const;

  /**
     Get kernel registry per execution provider type.
     The KernelRegistry share pointer returned is shared across sessions.

     NOTE: this approach was taken to achieve the following goals,
     1. The execution provider type based kernel registry should be shared
     across sessions.
     Only one copy of this kind of kernel registry exists in ONNXRuntime
     with multiple sessions/models.
     2. Adding an execution provider into ONNXRuntime does not need to touch ONNXRuntime
     framework/session code.
     3. onnxruntime (framework/session) does not depend on any specific
     execution provider lib.
  */
  virtual std::shared_ptr<KernelRegistry> GetKernelRegistry() const { return nullptr; }

  /**
     Get the device id of current execution provider
  */
  virtual int GetDeviceId() const { return default_device_.Id(); }

  /**
   * Get the OrtDevice the execution provider was registered with.
   */
  const OrtDevice& GetDevice() const { return default_device_; }

  /**
   * Returns the OrtEpDevice instances selected for this execution provider.
   * Returns an empty list if the provider was created without OrtEpDevice instances.
   */
  const std::vector<const OrtEpDevice*>& GetEpDevices() const { return ep_devices_; }

  /**
   * Replaces the list returned by GetEpDevices() with a copy of the selected
   * OrtEpDevice pointers. The OrtEpDevice instances must remain valid as long
   * as the provider exists.
   * EpFactoryInternal calls this during provider creation. PluginExecutionProvider
   * initializes this list in its constructor and keeps a separate copy of the
   * pointers for its own use.
   */
  void SetEpDevices(gsl::span<const OrtEpDevice* const> ep_devices) {
    ep_devices_.assign(ep_devices.begin(), ep_devices.end());
  }

  /**
     Get execution provider's configuration options.
   */
  virtual ProviderOptions GetProviderOptions() const { return {}; }

  /**
     Get provider specific custom op domain list.
     Provider has the responsibility to release OrtCustomOpDomain instances it creates.

     NOTE: In the case of ONNX model having EP specific custom nodes and don't want to ask user to register those nodes,
     EP might need to a way to register those custom nodes. This API is added for the purpose where EP can use it to
     leverage ORT custom op to register those custom nodes with one or more custom op domains.

     For example, TensorRT EP uses this API to support TRT plugins where each custom op is mapped to TRT plugin and no
     kernel implementation is needed for custom op since the real implementation is inside TRT. This custom op acts as
     a role to help pass ONNX model validation.
   */
  virtual void GetCustomOpDomainList(std::vector<OrtCustomOpDomain*>& /*provider custom op domain list*/) const {};

  /**
     Returns an opaque handle whose exact type varies based on the provider
     and is interpreted accordingly by the corresponding kernel implementation.
     For Direct3D operator kernels, this may return an IUnknown supporting
     QueryInterface to ID3D12GraphicsCommandList1.
  */
  virtual const void* GetExecutionHandle() const noexcept {
    return nullptr;
  }

  /**
     @return type of the execution provider; should match that set in the node
     through the SetExecutionProvider API. Example valid return values are:
     kCpuExecutionProvider, kCudaExecutionProvider
  */
  const std::string& Type() const { return type_; }

  /**
     Blocks until the device has completed all preceding requested tasks.
     Currently this is primarily used by the IOBinding object to ensure that all
     inputs have been copied to the device before execution begins.
  */
  virtual common::Status Sync() const { return Status::OK(); }

  /**
     Called when InferenceSession::Run started
     NOTE that due to async execution in provider, the actual work of previous
     Run may not be finished on device This function should be regarded as the
     point after which a new Run would start to submit commands from CPU
  */
  virtual common::Status OnRunStart(const onnxruntime::RunOptions& /*run_options*/) { return Status::OK(); }

  /**
     Called when InferenceSession::Run ended
     NOTE that due to async execution in provider, the actual work of this Run
     may not be finished on device This function should be regarded as the point
     that all commands of current Run has been submmited by CPU
  */
  virtual common::Status OnRunEnd(bool /*sync_stream*/, const onnxruntime::RunOptions& /*run_options*/) {
    return Status::OK();
  }

  /**
     Called when InferenceSession::SetEpDynamicOptions is called
  */
  virtual common::Status SetEpDynamicOptions(gsl::span<const char* const> /*keys*/,
                                             gsl::span<const char* const> /*values*/) {
    return Status::OK();
  }

  /**
     Indicate whether graph capture/replay (for example, CUDA graph capture) is
     enabled for the provider.

     See also IGraphCaptureCapability / GetGraphCaptureCapability() in
     execution_provider_capabilities.h, the segregated mix-in that groups this and
     the other graph-capture methods below.
   */
  virtual bool IsGraphCaptureEnabled() const { return false; }

  /**
     Indicate whether the graph has been captured and instantiated.
   */
  virtual bool IsGraphCaptured(int /*graph_annotation_id*/) const { return false; }

  /**
     Run the instantiated graph.
     @param sync If true, synchronize the device/stream after replay to ensure completion before returning.
                 If false, the caller is responsible for synchronization.
                 EPs that always replay synchronously may ignore this parameter.
   */
  virtual common::Status ReplayGraph(int /*graph_annotation_id*/, bool /*sync*/ = true) {
    return Status::OK();
  }

  /**
     Release a previously captured graph and its associated resources.
     Called when the caller no longer needs the captured graph for the given annotation ID.

     Thread safety: For EPs where ConcurrentRunSupported() returns true, this method may be
     called concurrently with Run(). The EP is responsible for its own synchronization in
     that case. For non-concurrent EPs, the session serializes calls via session_mutex_.
   */
  virtual common::Status ReleaseCapturedGraph(int /*graph_annotation_id*/) {
    return Status::OK();
  }

  /**
     Get the node assignment validation policy for graph capture.
     When graph capture is enabled, ORT validates that nodes are assigned to EPs
     in a way compatible with graph capture. This tells ORT which policy to apply.
   */
  virtual OrtGraphCaptureNodeAssignmentPolicy GetGraphCaptureNodeAssignmentPolicy() const {
    return OrtGraphCaptureNodeAssignmentPolicy_ALL_NODES_ON_EP;
  }

  /**
     Called when session creation is complete
     This provides an opportunity for execution providers to optionally synchronize and
     clean up its temporary resources to reduce memory and ensure the first run is fast.
  */
  virtual common::Status OnSessionInitializationEnd() { return Status::OK(); }

  struct FusedNodeAndGraph {
    const std::reference_wrapper<onnxruntime::Node> fused_node;
    // GraphViewer that filters the full graph to the nodes that are covered by 'node'
    const std::reference_wrapper<GraphViewer> filtered_graph;
  };

  // Fusion approach that is supported
  // !!! The "Function" FusionStyle is deprecated.
  // !!! If your EP is using this fusion style, please migrate it to "FilteredGraphViewer" style.
  enum class FusionStyle {
    // The node fusion will create an onnxruntime::Function based Node that contains a completely new Graph instance
    // in the Node body. The original nodes and initializers are copied to the new Graph instance in Function::Body().
    // A GraphProto can be produced from the Node body.
    Function,

    // The node fusion will create a new Node that defines the inputs and outputs using the IndexedSubGraph
    // that GetCapability returned. The Node will not be onnxruntime::Function based so will have no Body().
    // Instead a GraphViewer that filters the full Graph to the fused Nodes will be created.
    // This is significantly cheaper as it doesn't incur the cost of creating a new Graph instance,
    // and can be supported in a minimal build.
    FilteredGraphViewer
  };

  virtual FusionStyle GetFusionStyle() const {
    // All the ORT build in EP has migrate to FilteredGraphViewer style.
    // For newer EPs, please avoid use Function style as it is deprecated.
    return FusionStyle::FilteredGraphViewer;
  }

#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)
  /**
  Given a collection of fused Nodes and the respective GraphViewer instance for the nodes that were fused,
  return create_state/compute/release_state func for each node.
  @remarks This is now the default interface when execution provider wants to compile nodes
           for both minimal build and complete ort build.

           Do NOT cache the GraphViewer in FusedNodeAndGraph.filtered_graph in any of the NodeComputeInfo functions
           as it is only valid for the duration of the call to Compile.

           See also ICompileCapability / GetCompileCapability() in
           execution_provider_capabilities.h, the segregated mix-in that groups the compilation methods.
  */
  virtual common::Status Compile(const std::vector<FusedNodeAndGraph>& fused_nodes_and_graphs,
                                 std::vector<NodeComputeInfo>& node_compute_funcs);

  /**
   * Get the compatibility info for a compiled model.
   *
   * The execution provider determines this value, which denotes the compatibility of the compiled model with the EP.
   * This is stored in the model metadata under a key associated with the EP type.
   */
  virtual std::string GetCompiledModelCompatibilityInfo(const onnxruntime::GraphViewer& graph_viewer) const {
    // graph_viewer and model_metadata are not used in the default implementation.
    ORT_UNUSED_PARAMETER(graph_viewer);
    // Default implementation returns empty string
    return std::string();
  }

  /**
   * Validate the compatibility of a compiled model with this execution provider.
   */
  virtual common::Status ValidateCompiledModelCompatibilityInfo(const std::string& /*compatibility_info*/,
                                                                OrtCompiledModelCompatibility& model_compatibility) const {
    // Default implementation indicates this EP does not support model compatibility validation
    model_compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
    return Status::OK();
  }

#endif

  void SetLogger(const logging::Logger* logger) {
    logger_ = logger;
  }

  const logging::Logger* GetLogger() const {
    return logger_;
  }

  virtual std::unique_ptr<profiling::EpProfiler> GetProfiler() {
    return {};
  }

  /**
     Return the data layout preferred by this EP.

     See also IDataLayoutCapability / GetDataLayoutCapability() in
     execution_provider_capabilities.h, the segregated mix-in that groups
     GetPreferredLayout() and ShouldConvertDataLayoutForOp().
   */
  virtual DataLayout GetPreferredLayout() const {
    // EPs which prefer a different layout should override to return their preferred layout.
    return DataLayout::Default;
  }

  /**
    Given an op with domain `domain` and type `op_type`, determine whether an associated node's data layout should be
    converted to `target_data_layout`.
    If the EP prefers a non-default data layout (see `GetPreferredLayout()`), this function will be called during
    layout transformation with `target_data_layout` set to the EP's preferred data layout.
    A return value of `std::nullopt` indicates that this decision is left to ORT.
  */
  virtual std::optional<bool> ShouldConvertDataLayoutForOp(std::string_view /*domain*/,
                                                           std::string_view /*op_type*/,
                                                           DataLayout /*target_data_layout*/) const {
    return std::nullopt;
  }

  virtual void RegisterStreamHandlers(IStreamCommandHandleRegistry& /*stream_handle_registry*/, AllocatorMap&) const {}

  /** Does the EP support concurrent calls to InferenceSession::Run to execute the model.
   */
  virtual bool ConcurrentRunSupported() const { return true; }

#if !defined(ORT_MINIMAL_BUILD)
  /** Does the EP device meet the hardware capability requirements for MoE CPU/GPU offload.
      MoE offload is not available in minimal builds, so this is excluded to avoid growing the vtable.
   */
  virtual bool SupportsMoeOffload() const { return true; }
#endif  // !defined(ORT_MINIMAL_BUILD)

  /**
   * Return the tuning context which holds all TunableOp state.
   * This const accessor retains a mutable context pointer; constness does not
   * prevent tuning-state mutation or imply thread-safe access to that context.
   *
   * See also ITuningCapability / GetTuningCapability() in
   * execution_provider_capabilities.h, the segregated mix-in.
   */
  virtual ITuningContext* GetTuningContext() const {
    return nullptr;
  }

  /**
   * Return the appropriate OrtDevice object given OrtMemType.
   */
  virtual OrtDevice GetOrtDeviceByMemType(OrtMemType mem_type) const {
    if (mem_type == OrtMemTypeCPUInput || mem_type == OrtMemTypeCPUOutput) {
      return OrtDevice();  // default return CPU device.
    }
    return default_device_;
  };

  /**
   * Create Preferred allocators for the current Execution Provider
   * This function is a stateless function which creates new instances of Allocator, without storing them in EP.
   */
  virtual std::vector<AllocatorPtr> CreatePreferredAllocators() { return std::vector<AllocatorPtr>(); };

  /**
   * Get the array of pointers for EPContext nodes
   * EP needs to implement this if has the requirement to generate the context cache model. Otherwise leave it.
   * Default return an empty vector if not provided by the Execution Provider
   */
  virtual const InlinedVector<const Node*> GetEpContextNodes() const {
    return InlinedVector<const Node*>();
  }

  /**
   * Returns the underlying OrtEp instance if this IExecutionProvider wraps a plugin EP.
   * Otherwise, returns a nullptr (default implementation).
   * This is used to retrieve the OrtEp instance from a OrtKernelInfo instance in a plugin EP's kernel implementation.
   */
  virtual const OrtEp* GetOrtEp() const {
    return nullptr;
  }

  /** Returns support for application-managed external EPContext data. */
  virtual Status GetEpContextDataCallbackSupport(uint32_t& supported_flags) const {
    supported_flags = OrtEpContextDataCallbackSupportFlags_NONE;
    return Status::OK();
  }

  /**
   * Reports provider-specific EPContext data callback requirements before GetCapability(), including AOT discovery.
   *
   * This query must not have side effects. Report READ if capability discovery may read external context data.
   * Report WRITE if the EP's effective configuration produces external EPContext data without a Compile() call
   * (e.g. as a side effect of GetCapability() or GetEpContextNodes()), independently of ORT's embed mode. ORT uses
   * a WRITE result here to validate write-callback support before such side effects can occur. Embedded EPContext
   * data does not require either flag.
   */
  virtual uint32_t GetEpContextDataCallbackRequirements(const GraphViewer&) const {
    return OrtEpContextDataCallbackSupportFlags_NONE;
  }

#if !defined(ORT_MINIMAL_BUILD)
  /**
   * External data that the EPContext nodes generated by this EP need at runtime, besides the initializers that ORT
   * copies into the EPContext model. For example, an EP that keeps references to initializer data in weightless mode
   * needs the source model or its external data files. ORT records them in the "external_dependencies" metadata of the
   * generated EPContext model (kOrtModelMetadata_ExternalDependencies).
   */
  struct EpContextExternalDependencies {
    bool source_model = false;      // The source (original) ONNX model.
    bool external_weights = false;  // External data files with initializer data.
  };

  virtual EpContextExternalDependencies GetEpContextExternalDependencies() const {
    return {};
  }
#endif  // !defined(ORT_MINIMAL_BUILD)

  // --- Segregated optional-capability query hooks (Interface Segregation) ---
  // Each hook returns a pointer to a narrow capability mix-in (defined in
  // execution_provider_capabilities.h) when this EP supports the corresponding
  // optional capability, or nullptr otherwise. They let callers depend only on
  // the capability they need instead of the full IExecutionProvider surface.
  // The legacy per-capability virtuals above are retained for compatibility;
  // source migration can be incremental, but internal EP/runtime binaries must
  // be rebuilt together. Mix-ins add polymorphic subobjects/pointer adjustment;
  // these hooks make optional support explicit, not a memory/performance claim.

  /** Return this EP's graph-capture/replay capability, or nullptr if unsupported.
      Non-const because the capability exposes mutating operations (graph replay/release). */
  virtual IGraphCaptureCapability* GetGraphCaptureCapability() noexcept { return nullptr; }

  /** Return this EP's TunableOp tuning capability, or nullptr if unsupported.
      The const capability pointer matches the legacy const accessor, but
      GetTuningContext() still returns mutable ITuningContext*. Constness is
      shallow and does not prevent context mutation or add synchronization. */
  virtual const ITuningCapability* GetTuningCapability() const noexcept { return nullptr; }

  /** Return this EP's data-layout preference capability, or nullptr if unsupported.
      Const and returning a const pointer: data-layout preference is a read-only
      query, so it must not permit mutating the EP through a const reference. */
  virtual const IDataLayoutCapability* GetDataLayoutCapability() const noexcept { return nullptr; }

#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)
  /** Return this EP's subgraph-compilation capability, or nullptr if unsupported. */
  virtual ICompileCapability* GetCompileCapability() noexcept { return nullptr; }
#endif

 private:
  const std::string type_;

  // It will be set when this object is registered to a session
  const logging::Logger* logger_ = nullptr;
};
}  // namespace onnxruntime
