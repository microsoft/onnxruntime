// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <gsl/span>

#include "../plugin_ep_utils.h"
#include "onnxruntime_cxx_api.h"

class ExampleEpFactory;

/// <summary>
/// Example implementation of ONNX Mul. Does not handle many things like broadcasting.
/// </summary>
struct MulKernel {
  MulKernel(const OrtApi& ort_api, const OrtLogger& logger,
            const std::unordered_map<std::string, FloatInitializer>& float_initializers,
            std::string input0_name, std::string input1_name)
      : ort_api(ort_api),
        logger(logger),
        float_initializers(float_initializers),
        input0_name(input0_name),
        input1_name(input1_name) {}

  const FloatInitializer* TryGetSavedInitializer(const std::string& name) const;

  void GetInputDataAndShape(Ort::KernelContext kernel_context, size_t index,
                            /*out*/ gsl::span<const float>& data,
                            /*out*/ std::vector<int64_t>& shape) const;

  OrtStatus* Compute(OrtKernelContext* kernel_ctx);

  const OrtApi& ort_api;
  const OrtLogger& logger;
  const std::unordered_map<std::string, FloatInitializer>& float_initializers;
  std::string input0_name;
  std::string input1_name;
};

/// <summary>
/// Kernel for EPContext nodes loaded from compiled models.
///
/// By default Compute() returns NOT_IMPLEMENTED. The test_execute_ep_context option restores
/// a versioned float32 Mul descriptor for encrypted compiled-model integration tests.
/// </summary>
struct EpContextKernel {
  EpContextKernel(const OrtApi& ort_api, const OrtLogger& logger)
      : ort_api(ort_api), logger(logger) {}

  OrtStatus* Compute(OrtKernelContext* kernel_ctx);

  const OrtApi& ort_api;
  const OrtLogger& logger;
  std::unordered_map<std::string, FloatInitializer> restored_initializers;
  std::unique_ptr<MulKernel> restored_mul;
};

/// <summary>
/// Example EP that can compile a single Mul operator.
/// </summary>
class ExampleEp : public OrtEp, public ApiPtrs {
 public:
  struct Config {
    bool enable_ep_context = false;
    bool embed_ep_context_in_model = false;
    // Deprecated "ep.enable_weightless_ep_context_nodes" option: when generating EPContext nodes, requests weightless
    // mode without selecting one (see weightless_mode).
    bool enable_weightless_ep_context_nodes = false;
    // Weightless mode selected by the app. Determines which constant initializers this EP copies.
    OrtWeightlessSupport weightless_mode = OrtWeightlessSupport_NONE;
    // Test-only: drop the constant initializers in weightless mode too (see kExampleEpTestWeightlessDropInitializers).
    bool drop_initializers_in_weightless_mode = false;
    // Value returned by GetWeightlessSupport(). Must match the kOrtEpDevice_EpMetadataKey_WeightlessSupportedModes EP
    // metadata ("all_or_external_only") reported by the factory, which ORT compares it with. ORT only falls back to the
    // older kOrtEpDevice_EpMetadataKey_WeightlessSupport key ("all", kept for apps written for earlier versions) when
    // the newer key is absent. Tests can override this value to check that ORT detects a mismatch.
    OrtWeightlessSupport weightless_support = OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY;
    bool advertise_ep_context_data_support = true;
    std::string ep_cache_data_support = "1";  // "0", "1", or "error" and "unknown_flags" to test invalid responses
    OrtReadNamedBufferFunc cache_read_func = nullptr;
    OrtWriteNamedBufferFunc cache_write_func = nullptr;
    void* cache_state = nullptr;
    bool use_default_cpu_allocator = false;
    bool test_read_ep_context_during_compile = false;
    // External-only float32 Mul fixture: writes a versioned marker and restores a kernel only for that marker.
    bool test_execute_ep_context = false;
    std::string ep_context_output_model_path;
    // Other EP configs (typically extracted from OrtSessionOptions or OrtHardwareDevice(s))
  };

  ExampleEp(ExampleEpFactory& factory, const std::string& name, const Config& config, const OrtLogger& logger,
            Ort::EpContextConfig ep_context_config);

  ~ExampleEp() = default;

  std::unordered_map<std::string, std::unique_ptr<MulKernel>>& MulKernels() {
    return mul_kernels_;
  }

  std::unordered_map<std::string, std::unique_ptr<EpContextKernel>>& EpContextKernels() {
    return ep_context_kernels_;
  }

 private:
  static const char* ORT_API_CALL GetNameImpl(const OrtEp* this_ptr) noexcept;
  static OrtStatus* ORT_API_CALL GetWeightlessSupportImpl(const OrtEp* this_ptr,
                                                          OrtWeightlessSupport* support) noexcept;
  static OrtStatus* ORT_API_CALL GetEpContextDataCallbackSupportImpl(const OrtEp* this_ptr,
                                                                     uint32_t* supported_flags) noexcept;

  static OrtStatus* ORT_API_CALL GetEpCacheDataCallbackSupportImpl(const OrtEp* this_ptr,
                                                                   uint32_t* supported_flags) noexcept;

  static OrtStatus* ORT_API_CALL CreateAllocatorImpl(_In_ OrtEp* this_ptr,
                                                     _In_ const OrtMemoryInfo* memory_info,
                                                     _Outptr_result_maybenull_ OrtAllocator** allocator) noexcept;

  static OrtStatus* ORT_API_CALL CreateSyncStreamForDeviceImpl(_In_ OrtEp* this_ptr,
                                                               _In_ const OrtMemoryDevice* memory_device,
                                                               _Outptr_ OrtSyncStreamImpl** stream) noexcept;

  static OrtStatus* ORT_API_CALL GetCapabilityImpl(OrtEp* this_ptr, const OrtGraph* graph,
                                                   OrtEpGraphSupportInfo* graph_support_info) noexcept;

  static OrtStatus* ORT_API_CALL CompileImpl(_In_ OrtEp* this_ptr, _In_ const OrtGraph** graphs,
                                             _In_ const OrtNode** fused_nodes, _In_ size_t count,
                                             _Out_writes_all_(count) OrtNodeComputeInfo** node_compute_infos,
                                             _Out_writes_(count) OrtNode** ep_context_nodes) noexcept;

  static void ORT_API_CALL ReleaseNodeComputeInfosImpl(OrtEp* this_ptr,
                                                       OrtNodeComputeInfo** node_compute_infos,
                                                       size_t num_node_compute_infos) noexcept;

  static const char* ORT_API_CALL GetCompiledModelCompatibilityInfoImpl(OrtEp* this_ptr,
                                                                        const OrtGraph* graph) noexcept;

  static OrtStatus* ORT_API_CALL SyncImpl(_In_ OrtEp* this_ptr) noexcept;

  static OrtStatus* ORT_API_CALL GetDefaultMemoryDeviceImpl(_In_ const OrtEp* this_ptr,
                                                            _Outptr_ const OrtMemoryDevice** device) noexcept;

  OrtStatus* CreateEpContextNodes(const OrtGraph* graph,
                                  gsl::span<const OrtNode*> fused_nodes,
                                  /*out*/ gsl::span<OrtNode*> ep_context_nodes);

  // Returns true if ORT should not provide constant initializers as inputs to the fused nodes, because this EP copies
  // all of them. Used for OrtNodeFusionOptions::drop_constant_initializers.
  bool DropsConstantInitializers() const;

  std::array<std::string, 2> GetMulPlan(const std::vector<Ort::ConstValueInfo>& inputs);
  bool cache_write_warning_logged_ = false;

  // If the given `OrtValueInfo` represents a constant initializer that this EP copies in the selected weightless
  // mode, this function saves a copy of the initializer data within this EP instance so that it is available during
  // inference:
  // - OrtWeightlessSupport_NONE: all constant initializers.
  // - OrtWeightlessSupport_EXTERNAL_ONLY: constant initializers stored inside the ONNX model (not external data).
  // - OrtWeightlessSupport_ALL: none.
  OrtStatus* TrySaveConstantInitializer(Ort::ConstValueInfo maybe_initializer);

  ExampleEpFactory& factory_;
  std::string name_;
  Config config_{};
  const OrtLogger& logger_;
  Ort::EpContextConfig ep_context_config_;
  std::unordered_map<std::string, std::unique_ptr<MulKernel>> mul_kernels_;
  std::unordered_map<std::string, std::unique_ptr<EpContextKernel>> ep_context_kernels_;
  std::unordered_map<std::string, FloatInitializer> float_initializers_;
  std::string compatibility_info_;  // Cached compatibility string returned by GetCompiledModelCompatibilityInfo
};
