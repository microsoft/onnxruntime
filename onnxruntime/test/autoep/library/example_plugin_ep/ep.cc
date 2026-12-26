// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ep.h"

#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../ep_context_data_utils.h"
#include "ep_factory.h"
#include "ep_stream_support.h"
#include "ep_test_hooks.h"

extern std::atomic<uint64_t> g_sync_count;

namespace {
constexpr std::string_view kTestMulPayload = "ort-test-mul-float32-v1";
constexpr size_t kMaxMulPlanBytes = 4096;
constexpr std::string_view kMulPlanMagic = "example-ep-mul-plan-v1";

// Limit allocations before invoking untrusted storage, and retain ownership even on partial-error results.
struct CacheReadAllocator : OrtAllocator {
  explicit CacheReadAllocator(OrtAllocator* backing_allocator) : OrtAllocator{}, backing(backing_allocator) {
    version = ORT_API_VERSION;
    Alloc = AllocImpl;
    Free = FreeImpl;
    Info = InfoImpl;
    Reserve = AllocImpl;
  }
  static void* ORT_API_CALL AllocImpl(OrtAllocator* allocator, size_t size) noexcept {
    auto& self = *static_cast<CacheReadAllocator*>(allocator);
    if (size == 0 || size > kMaxMulPlanBytes || self.buffer != nullptr) {
      return nullptr;
    }
    try {
      self.buffer = self.backing->Alloc(self.backing, size);
    } catch (...) {
      return nullptr;
    }
    self.size = self.buffer != nullptr ? size : 0;
    if (self.buffer != nullptr) {
      RecordEpCacheBufferAllocated();
    }
    return self.buffer;
  }
  static void ORT_API_CALL FreeImpl(OrtAllocator* allocator, void* buffer) {
    auto& self = *static_cast<CacheReadAllocator*>(allocator);
    if (buffer != nullptr && buffer == self.buffer) {
      self.backing->Free(self.backing, buffer);
      self.buffer = nullptr;
      self.size = 0;
      RecordEpCacheBufferFreed();
    }
  }
  static const OrtMemoryInfo* ORT_API_CALL InfoImpl(const OrtAllocator* allocator) {
    auto& self = *static_cast<const CacheReadAllocator*>(allocator);
    return self.backing->Info(self.backing);
  }
  ~CacheReadAllocator() { Free(this, buffer); }
  OrtAllocator* backing;
  void* buffer = nullptr;
  size_t size = 0;
};

void AppendPlanString(std::string& plan, std::string_view value) {
  const auto size = static_cast<uint32_t>(value.size());
  for (unsigned shift = 0; shift < 32; shift += 8) {
    plan.push_back(static_cast<char>(size >> shift));
  }
  plan.append(value);
}

bool ReadPlanString(std::string_view& plan, std::string& value) {
  if (plan.size() < 4) {
    return false;
  }
  uint32_t size = 0;
  for (unsigned i = 0; i < 4; ++i) {
    size |= static_cast<uint32_t>(static_cast<uint8_t>(plan[i])) << (i * 8);
  }
  plan.remove_prefix(4);
  if (size > plan.size()) {
    return false;
  }
  value.assign(plan.substr(0, size));
  plan.remove_prefix(size);
  return true;
}

std::string PlanDigest(std::string_view descriptor) {
  uint64_t hash = UINT64_C(14695981039346656037);
  for (unsigned char byte : descriptor) {
    hash ^= byte;
    hash *= UINT64_C(1099511628211);
  }
  std::string digest(16, '0');
  for (size_t i = 0; i < digest.size(); ++i) {
    digest[digest.size() - i - 1] = "0123456789abcdef"[(hash >> (i * 4)) & 15];
  }
  return digest;
}
}  // namespace

const FloatInitializer* MulKernel::TryGetSavedInitializer(const std::string& name) const {
  auto iter = float_initializers.find(name);
  return iter != float_initializers.end() ? &iter->second : nullptr;
}

void MulKernel::GetInputDataAndShape(Ort::KernelContext kernel_context, size_t index,
                                     /*out*/ gsl::span<const float>& data,
                                     /*out*/ std::vector<int64_t>& shape) const {
  Ort::ConstValue input = kernel_context.GetInput(index);
  auto type_shape = input.GetTensorTypeAndShapeInfo();

  ONNXTensorElementDataType elem_type = type_shape.GetElementType();
  if (elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    throw Ort::Exception("EP Expected float32 inputs", ORT_EP_FAIL);

  const float* float_data = input.GetTensorData<float>();
  size_t num_elems = type_shape.GetElementCount();
  data = gsl::span<const float>(float_data, num_elems);
  shape = type_shape.GetShape();
}

OrtStatus* MulKernel::Compute(OrtKernelContext* kernel_ctx) {
  RETURN_IF_ERROR(ort_api.Logger_LogMessage(&logger,
                                            OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO,
                                            "MulKernel::Compute", ORT_FILE, __LINE__, __FUNCTION__));
  Ort::KernelContext kernel_context(kernel_ctx);
  try {
    gsl::span<const float> input0;
    gsl::span<const float> input1;
    std::vector<int64_t> shape0;
    std::vector<int64_t> shape1;

    size_t num_inputs = kernel_context.GetInputCount();

    if (num_inputs == 2) {
      // Get both inputs from ORT's KernelContext. ORT also provides constant initializers in weightless mode, but
      // this EP uses its own copy of an initializer if it saved one (OrtWeightlessSupport_EXTERNAL_ONLY mode copies
      // the initializers stored inside the ONNX model).
      GetInputDataAndShape(kernel_context, 0, input0, shape0);
      GetInputDataAndShape(kernel_context, 1, input1, shape1);

      if (const FloatInitializer* const_input0 = TryGetSavedInitializer(input0_name); const_input0 != nullptr) {
        input0 = gsl::span<const float>(const_input0->data);
        shape0 = const_input0->shape;
      }
      if (const FloatInitializer* const_input1 = TryGetSavedInitializer(input1_name); const_input1 != nullptr) {
        input1 = gsl::span<const float>(const_input1->data);
        shape1 = const_input1->shape;
      }
    } else if (num_inputs == 1) {
      // ORT is only providing one non-constant input because this EP chose not to request constant initializer inputs.
      // Get the constant input from the initializers saved by the EP.
      // Refer to "NodeFusionOptions_DropConstantInitializers()".

      if (const FloatInitializer* const_input0 = TryGetSavedInitializer(input0_name); const_input0 != nullptr) {
        GetInputDataAndShape(kernel_context, 0, input1, shape1);
        input0 = gsl::span<const float>(const_input0->data);
        shape0 = const_input0->shape;
      } else if (const FloatInitializer* const_input1 = TryGetSavedInitializer(input1_name); const_input1 != nullptr) {
        GetInputDataAndShape(kernel_context, 0, input0, shape0);
        input1 = gsl::span<const float>(const_input1->data);
        shape1 = const_input1->shape;
      }
    } else {
      // Both inputs are constant. Should never happen unless all ORT optimizations (specifically constant-folding)
      // are disabled.
      const FloatInitializer* const_input0 = TryGetSavedInitializer(input0_name);
      const FloatInitializer* const_input1 = TryGetSavedInitializer(input1_name);
      RETURN_IF(const_input0 == nullptr || const_input1 == nullptr, ort_api,
                "Expected 2 initializer inputs to be saved by EP");

      input0 = gsl::span<const float>(const_input0->data);
      input1 = gsl::span<const float>(const_input1->data);
      shape0 = const_input0->shape;
      shape1 = const_input1->shape;
    }

    if (shape0 != shape1) {
      throw Ort::Exception("Expected same dimensions for both inputs", ORT_INVALID_ARGUMENT);
    }

    size_t num_outputs = kernel_context.GetOutputCount();
    if (num_outputs != 1) {
      throw Ort::Exception("Expected 1 output for MulKernel", ORT_INVALID_ARGUMENT);
    }

    // Prefer writing straight into an already-allocated output, avoiding an allocation. The query does not
    // validate the buffer against this run's computed shape, so validate element type and shape before touching it.
    // Do not write to an incompatible preallocated output. This example reports an error rather than calling
    // GetOutput() on a mismatch. GetOutput() would not replace it; ORT can reject the already-allocated output slot
    // with a shape-mismatch error.
    OrtValue* preallocated_output = nullptr;
    RETURN_IF_ERROR(ort_api.KernelContext_GetPreallocatedOutput(kernel_ctx, 0, &preallocated_output));
    RecordPreallocatedOutputQueryResult(preallocated_output != nullptr ? 1 : 0);

    // An out-of-range index must fail without touching the out parameter. Recorded rather than
    // enforced here so the assertion lives with the tests.
    {
      OrtValue* const sentinel_value = reinterpret_cast<OrtValue*>(static_cast<uintptr_t>(1));
      OrtValue* sentinel = sentinel_value;
      OrtStatus* status = ort_api.KernelContext_GetPreallocatedOutput(kernel_ctx, num_outputs, &sentinel);
      RecordPreallocatedOutputBadIndexRejected(status != nullptr && sentinel == sentinel_value ? 1 : 0);
      ort_api.ReleaseStatus(status);
    }

    float* output_data = nullptr;
    if (preallocated_output != nullptr) {
      Ort::UnownedValue output_value{preallocated_output};
      auto type_and_shape = output_value.GetTensorTypeAndShapeInfo();
      if (type_and_shape.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          type_and_shape.GetShape() != shape0) {
        throw Ort::Exception("Unexpected output type or shape for preallocated output of MulKernel", ORT_INVALID_ARGUMENT);
      }
      output_data = output_value.GetTensorMutableData<float>();
    } else {
      output_data = kernel_context.GetOutput(0, shape0).GetTensorMutableData<float>();
    }

    for (size_t i = 0; i < input0.size(); ++i) {
      output_data[i] = input0[i] * input1[i];
    }
  } catch (const Ort::Exception& ex) {
    Ort::Status status(ex);
    return status.release();
  } catch (const std::exception& ex) {
    Ort::Status status(ex.what(), ORT_EP_FAIL);
    return status.release();
  }

  return nullptr;
}

OrtStatus* EpContextKernel::Compute(OrtKernelContext* kernel_ctx) {
  if (restored_mul) {
    if (Ort::KernelContext(kernel_ctx).GetInputCount() != 2) {
      return ort_api.CreateStatus(ORT_INVALID_ARGUMENT, "Restored test Mul requires two runtime inputs.");
    }
    return restored_mul->Compute(kernel_ctx);
  }
  // This example EP does not fully support EPContext inference.
  // A production EP would:
  // 1. Deserialize state from ep_cache_context attribute during Compile
  // 2. Use that state here to perform actual computation
  //
  // Session creation succeeds for metadata access and compatibility testing,
  // but inference requires deserializing ep_cache_context (not implemented).
  return ort_api.CreateStatus(
      ORT_NOT_IMPLEMENTED,
      "EPContext inference is not fully implemented in this example EP. "
      "Session creation succeeds for metadata access and compatibility testing, "
      "but inference requires deserializing ep_cache_context (not implemented). "
      "A production EP would restore compiled state from the EPContext node's attributes.");
}

/// <summary>
/// Intermediate base class with virtual destructor for proper polymorphic deletion.
/// This allows ReleaseNodeComputeInfosImpl to delete any derived type correctly
/// without manual type dispatch.
/// </summary>
struct NodeComputeInfoBase : OrtNodeComputeInfo {
  virtual ~NodeComputeInfoBase() = default;
};

/// <summary>
/// Example OrtNodeComputeInfo that represents the computation function for a compiled OrtGraph.
/// </summary>
struct ExampleNodeComputeInfo : NodeComputeInfoBase {
  explicit ExampleNodeComputeInfo(ExampleEp& ep);

  static OrtStatus* ORT_API_CALL CreateStateImpl(OrtNodeComputeInfo* this_ptr,
                                                 OrtNodeComputeContext* compute_context,
                                                 void** compute_state);
  static OrtStatus* ORT_API_CALL ComputeImpl(OrtNodeComputeInfo* this_ptr, void* compute_state,
                                             OrtKernelContext* kernel_context);
  static void ORT_API_CALL ReleaseStateImpl(OrtNodeComputeInfo* this_ptr, void* compute_state);

  ExampleEp& ep;
};

/// <summary>
/// OrtNodeComputeInfo for EPContext nodes - delegates to EpContextKernel.
/// </summary>
struct EpContextNodeComputeInfo : NodeComputeInfoBase {
  explicit EpContextNodeComputeInfo(ExampleEp& ep);

  static OrtStatus* ORT_API_CALL CreateStateImpl(OrtNodeComputeInfo* this_ptr,
                                                 OrtNodeComputeContext* compute_context,
                                                 void** compute_state);
  static OrtStatus* ORT_API_CALL ComputeImpl(OrtNodeComputeInfo* this_ptr, void* compute_state,
                                             OrtKernelContext* kernel_context);
  static void ORT_API_CALL ReleaseStateImpl(OrtNodeComputeInfo* this_ptr, void* compute_state);

  ExampleEp& ep;
};

ExampleEp::ExampleEp(ExampleEpFactory& factory, const std::string& name, const Config& config, const OrtLogger& logger,
                     Ort::EpContextConfig ep_context_config)
    : OrtEp{},  // explicitly call the struct ctor to ensure all optional values are default initialized
      ApiPtrs{static_cast<const ApiPtrs&>(factory)},
      factory_{factory},
      name_{name},
      config_{config},
      logger_{logger},
      ep_context_config_{std::move(ep_context_config)} {
  ort_version_supported = ORT_API_VERSION;  // set to the ORT version we were compiled with.

  // Initialize the execution provider's function table
  GetName = GetNameImpl;
  GetCapability = GetCapabilityImpl;
  Compile = CompileImpl;
  ReleaseNodeComputeInfos = ReleaseNodeComputeInfosImpl;
  CreateAllocator = CreateAllocatorImpl;                                      // optional. can be nullptr
  CreateSyncStreamForDevice = CreateSyncStreamForDeviceImpl;                  // optional. can be nullptr
  GetCompiledModelCompatibilityInfo = GetCompiledModelCompatibilityInfoImpl;  // compatibility info for compiled models
  Sync = SyncImpl;                                                            // optional. can be nullptr
  GetDefaultMemoryDevice = GetDefaultMemoryDeviceImpl;                        // optional. can be nullptr
  GetWeightlessSupport = GetWeightlessSupportImpl;                            // weightless support
  GetEpContextDataCallbackSupport = GetEpContextDataCallbackSupportImpl;      // EPContext callback support
  if (config_.ep_cache_data_support != "0") {
    GetEpCacheDataCallbackSupport = GetEpCacheDataCallbackSupportImpl;
  }

  IGNORE_ORTSTATUS(ort_api.Logger_LogMessage(&logger_,
                                             OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO,
                                             ("ExampleEp has been created with name " + name_).c_str(),
                                             ORT_FILE, __LINE__, __FUNCTION__));
}

/*static*/
const char* ORT_API_CALL ExampleEp ::GetNameImpl(const OrtEp* this_ptr) noexcept {
  const auto* ep = static_cast<const ExampleEp*>(this_ptr);
  return ep->name_.c_str();
}

/*static*/
OrtStatus* ORT_API_CALL ExampleEp::GetWeightlessSupportImpl(const OrtEp* this_ptr,
                                                            OrtWeightlessSupport* support) noexcept {
  const auto* ep = static_cast<const ExampleEp*>(this_ptr);
  *support = ep->config_.weightless_support;
  return nullptr;
}

/*static*/
OrtStatus* ORT_API_CALL ExampleEp::GetEpContextDataCallbackSupportImpl(const OrtEp* this_ptr,
                                                                       uint32_t* supported_flags) noexcept {
  const auto* ep = static_cast<const ExampleEp*>(this_ptr);
  *supported_flags = ep->config_.advertise_ep_context_data_support
                         ? OrtEpContextDataCallbackSupportFlags_READ | OrtEpContextDataCallbackSupportFlags_WRITE
                         : OrtEpContextDataCallbackSupportFlags_NONE;
  return nullptr;
}

/*static*/
OrtStatus* ORT_API_CALL ExampleEp::GetEpCacheDataCallbackSupportImpl(const OrtEp* this_ptr,
                                                                     uint32_t* supported_flags) noexcept {
  const auto* ep = static_cast<const ExampleEp*>(this_ptr);
  if (ep->config_.ep_cache_data_support == "error") {
    return ep->ort_api.CreateStatus(ORT_EP_FAIL, "injected EP cache support error");
  }
  *supported_flags = ORT_EP_CACHE_DATA_CALLBACK_SUPPORT_READ | ORT_EP_CACHE_DATA_CALLBACK_SUPPORT_WRITE;
  if (ep->config_.ep_cache_data_support == "unknown_flags") {
    *supported_flags |= 1u << 31;
  }
  return nullptr;
}

std::array<std::string, 2> ExampleEp::GetMulPlan(const std::vector<Ort::ConstValueInfo>& inputs) {
  const std::array<std::string, 2> expected_names{inputs[0].GetName(), inputs[1].GetName()};
  if (config_.cache_read_func == nullptr && config_.cache_write_func == nullptr) {
    RecordEpCachePlanCreated();
    return expected_names;
  }
  std::string descriptor;
  AppendPlanString(descriptor, name_);
  for (size_t i = 0; i < inputs.size(); ++i) {
    AppendPlanString(descriptor, expected_names[i]);
    const auto shape = GetTensorShape(inputs[i]);
    AppendPlanString(descriptor, inputs[i].IsConstantInitializer() ? "constant" : "runtime");
    if (shape) {
      for (int64_t dim : *shape) AppendPlanString(descriptor, std::to_string(dim));
    }
    AppendPlanString(descriptor, "end-shape");
  }
  const std::string digest = PlanDigest(descriptor);
  const std::string key = "example-ep-v1-cpu-f32-" + digest;

  if (config_.cache_read_func != nullptr) {
    OrtAllocator* backing = nullptr;
    Ort::Status allocator_status{ort_api.GetAllocatorWithDefaultOptions(&backing)};
    if (allocator_status.IsOK()) {
      CacheReadAllocator allocator{backing};
      void* buffer = nullptr;
      size_t size = 0;
      Ort::Status read_status{config_.cache_read_func(config_.cache_state, key.c_str(), &allocator, &buffer, &size)};
      if (read_status.IsOK() && buffer != nullptr && buffer == allocator.buffer &&
          size != 0 && size <= allocator.size && size <= kMaxMulPlanBytes) {
        std::string_view data{static_cast<const char*>(buffer), size};
        if (data.size() >= kMulPlanMagic.size() + digest.size() &&
            data.substr(0, kMulPlanMagic.size()) == kMulPlanMagic &&
            data.substr(kMulPlanMagic.size(), digest.size()) == digest) {
          data.remove_prefix(kMulPlanMagic.size() + digest.size());
          std::array<std::string, 2> restored_names;
          if (ReadPlanString(data, restored_names[0]) && ReadPlanString(data, restored_names[1]) &&
              data.empty() && restored_names == expected_names) {
            RecordEpCachePlanReused();
            return restored_names;
          }
        }
      }
    }
  }

  // The sample's execution plan is the ordered binding of the Mul kernel's operands.
  RecordEpCachePlanCreated();
  std::array<std::string, 2> plan{inputs[0].GetName(), inputs[1].GetName()};
  if (config_.cache_write_func != nullptr) {
    std::string serialized{kMulPlanMagic};
    serialized.append(digest);
    AppendPlanString(serialized, plan[0]);
    AppendPlanString(serialized, plan[1]);
    if (serialized.size() <= kMaxMulPlanBytes) {
      Ort::Status write_status{
          config_.cache_write_func(config_.cache_state, key.c_str(), serialized.data(), serialized.size())};
      if (!write_status.IsOK() && !cache_write_warning_logged_) {
        cache_write_warning_logged_ = true;
        IGNORE_ORTSTATUS(ort_api.Logger_LogMessage(&logger_, ORT_LOGGING_LEVEL_WARNING,
                                                   "Example EP cache write failed; continuing without persistence.",
                                                   ORT_FILE, __LINE__, __FUNCTION__));
      }
    }
  }
  return plan;
}

bool ExampleEp::DropsConstantInitializers() const {
  return config_.weightless_mode == OrtWeightlessSupport_NONE || config_.drop_initializers_in_weightless_mode;
}

OrtStatus* ExampleEp::TrySaveConstantInitializer(Ort::ConstValueInfo maybe_initializer) {
  EXCEPTION_TO_RETURNED_STATUS_BEGIN
  bool copy = maybe_initializer.IsConstantInitializer() && config_.weightless_mode != OrtWeightlessSupport_ALL;

  if (copy && config_.weightless_mode == OrtWeightlessSupport_EXTERNAL_ONLY) {
    // Weightless for external initializers only: copy the initializer only if its data is inside the ONNX model.
    Ort::ExternalInitializerInfo external_info{nullptr};
    RETURN_IF_ERROR(maybe_initializer.GetExternalInitializerInfo(external_info));
    copy = external_info == nullptr;
  }

  if (copy) {
    auto name = maybe_initializer.GetName();
    Ort::ConstValue value;
    RETURN_IF_ERROR(maybe_initializer.GetInitializer(value));

    auto type_shape = value.GetTensorTypeAndShapeInfo();
    const size_t num_elems = type_shape.GetElementCount();
    const ONNXTensorElementDataType elem_type = type_shape.GetElementType();
    if (elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      return Ort::Status("Expected float32 initializers", ORT_INVALID_ARGUMENT).release();

    std::vector<int64_t> dims = type_shape.GetShape();
    const float* data = value.GetTensorData<float>();

    FloatInitializer ep_initializer = {std::move(dims), std::vector<float>(data, data + num_elems)};
    float_initializers_.emplace(std::move(name), std::move(ep_initializer));
    RecordSavedInitializer();
  }
  return nullptr;
  EXCEPTION_TO_RETURNED_STATUS_END
}

/*static*/
OrtStatus* ORT_API_CALL ExampleEp::GetCapabilityImpl(OrtEp* this_ptr, const OrtGraph* ort_graph,
                                                     OrtEpGraphSupportInfo* graph_support_info) noexcept {
  try {
    ExampleEp* ep = static_cast<ExampleEp*>(this_ptr);

    Ort::ConstGraph graph{ort_graph};
    std::vector<Ort::ConstNode> nodes = graph.GetNodes();
    if (nodes.empty()) {
      return nullptr;  // No nodes to process
    }

    // Single array for all supported node types.
    // This EP only supports compiling one node at a time (a documented limitation).
    std::vector<Ort::ConstNode> supported_nodes;

    for (const auto& node : nodes) {
      auto op_type = node.GetOperatorType();
      auto domain = node.GetDomain();

      // Check for EPContext nodes that belong to this EP (from compiled models).
      // This is needed to handle loading pre-compiled models with EPContext nodes.
      if (op_type == "EPContext" && domain == "com.microsoft") {
        // Check if this EPContext node belongs to this EP via the "source" attribute
        Ort::ConstOpAttr source_attr;
        Ort::Status status = node.GetAttributeByName("source", source_attr);
        if (status.IsOK()) {
          std::string source_value;
          status = source_attr.GetValue(source_value);
          if (status.IsOK() && source_value == ep->name_) {
            // This EPContext node was created by this EP - add to supported nodes
            supported_nodes.push_back(node);
            break;  // Only support one node at a time
          }
        }
        continue;  // Don't process further, EPContext is a special case
      }

      if (op_type == "Mul") {
        // Check that Mul has inputs/output of type float
        std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
        std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

        RETURN_IF(inputs.size() != 2 || outputs.size() != 1, ep->ort_api, "Mul should have 2 inputs and 1 output");

        std::array<bool, 3> is_float = {false, false, false};
        IsFloatTensor(inputs[0], is_float[0]);
        IsFloatTensor(inputs[1], is_float[1]);
        IsFloatTensor(outputs[0], is_float[2]);
        if (!is_float[0] || !is_float[1] || !is_float[2]) {
          continue;  // Input or output is not of type float
        }

        {
          const auto input_0_shape = GetTensorShape(inputs[0]),
                     input_1_shape = GetTensorShape(inputs[1]);

          if (!input_0_shape.has_value() || !input_1_shape.has_value()) {
            continue;  // unable to get input shape
          }

          // Don't support broadcasting and dynamic dimensions for now.
          if (!AreShapesStaticAndEqual(*input_0_shape, *input_1_shape)) {
            continue;
          }
        }

        supported_nodes.push_back(node);
        break;  // Only support a single Mul for now.
      } else if (op_type == "Custom_Mul" && domain == "test") {
        supported_nodes.push_back(node);
        break;  // Only support one node at a time (consistent with Mul/EPContext handling).
      }
    }

    // Return early if no supported nodes
    if (supported_nodes.empty()) {
      return nullptr;
    }

    // Unified dispatch based on node type
    const auto& node = supported_nodes[0];
    auto op_type = node.GetOperatorType();

    if (op_type == "Custom_Mul") {
      // Custom_Mul has concrete kernel implementation - no fusion needed.
      // Calls EpGraphSupportInfo_AddSingleNode() to inform ORT that the custom node should NOT be fused or compiled.
      RETURN_IF_ERROR(ep->ep_api.EpGraphSupportInfo_AddSingleNode(graph_support_info, node));
    } else {
      // Both EPContext and Mul use AddNodesToFuse
      OrtNodeFusionOptions node_fusion_options = {};
      node_fusion_options.ort_version_supported = ORT_API_VERSION;

      // An EP would set "drop constant initializers" to true if the compiling EP doesn't need ORT to provide constant
      // initializers as inputs to the fused/compiled node at inference time. An EP would do this if, for example,
      // the EP copies and manages the weight data used by its fused/compiled nodes.
      // This gives ORT an opportunity to release unused ONNX initializers in the model.
      //
      // By default, this example EP sets this to true and saves initializers during the call to OrtEp::Compile for use
      // during inference. However, if the application selects a weightless mode, the EP sets
      // "drop_constant_initializers" to false so that ONNX Runtime provides the weights as inputs to the
      // compiled/fused nodes (and the EPContext nodes of a compiled model). In OrtWeightlessSupport_EXTERNAL_ONLY mode
      // the EP still copies the initializers stored inside the ONNX model.
      //
      // Refer to the "ep.enable_weightless_mode" session configuration entry in
      // onnxruntime_session_options_config_keys.h for more information about weightless mode.
      node_fusion_options.drop_constant_initializers = ep->DropsConstantInitializers();
      RETURN_IF_ERROR(ep->ep_api.EpGraphSupportInfo_AddNodesToFuse(
          graph_support_info,
          reinterpret_cast<const OrtNode* const*>(supported_nodes.data()),
          supported_nodes.size(),
          &node_fusion_options));
    }

  } catch (const Ort::Exception& ex) {
    Ort::Status status(ex);
    return status.release();
  } catch (const std::exception& ex) {
    Ort::Status status(ex.what(), ORT_EP_FAIL);
    return status.release();
  }

  return nullptr;
}

/*static*/
OrtStatus* ORT_API_CALL ExampleEp::CompileImpl(_In_ OrtEp* this_ptr, _In_ const OrtGraph** ort_graphs,
                                               _In_ const OrtNode** fused_nodes, _In_ size_t count,
                                               _Out_writes_all_(count) OrtNodeComputeInfo** node_compute_infos,
                                               _Out_writes_(count) OrtNode** ep_context_nodes) noexcept {
  try {
    if (count != 1) {
      Ort::Status status("Expected to compile a single graph", ORT_EP_FAIL);
      return status.release();
    }

    ExampleEp* ep = static_cast<ExampleEp*>(this_ptr);

    Ort::ConstGraph graph{ort_graphs[0]};

    std::vector<Ort::ConstNode> nodes = graph.GetNodes();
    if (nodes.size() != 1) {
      Ort::Status status("Expected to compile a single node", ORT_EP_FAIL);
      return status.release();
    }

    auto node_op_type = nodes[0].GetOperatorType();
    auto node_domain = nodes[0].GetDomain();

    // Check if this is an EPContext node (from loading a pre-compiled model)
    bool is_ep_context_node = (node_op_type == "EPContext" && node_domain == "com.microsoft");

    // Validate configuration: cannot enable EPContext generation when loading a compiled model.
    // This is a configuration error - you cannot re-compile an already compiled model.
    if (ep->config_.enable_ep_context && is_ep_context_node &&
        !ep->config_.test_read_ep_context_during_compile) {
      Ort::Status status(
          "Invalid configuration: 'enable_ep_context' is true but model already contains "
          "EPContext nodes. Cannot re-compile an already compiled model. Either:\n"
          "  1. Use the original (uncompiled) model as input, or\n"
          "  2. Disable ep_context generation when loading a compiled model.",
          ORT_INVALID_ARGUMENT);
      return status.release();
    }

    if (node_op_type != "Mul" && !is_ep_context_node) {
      Ort::Status status("Expected to compile a Mul node or EPContext node", ORT_EP_FAIL);
      return status.release();
    }

    Ort::ConstNode fused_node{fused_nodes[0]};
    auto ep_name = fused_node.GetEpName();
    if (ep_name != ep->name_) {
      Ort::Status status("The fused node is expected to assigned to this EP to run on", ORT_EP_FAIL);
      return status.release();
    }

    auto fused_node_name = fused_node.GetName();

    if (is_ep_context_node) {
      auto kernel = std::make_unique<EpContextKernel>(ep->ort_api, ep->logger_);
      Ort::ConstOpAttr embed_mode_attr;
      RETURN_IF_ERROR(nodes[0].GetAttributeByName("embed_mode", embed_mode_attr));
      int64_t embed_mode = 1;
      RETURN_IF_ERROR(embed_mode_attr.GetValue(embed_mode));

      if (embed_mode == 0) {
        Ort::ConstOpAttr ep_cache_context_attr;
        RETURN_IF_ERROR(nodes[0].GetAttributeByName("ep_cache_context", ep_cache_context_attr));
        std::string ep_cache_context;
        RETURN_IF_ERROR(ep_cache_context_attr.GetValue(ep_cache_context));

        // Read through the callback first, falling back to a file. Default mode discards the payload; the opt-in
        // executable Mul fixture validates its marker and restores a kernel below. ReadEpContextData adopts the
        // callback-provided memory without copying it.
        ep_context_data_utils::EpContextData ep_context_data;
        RETURN_IF_ERROR(ep_context_data_utils::ReadEpContextData(
            ep->ort_api, ep->ep_context_config_, ep_cache_context.c_str(), ort_graphs[0],
            ep_context_data));
        if (ep->config_.test_execute_ep_context) {
          if (ep_context_data.size() != kTestMulPayload.size() ||
              std::memcmp(ep_context_data.data(), kTestMulPayload.data(), kTestMulPayload.size()) != 0) {
            return ep->ort_api.CreateStatus(ORT_INVALID_ARGUMENT, "Invalid compiled test Mul payload.");
          }
          kernel->restored_mul = std::make_unique<MulKernel>(
              ep->ort_api, ep->logger_, kernel->restored_initializers, "", "");
        }
      }
      if (ep->config_.test_execute_ep_context && !kernel->restored_mul) {
        return ep->ort_api.CreateStatus(ORT_INVALID_ARGUMENT, "Execution test requires external EPContext data.");
      }

      // Create EpContextKernel for EPContext nodes - clearly separates from MulKernel
      ep->ep_context_kernels_.emplace(fused_node_name,
                                      std::move(kernel));

      // Use EpContextNodeComputeInfo for EPContext nodes
      auto node_compute_info = std::make_unique<EpContextNodeComputeInfo>(*ep);
      node_compute_infos[0] = node_compute_info.release();
    } else {
      // For Mul nodes during initial compilation, we need exactly 2 inputs
      std::vector<Ort::ConstValueInfo> node_inputs = nodes[0].GetInputs();
      if (node_inputs.size() != 2) {
        std::string err_msg = "Mul node should have 2 inputs, got " + std::to_string(node_inputs.size());
        Ort::Status status(err_msg.c_str(), ORT_EP_FAIL);
        return status.release();
      }

      // Save copies of the constant initializers this EP copies in the selected weightless mode, so they're available
      // during inference. In GetCapability(), this EP may also have specified that it doesn't need ORT to provide
      // constant initializers during inference.
      //
      // We try to save each node input individually because graph.GetInitializers() does not return
      // initializers defined in parent or sibling subgraphs.
      RETURN_IF_ERROR(ep->TrySaveConstantInitializer(node_inputs[0]));
      RETURN_IF_ERROR(ep->TrySaveConstantInitializer(node_inputs[1]));

      // Create EpContext nodes for the fused nodes we compiled (only for Mul, not EPContext).
      if (ep->config_.enable_ep_context) {
        assert(ep_context_nodes != nullptr);
        RETURN_IF_ERROR(ep->CreateEpContextNodes(ort_graphs[0], gsl::span<const OrtNode*>(fused_nodes, count),
                                                 gsl::span<OrtNode*>(ep_context_nodes, count)));
      }

      auto plan = ep->GetMulPlan(node_inputs);
      ep->mul_kernels_.emplace(fused_node_name,
                               std::make_unique<MulKernel>(ep->ort_api, ep->logger_,
                                                           ep->float_initializers_,
                                                           std::move(plan[0]), std::move(plan[1])));
      auto node_compute_info = std::make_unique<ExampleNodeComputeInfo>(*ep);
      node_compute_infos[0] = node_compute_info.release();
    }
  } catch (const Ort::Exception& ex) {
    Ort::Status status(ex);
    return status.release();
  } catch (const std::exception& ex) {
    Ort::Status status(ex.what(), ORT_EP_FAIL);
    return status.release();
  }

  return nullptr;
}

/*static*/
void ORT_API_CALL ExampleEp::ReleaseNodeComputeInfosImpl(OrtEp* this_ptr,
                                                         OrtNodeComputeInfo** node_compute_infos,
                                                         size_t num_node_compute_infos) noexcept {
  (void)this_ptr;
  for (size_t i = 0; i < num_node_compute_infos; i++) {
    // All node compute info types derive from NodeComputeInfoBase which has a virtual destructor.
    // This ensures correct polymorphic deletion without manual type dispatch.
    delete static_cast<NodeComputeInfoBase*>(node_compute_infos[i]);
  }
}

// Creates EPContext nodes from the given fused nodes.
// This is an example implementation that can be used to generate an EPContext model. However, this example EP
// only runs the EPContext model when the restricted execution test option is enabled.
OrtStatus* ExampleEp::CreateEpContextNodes(const OrtGraph* graph,
                                           gsl::span<const OrtNode*> fused_nodes,
                                           /*out*/ gsl::span<OrtNode*> ep_context_nodes) {
  try {
    assert(fused_nodes.size() == ep_context_nodes.size());
    if (config_.test_execute_ep_context && config_.embed_ep_context_in_model) {
      return ort_api.CreateStatus(ORT_INVALID_ARGUMENT, "Execution test requires external EPContext data.");
    }

    // Helper to collect input or output names from an array of OrtValueInfo instances.
    auto collect_input_output_names = [&](gsl::span<Ort::ConstValueInfo const> value_infos,
                                          std::vector<std::string>& result) {
      std::vector<std::string> value_names;
      value_names.reserve(value_infos.size());

      for (const auto& vi : value_infos) {
        value_names.push_back(vi.GetName());
      }

      result = std::move(value_names);
    };

    // Create an "EPContext" node for every fused node.
    for (size_t i = 0; i < fused_nodes.size(); ++i) {
      Ort::ConstNode fused_node{fused_nodes[i]};
      auto fused_node_name = fused_node.GetName();

      std::vector<Ort::ConstValueInfo> fused_node_inputs = fused_node.GetInputs();
      std::vector<Ort::ConstValueInfo> fused_node_outputs = fused_node.GetOutputs();

      std::vector<std::string> input_names;
      std::vector<std::string> output_names;

      collect_input_output_names(fused_node_inputs, /*out*/ input_names);
      collect_input_output_names(fused_node_outputs, /*out*/ output_names);

      int64_t is_main_context = (i == 0);
      int64_t embed_mode = config_.embed_ep_context_in_model ? 1 : 0;

      // Create node attributes. The CreateNode() function copies the attributes.
      std::array<Ort::OpAttr, 6> attributes = {};
      std::string ep_ctx = config_.embed_ep_context_in_model ? "binary_data" : fused_node_name + ".ctx";
      if (!config_.embed_ep_context_in_model) {
        const std::string ep_context_data =
            config_.test_execute_ep_context ? std::string(kTestMulPayload) : "binary_data";
        if (config_.test_execute_ep_context &&
            (input_names.size() != 2 || !Ort::ConstGraph(graph).GetInitializers().empty())) {
          return ort_api.CreateStatus(ORT_INVALID_ARGUMENT, "Execution test requires Mul with two runtime inputs.");
        }
        std::string fallback_ep_ctx = ep_ctx;
        const OrtGraph* fallback_graph = graph;
        if (!config_.ep_context_output_model_path.empty()) {
          std::filesystem::path output_model_path;
          RETURN_IF_ERROR(ep_context_data_utils::Utf8Path(ort_api, config_.ep_context_output_model_path.c_str(),
                                                          output_model_path));
          const std::filesystem::path output_model_dir = output_model_path.parent_path();
          if (!output_model_dir.empty()) {
            std::filesystem::path ep_ctx_path;
            RETURN_IF_ERROR(ep_context_data_utils::Utf8Path(ort_api, ep_ctx.c_str(), ep_ctx_path));
            RETURN_IF_ERROR(ep_context_data_utils::PathToUtf8String(ort_api, output_model_dir / ep_ctx_path,
                                                                    fallback_ep_ctx));
          }
          fallback_graph = nullptr;
        }
        RETURN_IF_ERROR(ep_context_data_utils::WriteEpContextDataWithFileFallback(
            ort_api, ep_context_config_, ep_ctx.c_str(), fallback_ep_ctx.c_str(), fallback_graph,
            ep_context_data.data(), ep_context_data.size()));
      }
      attributes[0] = Ort::OpAttr("ep_cache_context", ep_ctx.data(), static_cast<int>(ep_ctx.size()),
                                  ORT_OP_ATTR_STRING);

      attributes[1] = Ort::OpAttr("main_context", &is_main_context, 1, ORT_OP_ATTR_INT);
      attributes[2] = Ort::OpAttr("embed_mode", &embed_mode, 1, ORT_OP_ATTR_INT);
      attributes[3] = Ort::OpAttr("ep_sdk_version", "1", 1, ORT_OP_ATTR_STRING);
      attributes[4] = Ort::OpAttr("partition_name", fused_node_name.data(), static_cast<int>(fused_node_name.size()),
                                  ORT_OP_ATTR_STRING);

      attributes[5] = Ort::OpAttr("source", this->name_.data(), static_cast<int>(this->name_.size()),
                                  ORT_OP_ATTR_STRING);

      std::vector<const char*> c_input_names;
      std::transform(input_names.begin(), input_names.end(), std::back_inserter(c_input_names),
                     [](const std::string& s) { return s.c_str(); });
      std::vector<const char*> c_output_names;
      std::transform(output_names.begin(), output_names.end(), std::back_inserter(c_output_names),
                     [](const std::string& s) { return s.c_str(); });

      OrtOpAttr** op_attrs = reinterpret_cast<OrtOpAttr**>(attributes.data());
      RETURN_IF_ERROR(model_editor_api.CreateNode("EPContext", "com.microsoft", fused_node_name.c_str(),
                                                  c_input_names.data(), c_input_names.size(),
                                                  c_output_names.data(), c_output_names.size(),
                                                  op_attrs, attributes.size(),
                                                  &ep_context_nodes[i]));
    }
  } catch (const Ort::Exception& ex) {
    Ort::Status status(ex);
    return status.release();
  } catch (const std::exception& ex) {
    Ort::Status status(ex.what(), ORT_EP_FAIL);
    return status.release();
  }

  return nullptr;
}

/*static*/
OrtStatus* ORT_API_CALL ExampleEp::CreateAllocatorImpl(_In_ OrtEp* this_ptr,
                                                       _In_ const OrtMemoryInfo* memory_info,
                                                       _Outptr_result_maybenull_ OrtAllocator** allocator) noexcept {
  // A per-session allocator could be created here.
  // Logging of any issues should use ep->logger_ which is the session logger.

  ExampleEp* ep = static_cast<ExampleEp*>(this_ptr);

  if (ep->config_.use_default_cpu_allocator &&
      ep->ort_api.MemoryInfoGetDeviceMemType(memory_info) == OrtDeviceMemoryType_HOST_ACCESSIBLE) {
    *allocator = nullptr;
    return nullptr;
  }

  // for simplicity in this example we use the factory implementation.
  return ep->factory_.CreateAllocator(&ep->factory_, memory_info, nullptr, allocator);
}

/*static*/
OrtStatus* ORT_API_CALL ExampleEp::CreateSyncStreamForDeviceImpl(_In_ OrtEp* this_ptr,
                                                                 _In_ const OrtMemoryDevice* memory_device,
                                                                 _Outptr_ OrtSyncStreamImpl** stream) noexcept {
  // A per-session OrtSyncStreamImpl can be created here if the session options affect the implementation.
  // Logging of any issues should use logger_ which is the session logger.

  ExampleEp* ep = static_cast<ExampleEp*>(this_ptr);

  // we only create streams for the default device memory.
  if (auto mem_type = ep->factory_.ep_api.MemoryDevice_GetMemoryType(memory_device);
      mem_type != OrtDeviceMemoryType_DEFAULT) {
    std::string error = "Invalid OrtMemoryDevice. Expected OrtDeviceMemoryType_DEFAULT(0). Got ";
    error += std::to_string(mem_type);
    return ep->ort_api.CreateStatus(ORT_INVALID_ARGUMENT, error.c_str());
  }

  auto sync_stream = std::make_unique<StreamImpl>(ep->factory_, ep, nullptr);
  *stream = sync_stream.release();

  return nullptr;
}

/*static*/
OrtStatus* ORT_API_CALL ExampleEp::SyncImpl(_In_ OrtEp* this_ptr) noexcept {
  // Suppress unused parameter warning
  (void)this_ptr;

  // In a real EP, this would synchronize the device to ensure all work is complete.
  // Here we just increment a counter to demonstrate that Sync is called and can be
  // used to trigger synchronization in tests.
  ++g_sync_count;

  return nullptr;
}

/*static*/
OrtStatus* ORT_API_CALL ExampleEp::GetDefaultMemoryDeviceImpl(_In_ const OrtEp* this_ptr,
                                                              _Outptr_ const OrtMemoryDevice** device) noexcept {
  const auto* ep = static_cast<const ExampleEp*>(this_ptr);
  *device = ep->ep_api.MemoryInfo_GetMemoryDevice(ep->factory_.GetDefaultMemoryInfo());
  return nullptr;
}

//
// Implementation of ExampleNodeComputeInfo
//
ExampleNodeComputeInfo::ExampleNodeComputeInfo(ExampleEp& ep) : ep(ep) {
  ort_version_supported = ORT_API_VERSION;
  CreateState = CreateStateImpl;
  Compute = ComputeImpl;
  ReleaseState = ReleaseStateImpl;
}

OrtStatus* ExampleNodeComputeInfo::CreateStateImpl(OrtNodeComputeInfo* this_ptr,
                                                   OrtNodeComputeContext* compute_context,
                                                   void** compute_state) {
  auto* node_compute_info = static_cast<ExampleNodeComputeInfo*>(this_ptr);
  ExampleEp& ep = node_compute_info->ep;

  std::string fused_node_name = ep.ep_api.NodeComputeContext_NodeName(compute_context);
  auto kernel_it = ep.MulKernels().find(fused_node_name);
  if (kernel_it == ep.MulKernels().end()) {
    std::string message = "Unable to get MulKernel for fused node with name " + fused_node_name;
    return ep.ort_api.CreateStatus(ORT_EP_FAIL, message.c_str());
  }

  MulKernel& kernel = *kernel_it->second;
  *compute_state = &kernel;
  return nullptr;
}

OrtStatus* ExampleNodeComputeInfo::ComputeImpl(OrtNodeComputeInfo* this_ptr, void* compute_state,
                                               OrtKernelContext* kernel_context) {
  (void)this_ptr;
  MulKernel& kernel = *reinterpret_cast<MulKernel*>(compute_state);
  return kernel.Compute(kernel_context);
}

void ExampleNodeComputeInfo::ReleaseStateImpl(OrtNodeComputeInfo* this_ptr, void* compute_state) {
  (void)this_ptr;
  MulKernel& kernel = *reinterpret_cast<MulKernel*>(compute_state);
  (void)kernel;
  // Do nothing for this example.
}

//
// Implementation of EpContextNodeComputeInfo
//
EpContextNodeComputeInfo::EpContextNodeComputeInfo(ExampleEp& ep) : ep(ep) {
  ort_version_supported = ORT_API_VERSION;
  CreateState = CreateStateImpl;
  Compute = ComputeImpl;
  ReleaseState = ReleaseStateImpl;
}

OrtStatus* EpContextNodeComputeInfo::CreateStateImpl(OrtNodeComputeInfo* this_ptr,
                                                     OrtNodeComputeContext* compute_context,
                                                     void** compute_state) {
  auto* node_compute_info = static_cast<EpContextNodeComputeInfo*>(this_ptr);
  ExampleEp& ep = node_compute_info->ep;

  std::string fused_node_name = ep.ep_api.NodeComputeContext_NodeName(compute_context);
  auto kernel_it = ep.EpContextKernels().find(fused_node_name);
  if (kernel_it == ep.EpContextKernels().end()) {
    std::string message = "Unable to get EpContextKernel for fused node with name " + fused_node_name;
    return ep.ort_api.CreateStatus(ORT_EP_FAIL, message.c_str());
  }

  EpContextKernel& kernel = *kernel_it->second;
  *compute_state = &kernel;
  return nullptr;
}

OrtStatus* EpContextNodeComputeInfo::ComputeImpl(OrtNodeComputeInfo* this_ptr, void* compute_state,
                                                 OrtKernelContext* kernel_context) {
  (void)this_ptr;
  EpContextKernel& kernel = *reinterpret_cast<EpContextKernel*>(compute_state);
  return kernel.Compute(kernel_context);
}

void EpContextNodeComputeInfo::ReleaseStateImpl(OrtNodeComputeInfo* this_ptr, void* compute_state) {
  (void)this_ptr;
  (void)compute_state;
  // Do nothing for this example.
}

//
// Implementation of GetCompiledModelCompatibilityInfo
//
/*static*/
const char* ORT_API_CALL ExampleEp::GetCompiledModelCompatibilityInfoImpl(OrtEp* this_ptr,
                                                                          const OrtGraph* graph) noexcept {
  // Suppress unused parameter warning. The ORT_UNUSED_PARAMETER macro is in internal headers
  // (core/common/common.h) which are not available to plugin EPs using only public APIs.
  // A real EP would inspect the graph for model-specific compatibility info.
  (void)graph;
  auto* ep = static_cast<ExampleEp*>(this_ptr);

  // Generate a compatibility string that includes:
  // - EP name
  // - EP version (from factory)
  // - ORT API version
  // - Hardware Architecture (It's used for model package test)
  //
  // In a real EP, this might include driver versions, hardware IDs, etc.
  // The string format is EP-defined and should be parseable by ValidateCompiledModelCompatibilityInfo.
  ep->compatibility_info_ = ep->name_ + ";version=" + ep->factory_.GetEpVersionString() + ";ort_api_version=" +
                            std::to_string(ORT_API_VERSION) + ";hardware_architecture=arch1";

  IGNORE_ORTSTATUS(ep->ort_api.Logger_LogMessage(&ep->logger_,
                                                 OrtLoggingLevel::ORT_LOGGING_LEVEL_INFO,
                                                 ("GetCompiledModelCompatibilityInfo returning: " + ep->compatibility_info_).c_str(),
                                                 ORT_FILE, __LINE__, __FUNCTION__));

  return ep->compatibility_info_.c_str();
}
